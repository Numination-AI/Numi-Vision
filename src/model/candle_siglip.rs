use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::siglip::{Config as SiglipConfig, Model as SiglipModel};
use tokenizers::Tokenizer;

use super::inference::{LabelScore, VisionBackend};

#[derive(serde::Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Candle-backed SigLIP model. All assets are loaded from the supplied local directory.
pub struct CandleSiglipEngine {
    model: SiglipModel,
    tokenizer: Tokenizer,
    device: Device,
    image_size: usize,
    max_text_tokens: usize,
    model_id: String,
}

impl CandleSiglipEngine {
    pub fn from_local_dir(directory: impl AsRef<Path>) -> Result<Self, String> {
        let directory = directory.as_ref();
        if !directory.is_dir() {
            return Err(format!("model directory does not exist: {}", directory.display()));
        }

        let config_path = directory.join("config.json");
        let tokenizer_path = directory.join("tokenizer.json");
        let config_bytes = fs::read(&config_path)
            .map_err(|error| format!("cannot read SigLIP config: {error}"))?;
        let config: SiglipConfig = serde_json::from_slice(&config_bytes)
            .map_err(|error| format!("invalid SigLIP config.json: {error}"))?;

        let image_size = config.vision_config.image_size;
        let max_text_tokens = config.text_config.max_position_embeddings;
        if image_size == 0 || max_text_tokens == 0 {
            return Err("SigLIP image_size and max_position_embeddings must be positive".into());
        }
        if config.vision_config.num_channels != 3 {
            return Err("only three-channel RGB SigLIP checkpoints are supported".into());
        }

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|error| format!("cannot load tokenizer.json: {error}"))?;
        let tokenizer_vocab = tokenizer.get_vocab_size(true);
        if tokenizer_vocab > config.text_config.vocab_size {
            return Err(format!(
                "tokenizer vocabulary ({tokenizer_vocab}) exceeds SigLIP vocabulary ({})",
                config.text_config.vocab_size
            ));
        }

        let weight_files = resolve_weight_files(directory)?;
        let device = Device::Cpu;
        let variables = unsafe {
            VarBuilder::from_mmaped_safetensors(&weight_files, DType::F32, &device)
        }
        .map_err(|error| format!("cannot map local Safetensors weights: {error}"))?;

        let model = SiglipModel::new(&config, variables)
            .map_err(|error| format!("cannot build local SigLIP model: {error}"))?;

        let model_id = directory
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("siglip-local")
            .to_owned();

        Ok(Self {
            model,
            tokenizer,
            device,
            image_size,
            max_text_tokens,
            model_id,
        })
    }

    fn prepare_image(&self, bytes: &[u8]) -> Result<Tensor, String> {
        const MAX_PIXELS: u64 = 20_000_000;
        let decoded = image::load_from_memory(bytes)
            .map_err(|error| format!("image decode failed: {error}"))?
            .to_rgb8();
        let (width, height) = decoded.dimensions();
        let pixels = u64::from(width) * u64::from(height);
        if width == 0 || height == 0 || pixels > MAX_PIXELS {
            return Err(format!("image dimensions are invalid or exceed the {MAX_PIXELS}-pixel limit"));
        }

        let target = self.image_size as u32;
        let scale = (target as f64 / f64::from(width))
            .max(target as f64 / f64::from(height));
        let resized_width = ((f64::from(width) * scale).round() as u32).max(target);
        let resized_height = ((f64::from(height) * scale).round() as u32).max(target);
        let resized = image::imageops::resize(
            &decoded,
            resized_width,
            resized_height,
            image::imageops::FilterType::CatmullRom,
        );
        let crop_x = (resized_width - target) / 2;
        let crop_y = (resized_height - target) / 2;
        let cropped = image::imageops::crop_imm(
            &resized,
            crop_x,
            crop_y,
            target,
            target,
        )
        .to_image();

        let plane = self.image_size * self.image_size;
        let mut channels_first = vec![0.0f32; 3 * plane];
        for (x, y, pixel) in cropped.enumerate_pixels() {
            let offset = y as usize * self.image_size + x as usize;
            channels_first[offset] = f32::from(pixel[0]) / 127.5 - 1.0;
            channels_first[plane + offset] = f32::from(pixel[1]) / 127.5 - 1.0;
            channels_first[2 * plane + offset] = f32::from(pixel[2]) / 127.5 - 1.0;
        }

        Tensor::from_vec(
            channels_first,
            (1, 3, self.image_size, self.image_size),
            &self.device,
        )
        .map_err(|error| format!("cannot construct image tensor: {error}"))
    }

    fn prepare_text(&self, prompt: &str) -> Result<Tensor, String> {
        let encoding = self.tokenizer
            .encode(prompt, true)
            .map_err(|error| format!("text tokenization failed: {error}"))?;
        let mut ids = encoding.get_ids().to_vec();
        if ids.is_empty() {
            return Err("tokenizer returned an empty sequence".into());
        }
        ids.truncate(self.max_text_tokens);
        Tensor::from_vec(ids.clone(), (1, ids.len()), &self.device)
            .map_err(|error| format!("cannot construct text tensor: {error}"))
    }
}

impl VisionBackend for CandleSiglipEngine {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn classify(&self, image_bytes: &[u8], labels: &[String]) -> Result<Vec<LabelScore>, String> {
        if labels.is_empty() || labels.len() > 32 {
            return Err("provide between 1 and 32 labels".into());
        }

        let pixel_values = self.prepare_image(image_bytes)?;
        let mut results = Vec::with_capacity(labels.len());

        for label in labels {
            let label = label.trim();
            if label.is_empty() || label.len() > 256 {
                return Err("labels must contain between 1 and 256 characters".into());
            }
            let prompt = format!("This is a photo of {label}.");
            let input_ids = self.prepare_text(&prompt)?;
            let (logits_per_text, _) = self.model
                .forward(&pixel_values, &input_ids)
                .map_err(|error| format!("SigLIP inference failed: {error}"))?;
            let logits = logits_per_text
                .to_vec2::<f32>()
                .map_err(|error| format!("cannot read SigLIP scores: {error}"))?;
            let raw_score = logits
                .first()
                .and_then(|row| row.first())
                .copied()
                .ok_or_else(|| "SigLIP returned an empty score tensor".to_owned())?;
            let score = 1.0 / (1.0 + (-raw_score).exp());
            results.push(LabelScore {
                label: label.to_owned(),
                score,
            });
        }

        results.sort_by(|left, right| right.score.total_cmp(&left.score));
        Ok(results)
    }
}

fn resolve_weight_files(directory: &Path) -> Result<Vec<PathBuf>, String> {
    let index_path = directory.join("model.safetensors.index.json");
    if index_path.is_file() {
        let bytes = fs::read(&index_path)
            .map_err(|error| format!("cannot read Safetensors index: {error}"))?;
        let index: SafetensorsIndex = serde_json::from_slice(&bytes)
            .map_err(|error| format!("invalid Safetensors index: {error}"))?;
        let mut names = index.weight_map.into_values().collect::<Vec<_>>();
        names.sort();
        names.dedup();

        if names.is_empty() {
            return Err("Safetensors index contains no weight files".into());
        }

        let mut paths = Vec::with_capacity(names.len());
        for name in names {
            let file_name = Path::new(&name).file_name().and_then(|value| value.to_str());
            if file_name != Some(name.as_str()) || name == "." || name == ".." {
                return Err("Safetensors index contains an unsafe file path".into());
            }
            let path = directory.join(name);
            if !path.is_file() {
                return Err(format!("checkpoint shard is missing: {}", path.display()));
            }
            paths.push(path);
        }
        return Ok(paths);
    }

    let single = directory.join("model.safetensors");
    if single.is_file() {
        Ok(vec![single])
    } else {
        Err("no model.safetensors or model.safetensors.index.json found in local checkpoint".into())
    }
}
