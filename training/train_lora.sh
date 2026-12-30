#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_ID="$(printenv MODEL_ID || true)"
DATASET_ID="$(printenv DATASET_ID || true)"
OUTPUT_DIR="$(printenv OUTPUT_DIR || true)"
DIFFUSERS_DIR="$(printenv DIFFUSERS_DIR || true)"
DIFFUSERS_REF="$(printenv DIFFUSERS_REF || true)"
TRIGGER_WORD="$(printenv TRIGGER_WORD || true)"
MAX_TRAIN_STEPS="$(printenv MAX_TRAIN_STEPS || true)"
RESOLUTION="$(printenv RESOLUTION || true)"
LEARNING_RATE="$(printenv LEARNING_RATE || true)"
RANK="$(printenv RANK || true)"
MIXED_PRECISION="$(printenv MIXED_PRECISION || true)"
NUM_PROCESSES="$(printenv NUM_PROCESSES || true)"
if [[ -z "$MODEL_ID" ]]; then MODEL_ID="black-forest-labs/FLUX.2-klein-base-4B"; fi
if [[ -z "$OUTPUT_DIR" ]]; then OUTPUT_DIR="$ROOT_DIR/artifacts/numi-vision-photo-lora"; fi
if [[ -z "$DIFFUSERS_DIR" ]]; then DIFFUSERS_DIR="$HOME/.cache/numi-vision/diffusers"; fi
if [[ -z "$DIFFUSERS_REF" ]]; then DIFFUSERS_REF="main"; fi
if [[ -z "$TRIGGER_WORD" ]]; then TRIGGER_WORD="NUMIPHOTOREAL"; fi
if [[ -z "$MAX_TRAIN_STEPS" ]]; then MAX_TRAIN_STEPS="1500"; fi
if [[ -z "$RESOLUTION" ]]; then RESOLUTION="1024"; fi
if [[ -z "$LEARNING_RATE" ]]; then LEARNING_RATE="5e-5"; fi
if [[ -z "$RANK" ]]; then RANK="16"; fi
if [[ -z "$MIXED_PRECISION" ]]; then MIXED_PRECISION="bf16"; fi
if [[ -z "$NUM_PROCESSES" ]]; then NUM_PROCESSES="1"; fi
if ! [[ "$NUM_PROCESSES" =~ ^[1-9][0-9]*$ ]]; then echo "NUM_PROCESSES must be a positive integer" >&2; exit 1; fi
if [[ "$MIXED_PRECISION" != "bf16" && "$MIXED_PRECISION" != "fp16" ]]; then echo "MIXED_PRECISION must be bf16 or fp16" >&2; exit 1; fi
if [[ -z "$DATASET_ID" ]]; then
  echo "Set DATASET_ID to the private Hugging Face dataset created by prepare_dataset.py" >&2
  exit 1
fi
command -v accelerate >/dev/null || { echo "accelerate is missing" >&2; exit 1; }
command -v git >/dev/null || { echo "git is required" >&2; exit 1; }
mkdir -p "$(dirname "$DIFFUSERS_DIR")" "$OUTPUT_DIR"
if [[ ! -d "$DIFFUSERS_DIR/.git" ]]; then
  git clone https://github.com/huggingface/diffusers.git "$DIFFUSERS_DIR"
fi
git -C "$DIFFUSERS_DIR" fetch origin "$DIFFUSERS_REF"
git -C "$DIFFUSERS_DIR" checkout --force FETCH_HEAD
TRAINER="$DIFFUSERS_DIR/examples/dreambooth/train_dreambooth_lora_flux2_klein.py"
REQUIREMENTS="$DIFFUSERS_DIR/examples/dreambooth/requirements_flux.txt"
test -f "$TRAINER" || { echo "Official FLUX.2 Klein trainer not found" >&2; exit 1; }
test -f "$REQUIREMENTS" || { echo "Official FLUX requirements not found" >&2; exit 1; }
python -m pip install -e "$DIFFUSERS_DIR"
python -m pip install -r "$REQUIREMENTS"
ACCELERATE_ARGS=(launch --num_processes=1)
if [[ "$NUM_PROCESSES" -gt 1 ]]; then
  ACCELERATE_ARGS=(launch --multi_gpu --num_processes="$NUM_PROCESSES")
fi
accelerate "${ACCELERATE_ARGS[@]}" "$TRAINER" \
  --pretrained_model_name_or_path="$MODEL_ID" \
  --dataset_name="$DATASET_ID" \
  --image_column=image \
  --caption_column=text \
  --instance_prompt="$TRIGGER_WORD" \
  --output_dir="$OUTPUT_DIR" \
  --resolution="$RESOLUTION" \
  --use_aspect_ratio_buckets \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --gradient_checkpointing \
  --cache_latents \
  --mixed_precision="$MIXED_PRECISION" \
  --optimizer=AdamW \
  --learning_rate="$LEARNING_RATE" \
  --lr_scheduler=constant_with_warmup \
  --lr_warmup_steps=100 \
  --max_train_steps="$MAX_TRAIN_STEPS" \
  --checkpointing_steps=250 \
  --checkpoints_total_limit=3 \
  --resume_from_checkpoint=latest \
  --rank="$RANK" \
  --lora_alpha="$RANK" \
  --guidance_scale=1 \
  --validation_prompt="NUMIPHOTOREAL. Editorial photograph of a modern glass house beside a quiet lake at sunrise, natural light, realistic materials, 35mm lens." \
  --num_validation_images=2 \
  --seed=42 \
  --report_to=tensorboard
echo "Training finished. Adapter output: $OUTPUT_DIR"
