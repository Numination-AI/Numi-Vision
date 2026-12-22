use image::{GenericImageView, ImageFormat};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct ImageStatistics {
    pub width: u32,
    pub height: u32,
    pub pixel_count: u64,
    pub average_rgb: [f32; 3],
    pub average_brightness: f32,
    pub brightness_stddev: f32,
}

pub const MAX_IMAGE_PIXELS: u64 = 20_000_000;

pub fn inspect_image(bytes: &[u8]) -> Result<ImageStatistics, String> {
    if bytes.is_empty() {
        return Err("image payload is empty".into());
    }

    let image = image::load_from_memory(bytes)
        .map_err(|error| format!("image decode failed: {error}"))?;
    let (width, height) = image.dimensions();
    let pixel_count = u64::from(width) * u64::from(height);

    if width == 0 || height == 0 {
        return Err("image dimensions must be non-zero".into());
    }
    if pixel_count > MAX_IMAGE_PIXELS {
        return Err(format!(
            "image contains {pixel_count} pixels; limit is {MAX_IMAGE_PIXELS}"
        ));
    }

    let rgb = image.to_rgb8();
    let mut sums = [0.0f64; 3];
    let mut brightness_sum = 0.0f64;
    let mut brightness_squared_sum = 0.0f64;

    for pixel in rgb.pixels() {
        let channels = pixel.0;
        let normalized = [
            f64::from(channels[0]) / 255.0,
            f64::from(channels[1]) / 255.0,
            f64::from(channels[2]) / 255.0,
        ];
        for channel in 0..3 {
            sums[channel] += normalized[channel];
        }

        let brightness = 0.2126 * normalized[0]
            + 0.7152 * normalized[1]
            + 0.0722 * normalized[2];
        brightness_sum += brightness;
        brightness_squared_sum += brightness * brightness;
    }

    let count = pixel_count as f64;
    let average_brightness = brightness_sum / count;
    let variance = (brightness_squared_sum / count - average_brightness.powi(2)).max(0.0);

    Ok(ImageStatistics {
        width,
        height,
        pixel_count,
        average_rgb: [
            (sums[0] / count) as f32,
            (sums[1] / count) as f32,
            (sums[2] / count) as f32,
        ],
        average_brightness: average_brightness as f32,
        brightness_stddev: variance.sqrt() as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::inspect_image;
    use image::{ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;

    #[test]
    fn inspects_a_local_png_without_claiming_semantic_recognition() {
        let image = RgbImage::from_pixel(4, 3, Rgb([255, 0, 0]));
        let mut bytes = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image)
            .write_to(&mut bytes, ImageFormat::Png)
            .expect("encode fixture");

        let stats = inspect_image(bytes.get_ref()).expect("inspect image");
        assert_eq!((stats.width, stats.height), (4, 3));
        assert_eq!(stats.pixel_count, 12);
        assert!(stats.average_rgb[0] > 0.99);
        assert!(stats.average_rgb[1] < 0.01);
        assert!(stats.brightness_stddev < 0.001);
    }

    #[test]
    fn rejects_empty_payloads() {
        assert!(inspect_image(&[]).is_err());
    }
}
