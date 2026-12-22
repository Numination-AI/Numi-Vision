use image::{ImageFormat, Rgb, RgbImage};
use numi_vision::vision::image::inspect_image;
use std::io::Cursor;

#[test]
fn image_inspection_is_bounded_and_deterministic() {
    let image = RgbImage::from_pixel(8, 6, Rgb([0, 255, 0]));
    let mut encoded = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut encoded, ImageFormat::Png)
        .expect("encode test image");

    let result = inspect_image(encoded.get_ref()).expect("inspect image");
    assert_eq!(result.width, 8);
    assert_eq!(result.height, 6);
    assert_eq!(result.pixel_count, 48);
    assert!(result.average_rgb[1] > 0.99);
    assert!(result.average_rgb[0] < 0.01);
    assert!(result.brightness_stddev < 0.001);
}
