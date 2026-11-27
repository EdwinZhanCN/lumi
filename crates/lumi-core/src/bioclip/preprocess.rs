use std::io::Cursor;

use image::{
    GenericImageView, ImageReader,
    imageops::{self, FilterType},
};

use super::{IMAGE_SHAPE, INPUT_ELEMENTS};
use crate::Error;

const SIDE: u32 = IMAGE_SHAPE[1] as u32;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.261_302_6, 0.275_777_1];

pub(super) fn decode(bytes: &[u8]) -> Result<Vec<f32>, Error> {
    let invalid_image = |err| Error::InvalidInput(format!("could not decode BioCLIP image: {err}"));
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|err| Error::InvalidInput(format!("could not identify BioCLIP image: {err}")))?;
    let image = reader.decode().map_err(invalid_image)?.into_rgb8();
    let (width, height) = image.dimensions();
    let shortest = width.min(height);
    if shortest == 0 {
        return Err(Error::InvalidInput(
            "image dimensions must be positive".into(),
        ));
    }
    // Match the checkpoint transform's short-edge resize and ties-to-even crop.
    let scaled = |size| u64::from(SIDE) * u64::from(size) / u64::from(shortest);
    let (width, height) = (scaled(width), scaled(height));
    let rgb = if shortest == SIDE {
        image
    } else {
        if image::Limits::default()
            .max_alloc
            .is_some_and(|limit| width > limit / 3 / height)
        {
            return Err(Error::InvalidInput(
                "resized BioCLIP image exceeds the image allocation limit".into(),
            ));
        }
        imageops::resize(&image, width as u32, height as u32, FilterType::CatmullRom)
    };
    let center = |size| ((f64::from(size) - f64::from(SIDE)) / 2.0).round_ties_even() as u32;
    let crop = imageops::crop_imm(&rgb, center(rgb.width()), center(rgb.height()), SIDE, SIDE);
    let mut pixels = vec![0.0; INPUT_ELEMENTS];
    let plane = SIDE as usize * SIDE as usize;
    for (channel, dst) in pixels.chunks_mut(plane).enumerate() {
        for (index, output) in dst.iter_mut().enumerate() {
            let (x, y) = (index as u32 % SIDE, index as u32 / SIDE);
            let value = f32::from(crop.get_pixel(x, y).0[channel]) / 255.0;
            *output = (value - MEAN[channel]) / STD[channel];
        }
    }
    Ok(pixels)
}
