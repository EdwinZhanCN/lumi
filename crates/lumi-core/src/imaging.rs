//! Image decoding, and the OpenCV 4.10 resampling that PaddleX and the OpenCV
//! model zoo apply before inference, reproduced for 8-bit images.
//!
//! imageproc's interpolation truncates to 8 bits and its bicubic kernel is
//! Catmull-Rom, so these follow OpenCV's fixed-point arithmetic instead.

use std::{io::Cursor, sync::OnceLock};

use image::{ImageReader, Limits, Rgb, RgbImage};

use crate::Error;

/// Decodes an encoded image into 8-bit RGB.
pub(crate) fn decode_rgb(bytes: &[u8]) -> Result<RgbImage, Error> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|err| Error::InvalidInput(format!("could not identify image: {err}")))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let image = reader
        .decode()
        .map_err(|err| Error::InvalidInput(format!("could not decode image: {err}")))?
        .into_rgb8();
    if image.width() == 0 || image.height() == 0 {
        return Err(Error::InvalidInput(
            "image dimensions must be positive".into(),
        ));
    }
    Ok(image)
}

/// `cv::resize` weights have 11 fractional bits.
const RESIZE_BITS: u32 = 11;
/// `cv::warpPerspective` positions have 5 fractional bits.
const POSITION_BITS: u32 = 5;
const POSITIONS: usize = 1 << POSITION_BITS;
/// `cv::warpPerspective` weights have 15 fractional bits.
const REMAP_BITS: u32 = 15;

/// The two source indices and weights of each output position along one axis.
/// Horizontally, a position past an edge takes the edge pixel alone.
fn linear_taps(output: u32, input: u32, horizontal: bool) -> Vec<(u32, u32, i32, i32)> {
    let scale = 1.0 / (f64::from(output) / f64::from(input));
    let last = i64::from(input) - 1;
    (0..output)
        .map(|index| {
            let position = ((f64::from(index) + 0.5) * scale - 0.5) as f32;
            let floor = position.floor();
            let (mut first, mut fraction) = (floor as i64, position - floor);
            if horizontal && first < 0 {
                (first, fraction) = (0, 0.0);
            }
            if horizontal && first >= last {
                (first, fraction) = (last, 0.0);
            }
            let weight = |value: f32| (value * (1 << RESIZE_BITS) as f32).round_ties_even() as i32;
            let clamp = |value: i64| value.clamp(0, last) as u32;
            (
                clamp(first),
                clamp(first + 1),
                weight(1.0 - fraction),
                weight(fraction),
            )
        })
        .collect()
}

/// Resizes like `cv::resize` with `INTER_LINEAR`: pixel centres at half-pixel
/// offsets, replicated edges, and the rounding of its 128-bit SIMD vertical
/// pass.
pub(crate) fn resize_linear(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    let columns = linear_taps(width, image.width(), true);
    let rows = linear_taps(height, image.height(), false);
    let horizontal = |row: u32| -> Vec<i32> {
        columns
            .iter()
            .flat_map(|&(left, right, a, b)| {
                let (left, right) = (image.get_pixel(left, row).0, image.get_pixel(right, row).0);
                (0..3).map(move |c| i32::from(left[c]) * a + i32::from(right[c]) * b)
            })
            .collect()
    };
    let mut out = RgbImage::new(width, height);
    let stride = 3 * width as usize;
    for (row, &(top, bottom, a, b)) in out.chunks_exact_mut(stride).zip(&rows) {
        let (upper, lower) = (horizontal(top), horizontal(bottom));
        for (value, (upper, lower)) in row.iter_mut().zip(upper.into_iter().zip(lower)) {
            let sum = (((upper >> 4) * a) >> 16) + (((lower >> 4) * b) >> 16);
            *value = ((sum + 2) >> 2).clamp(0, 255) as u8;
        }
    }
    out
}

/// The perspective transform that takes each `from` corner to its `to` corner,
/// as `cv::getPerspectiveTransform` solves it.
pub(crate) fn perspective_transform(
    from: [[f32; 2]; 4],
    to: [[f32; 2]; 4],
) -> Option<[[f64; 3]; 3]> {
    let mut a = [[0.0f64; 8]; 8];
    let mut b = [0.0f64; 8];
    for (i, ([x, y], [u, v])) in from.into_iter().zip(to).enumerate() {
        let (x64, y64) = (f64::from(x), f64::from(y));
        a[i][..3].copy_from_slice(&[x64, y64, 1.0]);
        a[i + 4][3..6].copy_from_slice(&[x64, y64, 1.0]);
        // OpenCV multiplies the single-precision points before widening.
        a[i][6] = f64::from(-x * u);
        a[i][7] = f64::from(-y * u);
        a[i + 4][6] = f64::from(-x * v);
        a[i + 4][7] = f64::from(-y * v);
        b[i] = f64::from(u);
        b[i + 4] = f64::from(v);
    }
    // Gaussian elimination with partial pivoting, as OpenCV's LU solver.
    for i in 0..8 {
        let pivot = (i..8).fold(i, |best, j| {
            if a[j][i].abs() > a[best][i].abs() {
                j
            } else {
                best
            }
        });
        if a[pivot][i].abs() < f64::EPSILON {
            return None;
        }
        a.swap(i, pivot);
        b.swap(i, pivot);
        let d = -1.0 / a[i][i];
        for j in i + 1..8 {
            let alpha = a[j][i] * d;
            for k in i + 1..8 {
                a[j][k] += alpha * a[i][k];
            }
            b[j] += alpha * b[i];
        }
    }
    for i in (0..8).rev() {
        let s = (i + 1..8).fold(b[i], |s, k| s - a[i][k] * b[k]);
        b[i] = s / a[i][i];
    }
    Some([[b[0], b[1], b[2]], [b[3], b[4], b[5]], [b[6], b[7], 1.0]])
}

/// The inverse of a 3 × 3 matrix by its adjugate, as `cv::invert` computes it.
fn invert(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det == 0.0 {
        return None;
    }
    let d = 1.0 / det;
    Some([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * d,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * d,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * d,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * d,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * d,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * d,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * d,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * d,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * d,
        ],
    ])
}

/// OpenCV's bicubic weights, a = −0.75, at offset `x` from the second tap.
fn cubic_weights(x: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    [c0, c1, c2, 1.0 - c0 - c1 - c2]
}

/// The 4 × 4 fixed-point weights for every pair of 1/32-pixel offsets, as
/// OpenCV's `initInterTab2D` rounds them and makes each table sum to one.
fn cubic_table() -> &'static [[i32; 16]] {
    static TABLE: OnceLock<Vec<[i32; 16]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let weights: Vec<_> = (0..POSITIONS)
            .map(|offset| cubic_weights(offset as f32 / POSITIONS as f32))
            .collect();
        let one = 1 << REMAP_BITS;
        (0..POSITIONS * POSITIONS)
            .map(|index| {
                let (row, column) = (weights[index / POSITIONS], weights[index % POSITIONS]);
                let mut cell: [i32; 16] = std::array::from_fn(|k| {
                    let value = row[k / 4] * column[k % 4] * one as f32;
                    (value.round_ties_even() as i32).clamp(i16::MIN.into(), i16::MAX.into())
                });
                let excess = cell.iter().sum::<i32>() - one;
                if excess != 0 {
                    // The smallest or largest weight in rows and columns 2 and
                    // 3 takes the rounding error.
                    let (mut low, mut high) = (10, 10);
                    for k in [10, 11, 14, 15] {
                        if cell[k] < cell[low] {
                            low = k;
                        } else if cell[k] > cell[high] {
                            high = k;
                        }
                    }
                    cell[if excess < 0 { high } else { low }] -= excess;
                }
                cell
            })
            .collect()
    })
}

/// Warps like `cv::warpPerspective` with `INTER_CUBIC` and `BORDER_REPLICATE`
/// onto a `width` × `height` image, where `transform` takes source positions
/// to output positions.
pub(crate) fn warp_perspective_cubic(
    image: &RgbImage,
    transform: &[[f64; 3]; 3],
    width: u32,
    height: u32,
) -> Option<RgbImage> {
    let m = invert(transform)?;
    let table = cubic_table();
    let (last_x, last_y) = (i64::from(image.width()) - 1, i64::from(image.height()) - 1);
    Some(RgbImage::from_fn(width, height, |x, y| {
        let (x, y) = (f64::from(x), f64::from(y));
        let w = m[2][0] * x + m[2][1] * y + m[2][2];
        let w = if w == 0.0 { 0.0 } else { POSITIONS as f64 / w };
        let fixed = |row: [f64; 3]| {
            let value = (row[0] * x + row[1] * y + row[2]) * w;
            value
                .clamp(f64::from(i32::MIN), f64::from(i32::MAX))
                .round_ties_even() as i64
        };
        let (sx, sy) = (fixed(m[0]), fixed(m[1]));
        let cell = &table[(sy & (POSITIONS as i64 - 1)) as usize * POSITIONS
            + (sx & (POSITIONS as i64 - 1)) as usize];
        let whole = |value: i64| (value >> POSITION_BITS).clamp(i16::MIN.into(), i16::MAX.into());
        let (left, top) = (whole(sx) - 1, whole(sy) - 1);
        let mut sums = [0i32; 3];
        for row in 0..4 {
            let source_y = (top + row).clamp(0, last_y) as u32;
            for column in 0..4 {
                let source_x = (left + column).clamp(0, last_x) as u32;
                let pixel = image.get_pixel(source_x, source_y).0;
                let weight = cell[row as usize * 4 + column as usize];
                for (sum, value) in sums.iter_mut().zip(pixel) {
                    *sum += i32::from(value) * weight;
                }
            }
        }
        Rgb(sums.map(|sum| ((sum + (1 << (REMAP_BITS - 1))) >> REMAP_BITS).clamp(0, 255) as u8))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_resize_keeps_edges_and_an_identity_size() {
        let image = RgbImage::from_fn(5, 3, |x, y| Rgb([(x * 40) as u8, (y * 100) as u8, 7]));
        assert_eq!(resize_linear(&image, 5, 3), image);
        // Doubling the width reads between columns and repeats the last one.
        let wide = resize_linear(&image, 10, 3);
        assert_eq!(wide.get_pixel(0, 0)[0], 0);
        assert_eq!(wide.get_pixel(1, 0)[0], 10);
        assert_eq!(wide.get_pixel(9, 2)[0], 160);
        assert_eq!(wide.get_pixel(9, 2)[1], 200);
    }

    #[test]
    fn cubic_tables_sum_to_one() {
        assert!(
            cubic_table()
                .iter()
                .all(|cell| cell.iter().sum::<i32>() == 1 << REMAP_BITS)
        );
    }

    #[test]
    fn cubic_warp_replicates_the_border() {
        let image = RgbImage::from_fn(4, 4, |x, _| Rgb([(x * 50) as u8, 0, 0]));
        let shift = |dx: f32| {
            let corners = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
            perspective_transform(corners.map(|[x, y]| [x + dx, y]), corners).unwrap()
        };
        let left = warp_perspective_cubic(&image, &shift(-10.0), 4, 1).unwrap();
        assert!(left.pixels().all(|pixel| pixel[0] == 0));
        let right = warp_perspective_cubic(&image, &shift(10.0), 4, 1).unwrap();
        assert!(right.pixels().all(|pixel| pixel[0] == 150));
        assert_eq!(
            warp_perspective_cubic(&image, &shift(0.0), 4, 4).unwrap(),
            image
        );
    }
}
