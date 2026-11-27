//! PP-OCRv6 tiny text detection, text line orientation and recognition.
//!
//! The pipeline follows the PaddleX 3.7 OCR pipeline with PaddleOCR's
//! default settings and without document preprocessing:
//!
//! 1. The DB detector finds text boxes, ordered top to bottom and left to
//!    right as `SortQuadBoxes` orders them.
//! 2. Each box is cropped upright with a perspective warp. A crop at least 1.5
//!    times as tall as it is wide turns a quarter turn counterclockwise.
//! 3. `PP-LCNet_x1_0_textline_ori` decides whether each crop is upside down.
//! 4. The CTC recognizer reads each crop.
//!
//! Every session takes fixed shapes. The manifest lists the detector's input
//! shapes, and an image is resized straight to the one nearest its aspect
//! ratio, as `DetResizeForTest` resizes straight to its rounded size. The
//! detector never reads padding: its squeeze-and-excitation blocks average
//! over the whole input, so padding would change every box. A recognizer
//! reads a crop padded on the right to the narrowest recognizer width that
//! holds it, the zero padding PaddleX applies within a batch.

use std::path::Path;

use image::{GrayImage, Luma, RgbImage};
use imageproc::{
    contours::find_contours,
    drawing::draw_polygon_mut,
    geometric_transformations::{rotate180_mut, rotate270},
    geometry::convex_hull,
    point::Point,
};
use iree_runtime::{BufferView, Session};
use serde::Deserialize;

use crate::{
    Backend, Error, GPU_IN_FLIGHT, InferenceDevice, SemaphoreRing,
    imaging::{decode_rgb, perspective_transform, resize_linear, warp_perspective_cubic},
    invoke_each,
    repository::{Artifact, ModelBuild, read_manifest, repository_error, require_v1},
};

pub const MODEL_ID: &str = lumi_config::catalog::PP_OCRV6_TINY;
/// BCP 47 tags of the languages on the recognizer's model card.
pub const LANGUAGES: &str = "zh,en";

const ENTRY: &str = "module.PaddlePaddle Graph in PIR mode";
const THRESHOLD: f32 = 0.3;
const BOX_THRESHOLD: f64 = 0.6;
const UNCLIP_RATIO: f64 = 1.5;
/// The `max_candidates` of the detector's own `inference.yml`.
const MAX_CANDIDATES: usize = 3000;
const MIN_SIZE: f64 = 3.0;
const IMAGENET_MEAN: [f64; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f64; 3] = [0.229, 0.224, 0.225];
const ORIENTATION_WIDTH: u32 = 160;
const ORIENTATION_HEIGHT: u32 = 80;
const LINE_HEIGHT: u32 = 48;
const MIN_LINE_WIDTH: u32 = 320;
const MAX_LINE_WIDTH: u32 = 3200;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    model_id: String,
    /// The recognizer's characters, one per line.
    dictionary: Artifact,
    detector: Vec<DetectorShape>,
    classifier: Vec<ModelBuild>,
    recognizer: Vec<RecognizerWidth>,
}

/// The detector builds for one input shape.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DetectorShape {
    width: u32,
    height: u32,
    builds: Vec<ModelBuild>,
}

/// The recognizer builds for one input width.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecognizerWidth {
    width: u32,
    builds: Vec<ModelBuild>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextRegion {
    pub text: String,
    /// The mean probability of the recognized characters; zero without any.
    pub confidence: f32,
    /// Top-left, top-right, bottom-right and bottom-left corners of the text
    /// in the decoded image's pixel coordinates.
    pub polygon: [[i32; 2]; 4],
}

type Quad = [[f64; 2]; 4];

pub struct PpOcrV6Tiny {
    /// Detectors by input width and height.
    detectors: Vec<((u32, u32), Session)>,
    classifier: Session,
    /// Recognizers by ascending input width; the widest takes
    /// [`MAX_LINE_WIDTH`].
    recognizers: Vec<(u32, Session)>,
    /// CTC classes: the blank, the dictionary, then a space.
    characters: Vec<String>,
    /// The `$async` ring of a GPU session; CPU sessions call synchronously.
    ring: Option<SemaphoreRing>,
}

impl PpOcrV6Tiny {
    pub fn load(path: &Path, backend: Backend) -> Result<Self, Error> {
        let manifest: Manifest = read_manifest(path)?;
        require_v1(path, manifest.schema_version)?;
        if manifest.model_id != MODEL_ID {
            return Err(repository_error(path, format!("expected {MODEL_ID}")));
        }
        let root = path.parent().unwrap_or_else(|| Path::new(""));
        let device = InferenceDevice::open(backend)?;
        let load = |builds: &[ModelBuild], abi| {
            ModelBuild::select(builds, path, backend)?.load_batch_one(&device, root, ENTRY, abi)
        };
        let detectors = manifest
            .detector
            .iter()
            .map(|shape| Ok(((shape.width, shape.height), load(&shape.builds, "0r_r")?)))
            .collect::<Result<Vec<_>, Error>>()?;
        if detectors.is_empty() {
            return Err(repository_error(path, "no detector shape"));
        }
        for (index, ((width, height), _)) in detectors.iter().enumerate() {
            // The detector's feature maps are 1/32 of its input.
            if *width == 0 || *height == 0 || width % 32 != 0 || height % 32 != 0 {
                return Err(repository_error(
                    path,
                    "detector sides must be positive multiples of 32",
                ));
            }
            if detectors[..index]
                .iter()
                .any(|(shape, _)| shape == &(*width, *height))
            {
                return Err(repository_error(path, "duplicate detector shape"));
            }
        }
        let classifier = load(&manifest.classifier, "0r_r")?;
        let mut recognizers = manifest
            .recognizer
            .iter()
            .map(|group| Ok((group.width, load(&group.builds, "0r_rr")?)))
            .collect::<Result<Vec<_>, Error>>()?;
        recognizers.sort_by_key(|(width, _)| *width);
        if recognizers.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(repository_error(path, "duplicate recognizer width"));
        }
        if recognizers.last().map(|(width, _)| *width) != Some(MAX_LINE_WIDTH) {
            return Err(repository_error(
                path,
                format!("the widest recognizer must take {MAX_LINE_WIDTH} pixels"),
            ));
        }
        let (dictionary_path, contents) = manifest.dictionary.open(root)?;
        let dictionary = std::str::from_utf8(&contents)
            .map_err(|err| repository_error(&dictionary_path, err))?;
        let characters = std::iter::once("")
            .chain(dictionary.lines())
            .chain([" "])
            .map(str::to_owned)
            .collect();
        let ring = (backend != Backend::Cpu)
            .then(|| SemaphoreRing::new(classifier.device(), GPU_IN_FLIGHT))
            .transpose()?;
        Ok(Self {
            detectors,
            classifier,
            recognizers,
            characters,
            ring,
        })
    }

    pub fn warmup(&mut self) -> Result<(), Error> {
        for index in 0..self.detectors.len() {
            let (width, height) = self.detectors[index].0;
            self.detect(&RgbImage::new(width, height))?;
        }
        self.upside_down(&[RgbImage::new(MIN_LINE_WIDTH, LINE_HEIGHT)])?;
        let lines: Vec<_> = self
            .recognizers
            .iter()
            .map(|(width, _)| RgbImage::new(*width, LINE_HEIGHT))
            .collect();
        self.read(&lines)?;
        Ok(())
    }

    /// Detects and reads the text lines of an image in reading order.
    pub fn recognize(&mut self, bytes: &[u8]) -> Result<Vec<TextRegion>, Error> {
        let image = decode_rgb(bytes)?;
        let (polygons, mut crops): (Vec<_>, Vec<_>) = sort_boxes(self.detect(&image)?)
            .into_iter()
            .filter_map(|polygon| crop_line(&image, polygon).map(|crop| (polygon, crop)))
            .unzip();
        let flips = self.upside_down(&crops)?;
        for (crop, upside_down) in crops.iter_mut().zip(flips) {
            if upside_down {
                rotate180_mut(crop);
            }
        }
        Ok(polygons
            .into_iter()
            .zip(self.read(&crops)?)
            .map(|(polygon, (text, confidence))| TextRegion {
                text,
                confidence,
                polygon,
            })
            .collect())
    }

    /// Text boxes in `image` coordinates, in contour order.
    fn detect(&mut self, image: &RgbImage) -> Result<Vec<[[i32; 2]; 4]>, Error> {
        let shapes = self.detectors.iter().map(|(shape, _)| *shape);
        let ((width, height), detector) =
            &self.detectors[nearest_shape(shapes, image.width(), image.height())];
        let (width, height) = (*width, *height);
        let (columns, rows) = (width as usize, height as usize);
        let plane = columns * rows;
        let mut pixels = vec![0.0; 3 * plane];
        // The detector reads BGR with ImageNet normalization in that order.
        let (scale, offset) = normalization(IMAGENET_MEAN, IMAGENET_STD, 1.0 / 255.0);
        for (x, y, rgb) in resize_linear(image, width, height).enumerate_pixels() {
            for (channel, value) in rgb.0.into_iter().rev().enumerate() {
                pixels[channel * plane + y as usize * columns + x as usize] =
                    f32::from(value) * scale[channel] + offset[channel];
            }
        }
        let input = BufferView::from_slice(detector.device(), &[1, 3, rows, columns], &pixels)?;
        let output = detector.call(ENTRY)?.invoke_with(&[&input])?;
        let [map] = output.as_slice() else {
            return Err(Error::IncompatibleModel(
                "expected one text probability map".into(),
            ));
        };
        if map.shape() != [1, 1, rows, columns] {
            return Err(Error::IncompatibleModel(
                "unexpected text probability map shape".into(),
            ));
        }
        Ok(boxes_from_bitmap(
            &map.to_vec::<f32>()?,
            width,
            height,
            image.dimensions(),
        ))
    }

    /// Whether the orientation classifier finds each crop upside down.
    fn upside_down(&mut self, crops: &[RgbImage]) -> Result<Vec<bool>, Error> {
        let classifier = &self.classifier;
        // The classifier reads RGB with ImageNet normalization.
        let (scale, offset) = normalization(IMAGENET_MEAN, IMAGENET_STD, 1.0 / 255.0);
        invoke_each(
            classifier,
            ENTRY,
            self.ring.as_mut(),
            crops.len(),
            |index| {
                let resized = resize_linear(&crops[index], ORIENTATION_WIDTH, ORIENTATION_HEIGHT);
                let plane = (ORIENTATION_WIDTH * ORIENTATION_HEIGHT) as usize;
                let mut pixels = vec![0.0; 3 * plane];
                for (x, y, rgb) in resized.enumerate_pixels() {
                    for (channel, value) in rgb.0.into_iter().enumerate() {
                        pixels[channel * plane + (y * ORIENTATION_WIDTH + x) as usize] =
                            f32::from(value) * scale[channel] + offset[channel];
                    }
                }
                Ok(BufferView::from_slice(
                    classifier.device(),
                    &[
                        1,
                        3,
                        ORIENTATION_HEIGHT as usize,
                        ORIENTATION_WIDTH as usize,
                    ],
                    &pixels,
                )?)
            },
            |_, output| {
                let [scores] = output.as_slice() else {
                    return Err(Error::IncompatibleModel(
                        "expected one orientation score tensor".into(),
                    ));
                };
                let scores: Vec<f32> = scores.to_vec()?;
                let [upright, flipped] = scores[..] else {
                    return Err(Error::IncompatibleModel(
                        "expected two orientation scores".into(),
                    ));
                };
                // The first of equal scores wins, as with NumPy's argmax.
                Ok(flipped > upright)
            },
        )
    }

    /// The text and confidence of each upright crop.
    fn read(&mut self, crops: &[RgbImage]) -> Result<Vec<(String, f32)>, Error> {
        let widths: Vec<_> = crops
            .iter()
            .map(|crop| line_widths(crop.width(), crop.height()))
            .collect();
        let mut lines = vec![(String::new(), 0.0); crops.len()];
        let characters = &self.characters;
        for (bucket, session) in &self.recognizers {
            let members: Vec<usize> = (0..crops.len())
                .filter(|&index| {
                    let needed = widths[index].0;
                    self.recognizers
                        .iter()
                        .find(|(width, _)| *width >= needed)
                        .is_some_and(|(width, _)| width == bucket)
                })
                .collect();
            if members.is_empty() {
                continue;
            }
            let bucket = *bucket as usize;
            let read = invoke_each(
                session,
                ENTRY,
                self.ring.as_mut(),
                members.len(),
                |member| {
                    let index = members[member];
                    let resized = resize_linear(&crops[index], widths[index].1, LINE_HEIGHT);
                    // The recognizer reads BGR scaled to [-1, 1], zero on the
                    // right of the resized crop.
                    let plane = LINE_HEIGHT as usize * bucket;
                    let mut pixels = vec![0.0; 3 * plane];
                    for (x, y, rgb) in resized.enumerate_pixels() {
                        for (channel, value) in rgb.0.into_iter().rev().enumerate() {
                            pixels[channel * plane + y as usize * bucket + x as usize] =
                                (f32::from(value) / 255.0 - 0.5) / 0.5;
                        }
                    }
                    Ok(BufferView::from_slice(
                        session.device(),
                        &[1, 3, LINE_HEIGHT as usize, bucket],
                        &pixels,
                    )?)
                },
                |_, output| decode_ctc(characters, &output),
            )?;
            for (index, line) in members.into_iter().zip(read) {
                lines[index] = line;
            }
        }
        Ok(lines)
    }
}

/// Per-channel scale and offset that compute `(value * unit - mean) / std` in
/// one multiply-add, as PaddleX's `NormalizeImage` does in `float32`.
fn normalization(mean: [f64; 3], std: [f64; 3], unit: f64) -> ([f32; 3], [f32; 3]) {
    (
        std::array::from_fn(|channel| (unit / std[channel]) as f32),
        std::array::from_fn(|channel| (-mean[channel] / std[channel]) as f32),
    )
}

/// The index of the shape nearest an image's aspect ratio.
fn nearest_shape(shapes: impl Iterator<Item = (u32, u32)>, width: u32, height: u32) -> usize {
    let aspect = |width: u32, height: u32| (f64::from(width) / f64::from(height)).ln();
    let image = aspect(width, height);
    shapes
        .map(|(width, height)| (aspect(width, height) - image).abs())
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0, |(index, _)| index)
}

/// Text boxes from the detector's probability map, as DBPostProcess's
/// `boxes_from_bitmap`, scaled onto `(dest_width, dest_height)`.
fn boxes_from_bitmap(
    probability: &[f32],
    width: u32,
    height: u32,
    (dest_width, dest_height): (u32, u32),
) -> Vec<[[i32; 2]; 4]> {
    let bitmap = GrayImage::from_fn(width, height, |x, y| {
        Luma([u8::from(probability[(y * width + x) as usize] > THRESHOLD) * 255])
    });
    let scale_x = f64::from(dest_width) / f64::from(width);
    let scale_y = f64::from(dest_height) / f64::from(height);
    let mut boxes = Vec::new();
    for contour in find_contours::<i32>(&bitmap).iter().take(MAX_CANDIDATES) {
        let (corners, short_side) = mini_box(&contour.points);
        if short_side < MIN_SIZE || box_score(probability, width, height, &corners) < BOX_THRESHOLD
        {
            continue;
        }
        let expanded = unclip(&corners);
        if expanded.is_empty() {
            continue;
        }
        let (corners, short_side) = mini_box(&expanded);
        if short_side < MIN_SIZE + 2.0 {
            continue;
        }
        let scale = |value: f64, factor: f64, max: u32| {
            (value * factor)
                .round_ties_even()
                .clamp(0.0, f64::from(max)) as i32
        };
        boxes.push(corners.map(|[x, y]| {
            [
                scale(x, scale_x, dest_width),
                scale(y, scale_y, dest_height),
            ]
        }));
    }
    boxes
}

/// The minimum-area rectangle around `points`, ordered like DBPostProcess's
/// `get_mini_boxes`, and the length of its shorter side.
fn mini_box(points: &[Point<i32>]) -> (Quad, f64) {
    let (corners, short_side) = min_area_rect(points);
    (order_corners(corners), short_side)
}

/// The rectangle of least area around `points` and its shorter side, like
/// OpenCV's `minAreaRect` with `boxPoints`.
fn min_area_rect(points: &[Point<i32>]) -> (Quad, f64) {
    let hull = convex_hull(points.to_vec());
    let at = |point: &Point<i32>| [f64::from(point.x), f64::from(point.y)];
    match hull.as_slice() {
        [] => return ([[0.0; 2]; 4], 0.0),
        [point] => return ([at(point); 4], 0.0),
        [first, second] => return ([at(first), at(second), at(second), at(first)], 0.0),
        _ => {}
    }
    let mut best = ([[0.0; 2]; 4], 0.0, f64::INFINITY);
    for (index, start) in hull.iter().enumerate() {
        let end = hull[(index + 1) % hull.len()];
        let (dx, dy) = (f64::from(end.x - start.x), f64::from(end.y - start.y));
        let length = dx.hypot(dy);
        if length == 0.0 {
            continue;
        }
        // Measure every hull point along this edge and across it.
        let (ux, uy) = (dx / length, dy / length);
        let (mut along, mut across) = (
            (f64::INFINITY, f64::NEG_INFINITY),
            (f64::INFINITY, f64::NEG_INFINITY),
        );
        for point in &hull {
            let [x, y] = at(point);
            let (u, v) = (x * ux + y * uy, y * ux - x * uy);
            along = (along.0.min(u), along.1.max(u));
            across = (across.0.min(v), across.1.max(v));
        }
        let (long, wide) = (along.1 - along.0, across.1 - across.0);
        if long * wide < best.2 {
            let corner = |u: f64, v: f64| [u * ux - v * uy, u * uy + v * ux];
            best = (
                [
                    corner(along.0, across.0),
                    corner(along.1, across.0),
                    corner(along.1, across.1),
                    corner(along.0, across.1),
                ],
                long.min(wide),
                long * wide,
            );
        }
    }
    (best.0, best.1)
}

/// Orders rectangle corners top-left, top-right, bottom-right, bottom-left,
/// as `get_mini_boxes` orders OpenCV's `boxPoints`.
fn order_corners(mut corners: Quad) -> Quad {
    corners.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (first, fourth) = if corners[1][1] > corners[0][1] {
        (0, 1)
    } else {
        (1, 0)
    };
    let (second, third) = if corners[3][1] > corners[2][1] {
        (2, 3)
    } else {
        (3, 2)
    };
    [
        corners[first],
        corners[second],
        corners[third],
        corners[fourth],
    ]
}

/// The mean probability inside a box, as DBPostProcess's `box_score_fast`.
fn box_score(probability: &[f32], width: u32, height: u32, corners: &Quad) -> f64 {
    let bounds = |axis: usize, side: u32| {
        let values = corners.map(|corner| corner[axis]);
        let low = values.into_iter().fold(f64::INFINITY, f64::min).floor();
        let high = values.into_iter().fold(f64::NEG_INFINITY, f64::max).ceil();
        let last = i64::from(side) - 1;
        ((low as i64).clamp(0, last), (high as i64).clamp(0, last))
    };
    let ((x_min, x_max), (y_min, y_max)) = (bounds(0, width), bounds(1, height));
    let mut mask = GrayImage::new((x_max - x_min + 1) as u32, (y_max - y_min + 1) as u32);
    let polygon =
        corners.map(|[x, y]| Point::new((x - x_min as f64) as i32, (y - y_min as f64) as i32));
    draw_polygon_mut(&mut mask, &polygon, Luma([1]));
    let (mut sum, mut count) = (0.0, 0_u32);
    for (x, y, inside) in mask.enumerate_pixels() {
        if inside[0] != 0 {
            let index =
                (y_min as usize + y as usize) * width as usize + x_min as usize + x as usize;
            sum += f64::from(probability[index]);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / f64::from(count)
    }
}

/// The vertices of a box grown by `area * UNCLIP_RATIO / perimeter`, as
/// DBPostProcess's `unclip` computes them with pyclipper: Clipper 6.4.2's
/// round-joined offset of the box truncated to integers.
fn unclip(corners: &Quad) -> Vec<Point<i32>> {
    let edge = |index: usize| (corners[index], corners[(index + 1) % 4]);
    let area = (0..4)
        .map(|index| {
            let ([x0, y0], [x1, y1]) = edge(index);
            x0 * y1 - x1 * y0
        })
        .sum::<f64>()
        .abs()
        / 2.0;
    let perimeter: f64 = (0..4)
        .map(|index| {
            let ([x0, y0], [x1, y1]) = edge(index);
            (x1 - x0).hypot(y1 - y0)
        })
        .sum();
    let delta = area * UNCLIP_RATIO / perimeter;
    // ClipperOffset::AddPath drops repeated and closing points.
    let mut path: Vec<[i64; 2]> = Vec::with_capacity(4);
    for [x, y] in corners {
        let point = [*x as i64, *y as i64];
        if path.last() != Some(&point) {
            path.push(point);
        }
    }
    while path.len() > 1 && path.first() == path.last() {
        path.pop();
    }
    if path.len() < 3 || delta.is_nan() || delta <= 0.0 {
        return Vec::new();
    }
    // FixOrientations gives the path a positive Clipper area.
    let signed_area: f64 = (0..path.len())
        .map(|index| {
            let previous = path[(index + path.len() - 1) % path.len()];
            let point = path[index];
            (previous[0] + point[0]) as f64 * (previous[1] - point[1]) as f64
        })
        .sum::<f64>()
        * -0.5;
    if signed_area < 0.0 {
        path.reverse();
    }
    let round = |value: f64| {
        (if value < 0.0 {
            value - 0.5
        } else {
            value + 0.5
        }) as i64
    };
    let tolerance = if 0.25 > delta * 0.25 {
        delta * 0.25
    } else {
        0.25
    };
    let mut steps = std::f64::consts::PI / (1.0 - tolerance / delta).acos();
    if steps > delta * std::f64::consts::PI {
        steps = delta * std::f64::consts::PI;
    }
    let (sin, cos) = (std::f64::consts::TAU / steps).sin_cos();
    let steps_per_radian = steps / std::f64::consts::TAU;
    let normals: Vec<[f64; 2]> = (0..path.len())
        .map(|index| {
            let (start, end) = (path[index], path[(index + 1) % path.len()]);
            let (dx, dy) = ((end[0] - start[0]) as f64, (end[1] - start[1]) as f64);
            if dx == 0.0 && dy == 0.0 {
                return [0.0, 0.0];
            }
            let scale = 1.0 / (dx * dx + dy * dy).sqrt();
            [dy * scale, -dx * scale]
        })
        .collect();
    let mut out = Vec::new();
    let push = |out: &mut Vec<Point<i32>>, point: [i64; 2], normal: [f64; 2]| {
        out.push(Point::new(
            round(point[0] as f64 + normal[0] * delta) as i32,
            round(point[1] as f64 + normal[1] * delta) as i32,
        ));
    };
    // ClipperOffset::OffsetPoint with jtRound, including its early return
    // that keeps `k` for a nearly straight joint.
    let mut k = path.len() - 1;
    for j in 0..path.len() {
        let (nk, nj) = (normals[k], normals[j]);
        let mut sin_a = nk[0] * nj[1] - nj[0] * nk[1];
        let cos_a = nk[0] * nj[0] + nk[1] * nj[1];
        if (sin_a * delta).abs() < 1.0 {
            if cos_a > 0.0 {
                push(&mut out, path[j], nk);
                continue;
            }
        } else {
            sin_a = sin_a.clamp(-1.0, 1.0);
        }
        if sin_a * delta < 0.0 {
            push(&mut out, path[j], nk);
            out.push(Point::new(path[j][0] as i32, path[j][1] as i32));
            push(&mut out, path[j], nj);
        } else {
            let angle = sin_a.atan2(cos_a);
            let arc_steps = (round(steps_per_radian * angle.abs()) as i32).max(1);
            let [mut x, mut y] = nk;
            for _ in 0..arc_steps {
                push(&mut out, path[j], [x, y]);
                (x, y) = (x * cos - sin * y, x * sin + y * cos);
            }
            push(&mut out, path[j], nj);
        }
        k = j;
    }
    out
}

/// Orders boxes top to bottom, swapping neighbours whose tops lie within 10
/// pixels into left-to-right order, as `SortQuadBoxes` does.
fn sort_boxes(mut boxes: Vec<[[i32; 2]; 4]>) -> Vec<[[i32; 2]; 4]> {
    boxes.sort_by_key(|corners| (corners[0][1], corners[0][0]));
    for end in 0..boxes.len().saturating_sub(1) {
        for index in (0..=end).rev() {
            if (boxes[index + 1][0][1] - boxes[index][0][1]).abs() < 10
                && boxes[index + 1][0][0] < boxes[index][0][0]
            {
                boxes.swap(index, index + 1);
            } else {
                break;
            }
        }
    }
    boxes
}

/// Crops a text box upright, as `CropByPolys` does for quad boxes.
fn crop_line(image: &RgbImage, polygon: [[i32; 2]; 4]) -> Option<RgbImage> {
    let (corners, _) = mini_box(&polygon.map(|[x, y]| Point::new(x, y)));
    // `cv::boxPoints` gives single-precision corners, and NumPy measures the
    // sides in single precision.
    let corners = corners.map(|[x, y]| [x as f32, y as f32]);
    let distance = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let width = distance(corners[0], corners[1]).max(distance(corners[2], corners[3])) as u32;
    let height = distance(corners[0], corners[3]).max(distance(corners[1], corners[2])) as u32;
    if width == 0 || height == 0 {
        return None;
    }
    let (w, h) = (width as f32, height as f32);
    let to_crop = perspective_transform(corners, [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])?;
    let crop = warp_perspective_cubic(image, &to_crop, width, height)?;
    Some(if f64::from(height) / f64::from(width) >= 1.5 {
        rotate270(&crop)
    } else {
        crop
    })
}

/// The tensor width that `OCRReisizeNormImg` gives a crop and the width of
/// the resized crop within it.
fn line_widths(width: u32, height: u32) -> (u32, u32) {
    let aspect = f64::from(width) / f64::from(height);
    let ratio = (f64::from(MIN_LINE_WIDTH) / f64::from(LINE_HEIGHT)).max(aspect);
    let tensor = (f64::from(LINE_HEIGHT) * ratio) as u32;
    if tensor > MAX_LINE_WIDTH {
        return (MAX_LINE_WIDTH, MAX_LINE_WIDTH);
    }
    let resized = (f64::from(LINE_HEIGHT) * aspect).ceil() as u32;
    (tensor, resized.min(tensor))
}

/// Greedy CTC decoding as `CTCLabelDecode`: drop repeats, then blanks.
fn decode_ctc(characters: &[String], output: &[BufferView]) -> Result<(String, f32), Error> {
    let [indices, probabilities] = output else {
        return Err(Error::IncompatibleModel(
            "expected CTC indices and probabilities".into(),
        ));
    };
    let indices: Vec<i32> = indices.to_vec()?;
    let probabilities: Vec<f32> = probabilities.to_vec()?;
    if indices.len() != probabilities.len() {
        return Err(Error::IncompatibleModel(
            "CTC indices and probabilities differ in length".into(),
        ));
    }
    let mut text = String::new();
    let (mut sum, mut count) = (0.0, 0_u32);
    let mut previous = None;
    for (&index, &probability) in indices.iter().zip(&probabilities) {
        let class = usize::try_from(index)
            .ok()
            .filter(|&class| class < characters.len())
            .ok_or_else(|| Error::IncompatibleModel("CTC class outside the dictionary".into()))?;
        if class != 0 && previous != Some(class) {
            text.push_str(&characters[class]);
            sum += f64::from(probability);
            count += 1;
        }
        previous = Some(class);
    }
    let confidence = if count == 0 {
        0.0
    } else {
        (sum / f64::from(count)) as f32
    };
    Ok((text, confidence))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_take_the_shape_nearest_their_aspect_ratio() {
        let shapes = [
            (800, 800),
            (800, 608),
            (608, 800),
            (800, 544),
            (544, 800),
            (800, 384),
            (384, 800),
        ];
        let nearest = |width, height| shapes[nearest_shape(shapes.into_iter(), width, height)];
        assert_eq!(nearest(800, 533), (800, 544));
        assert_eq!(nearest(6000, 4000), (800, 544));
        assert_eq!(nearest(600, 800), (608, 800));
        assert_eq!(nearest(640, 800), (608, 800));
        assert_eq!(nearest(1000, 1000), (800, 800));
        assert_eq!(nearest(1179, 2556), (384, 800));
        assert_eq!(nearest(5000, 50), (800, 384));
    }

    #[test]
    fn line_widths_follow_ocr_resize_norm_img() {
        assert_eq!(line_widths(100, 48), (320, 100));
        assert_eq!(line_widths(1000, 48), (1000, 1000));
        assert_eq!(line_widths(101, 30), (320, 162));
        assert_eq!(line_widths(70_000, 48), (3200, 3200));
        assert_eq!(line_widths(333, 17), (940, 940));
    }

    #[test]
    fn boxes_sort_by_rows_then_columns() {
        let at = |x, y| [[x, y], [x + 10, y], [x + 10, y + 5], [x, y + 5]];
        let sorted = sort_boxes(vec![at(50, 12), at(0, 40), at(10, 5), at(30, 20)]);
        // 30,20 lies within 10 pixels of 50,12 and to its left.
        assert_eq!(sorted, vec![at(10, 5), at(30, 20), at(50, 12), at(0, 40)]);
        let sorted = sort_boxes(vec![at(50, 3), at(10, 5)]);
        assert_eq!(sorted, vec![at(10, 5), at(50, 3)]);
    }

    #[test]
    fn min_area_rect_finds_a_rotated_rectangle() {
        let points = [(0, 10), (10, 0), (30, 20), (20, 30)].map(|(x, y)| Point::new(x, y));
        let (corners, short_side) = mini_box(&points);
        assert!((short_side - 200_f64.sqrt()).abs() < 1e-9);
        let expected = [[10.0, 0.0], [30.0, 20.0], [20.0, 30.0], [0.0, 10.0]];
        for (corner, expected) in corners.iter().zip(expected) {
            assert!(
                (corner[0] - expected[0]).abs() < 1e-9 && (corner[1] - expected[1]).abs() < 1e-9
            );
        }
    }

    #[test]
    fn unclip_matches_pyclipper() {
        // pyclipper 1.4.0's PyclipperOffset with JT_ROUND and ET_CLOSEDPOLYGON
        // at DBPostProcess's distance for ratio 1.5, as sorted vertices.
        let cases: [(Quad, &[(i32, i32)]); 3] = [
            (
                [[10.7, 5.3], [50.9, 5.3], [50.9, 20.6], [10.7, 20.6]],
                &[
                    (2, 5),
                    (2, 20),
                    (3, 1),
                    (3, 25),
                    (5, -2),
                    (6, 27),
                    (10, -3),
                    (10, 28),
                    (50, -3),
                    (50, 28),
                    (54, -2),
                    (55, 27),
                    (57, 0),
                    (57, 24),
                    (58, 5),
                    (58, 20),
                ],
            ),
            (
                [[3.2, 40.9], [60.1, 20.4], [66.8, 39.0], [9.9, 59.5]],
                &[
                    (-8, 39),
                    (-8, 43),
                    (-7, 34),
                    (-3, 31),
                    (-2, 62),
                    (-1, 29),
                    (0, 66),
                    (4, 69),
                    (8, 70),
                    (13, 70),
                    (56, 9),
                    (61, 9),
                    (65, 10),
                    (69, 13),
                    (70, 50),
                    (71, 17),
                    (72, 48),
                    (76, 45),
                    (77, 36),
                    (77, 40),
                ],
            ),
            (
                [[100.5, 7.25], [180.75, 7.25], [180.75, 11.5], [100.5, 11.5]],
                &[
                    (97, 7),
                    (97, 11),
                    (98, 5),
                    (98, 13),
                    (100, 4),
                    (100, 14),
                    (180, 4),
                    (180, 14),
                    (182, 5),
                    (182, 13),
                    (183, 7),
                    (183, 11),
                ],
            ),
        ];
        for (corners, expected) in cases {
            let mut points: Vec<_> = unclip(&corners).iter().map(|p| (p.x, p.y)).collect();
            points.sort();
            points.dedup();
            assert_eq!(points, expected);
        }
    }

    #[test]
    fn ctc_decoding_drops_repeats_and_blanks() {
        let device = InferenceDevice::open(Backend::Cpu).unwrap();
        let characters: Vec<String> = ["", "a", "b", " "].map(str::to_owned).to_vec();
        let indices =
            BufferView::from_slice(&device.device, &[1, 6], &[1_i32, 1, 0, 1, 2, 2]).unwrap();
        let probabilities =
            BufferView::from_slice(&device.device, &[1, 6], &[0.9_f32, 0.1, 0.5, 0.7, 0.8, 0.2])
                .unwrap();
        let (text, confidence) = decode_ctc(&characters, &[indices, probabilities]).unwrap();
        assert_eq!(text, "aab");
        assert!((confidence - 0.8).abs() < 1e-6);
        let blank = BufferView::from_slice(&device.device, &[1, 2], &[0_i32, 0]).unwrap();
        let low = BufferView::from_slice(&device.device, &[1, 2], &[0.4_f32, 0.6]).unwrap();
        assert_eq!(
            decode_ctc(&characters, &[blank, low]).unwrap(),
            (String::new(), 0.0)
        );
    }
}
