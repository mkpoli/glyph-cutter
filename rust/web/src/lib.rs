//! The page cutter for a browser.
//!
//! JavaScript decodes the page and runs the two models; this finds the page's layout, prepares what the
//! models read and decides the boxes, with the code the command line uses.

use glyph_cutter::bounds::snap_crops;
use glyph_cutter::classify::{Classify, normalise, softmax};
use glyph_cutter::crop::{crop_square_with_corners, paper_colour};
use glyph_cutter::cut::Logistic;
use glyph_cutter::detect::{FindBoxes, page_boxes, tile_array, tile_boxes, tiles_of};
use glyph_cutter::ink::crop_ink;
use glyph_cutter::layout::{self, Profile};
use glyph_cutter::raster::Rgb;
use glyph_cutter::schema::{Detection, Rect, Tensor};
use glyph_cutter::segment::{self, Options, Reading};
use glyph_cutter::{ink, zones};
use js_sys::{Array, Float32Array, Function, Promise, Reflect};
use serde_json::json;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

/// The detector's score cutoff and duplicate suppression, as the command line sets them.
const SCORE: f32 = 0.02;
const NMS: f32 = 0.2;
/// Crops the classifier reads at once.
const BATCH: usize = 32;
/// The longest side of a crop.
const LONGEST: usize = 16384;
/// The longest side the classifier takes.
const LONGEST_INPUT: usize = 1024;

fn failure(error: impl std::fmt::Display) -> JsValue {
    js_sys::Error::new(&format!("{error:#}")).into()
}

/// What a JavaScript call threw or rejected with.
fn thrown(error: JsValue) -> glyph_cutter::Error {
    let text = error.dyn_ref::<js_sys::Error>().map(|error| String::from(error.message()));
    glyph_cutter::Error::msg(text.unwrap_or_else(|| format!("{error:?}")))
}

/// Runs a model: `run(input, count)` promises a list of `{ name, dims, data }`.
async fn run(model: &Function, input: &[f32], count: usize) -> glyph_cutter::Result<Vec<Tensor>> {
    let read = async {
        let promise =
            model.call2(&JsValue::NULL, &Float32Array::from(input), &JsValue::from(count as u32))?;
        let outputs = JsFuture::from(promise.dyn_into::<Promise>()?).await?;
        let mut tensors = Vec::new();
        for output in Array::from(&outputs).iter() {
            let get = |key: &str| Reflect::get(&output, &JsValue::from_str(key));
            let dims = Array::from(&get("dims")?);
            tensors.push(Tensor {
                name: get("name")?.as_string().unwrap_or_default().to_lowercase(),
                shape: dims.iter().map(|side| side.as_f64().unwrap_or(0.0) as usize).collect(),
                data: get("data")?.dyn_into::<Float32Array>()?.to_vec(),
            });
        }
        Ok(tensors)
    };
    read.await.map_err(thrown)
}

struct Detector(Function);

impl FindBoxes for Detector {
    async fn boxes(&mut self, page: &Rgb) -> glyph_cutter::Result<Vec<Detection>> {
        let tiles = tiles_of(page);
        let mut found = Vec::with_capacity(tiles.len());
        for &(x, y) in &tiles {
            let outputs = run(&self.0, &tile_array(page, x, y), 1).await?;
            found.push(tile_boxes(&outputs, SCORE)?);
        }
        Ok(page_boxes(page, &tiles, found, NMS))
    }
}

struct Classifier {
    run: Function,
    classes: Vec<String>,
    /// The side of the square the model takes.
    size: usize,
}

impl Classify for Classifier {
    fn classes(&self) -> &[String] {
        &self.classes
    }

    async fn probabilities(&mut self, crops: &[Rgb]) -> glyph_cutter::Result<Vec<Vec<f64>>> {
        let planes = 3 * self.size * self.size;
        let mut rows = Vec::with_capacity(crops.len());
        for chunk in crops.chunks(BATCH) {
            // Every run has the same size, so a GPU prepares itself once. Blank crops fill the last.
            let mut input = vec![0.0; BATCH * planes];
            for (crop, slot) in chunk.iter().zip(input.chunks_exact_mut(planes)) {
                normalise(crop, self.size, slot);
            }
            let outputs = run(&self.run, &input, BATCH).await?;
            let probs = outputs.iter().find(|output| output.name == "probs");
            let logits = outputs.iter().find(|output| output.name.contains("logit"));
            let read =
                probs.or(logits).or(outputs.first()).map(|output| &output.data[..]).unwrap_or_default();
            let width = self.classes.len();
            if Some(read.len()) != width.checked_mul(BATCH) {
                return Err(glyph_cutter::Error::msg(format!(
                    "the classifier gave {} values for {BATCH} crops of {width} classes",
                    read.len()
                )));
            }
            rows.extend(read.chunks_exact(width).take(chunk.len()).map(|row| match probs {
                Some(_) => row.iter().map(|&v| f64::from(v)).collect(),
                None => softmax(row),
            }));
        }
        Ok(rows)
    }
}

/// A page of a book, held for as long as it is cut.
#[wasm_bindgen]
pub struct Page(Rgb);

#[wasm_bindgen]
impl Page {
    /// A page from a canvas's pixels. What is transparent shows white paper.
    #[wasm_bindgen(constructor)]
    pub fn new(width: usize, height: usize, rgba: &[u8]) -> Result<Page, JsValue> {
        let bytes = width.checked_mul(height).and_then(|pixels| pixels.checked_mul(4));
        if bytes != Some(rgba.len()) || rgba.is_empty() {
            return Err(failure("the pixels do not fill the page"));
        }
        let mut data = Vec::with_capacity(width * height * 3);
        for pixel in rgba.as_chunks::<4>().0 {
            let alpha = u32::from(pixel[3]);
            data.extend(
                pixel[..3].iter().map(|&v| ((u32::from(v) * alpha + 255 * (255 - alpha) + 127) / 255) as u8),
            );
        }
        Ok(Page(Rgb::from_vec(width, height, data)))
    }

    /// The boxes of the page in reading order, with its layout, as JSON.
    ///
    /// `detect` and `classify` run the models, `frame` is the text of `frame.json`, `classes` is how many
    /// classes the classifier has and `size` the side of the crops it takes. `rtl` numbers columns from the right.
    #[allow(clippy::too_many_arguments)]
    pub async fn cut(
        &self,
        detect: Function,
        classify: Function,
        frame: String,
        classes: usize,
        size: usize,
        rtl: bool,
    ) -> Result<String, JsValue> {
        if classes == 0 || !(1..=LONGEST_INPUT).contains(&size) {
            return Err(failure("the classifier needs classes and a crop size"));
        }
        let model = serde_json::from_str(&frame).map_err(failure)?;
        let framing = Logistic::parse(&model).map_err(failure)?;
        let found = layout::analyze(&self.0, Profile::Auto);
        let mut classifier = Classifier { run: classify, classes: vec![String::new(); classes], size };
        let reading = if rtl { Reading::Rtl } else { Reading::Ltr };
        let pieces = segment::cut_inner_areas(
            &self.0,
            &mut Detector(detect),
            &mut classifier,
            &framing,
            &found,
            true,
            reading,
            &Options::default(),
        )
        .await
        .map_err(failure)?;
        let rects: Vec<_> = pieces.iter().map(|piece| piece.rect).collect();
        let zones = if rects.is_empty() {
            Vec::new()
        } else {
            zones::label_zones(&ink::ink_map(&self.0), &found, &rects)
        };
        let (rects, corners) =
            if rects.is_empty() { (rects, vec![]) } else { snap_crops(&crop_ink(&self.0), &rects) };
        let boxes: Vec<_> = pieces
            .iter()
            .zip(rects)
            .zip(zones)
            .zip(corners)
            .map(|(((piece, rect), zone), corners)| {
                json!({
                    "box": rect.rounded(),
                    "probability": piece.probability,
                    "kind": piece.kind.name(),
                    "zone": zone,
                    "original": (rect != piece.rect || !corners.is_empty()).then(|| piece.rect.rounded()),
                    "corners": (!corners.is_empty()).then(|| corners.iter().flat_map(Rect::rounded).collect::<Vec<_>>()),
                })
            })
            .collect();
        let areas: Vec<_> = found.inner_areas.iter().map(Rect::rounded).collect();
        Ok(json!({"boxes": boxes, "page_box": found.page_box.rounded(), "inner_areas": areas}).to_string())
    }

    /// The text areas inside the page's frames, right leaf first, as JSON `[x, y, width, height]`. No model is
    /// needed, so a page can be shown at the size of its writing before it is cut.
    pub fn areas(&self) -> String {
        let found = layout::analyze(&self.0, Profile::Auto);
        json!(found.inner_areas.iter().map(Rect::rounded).collect::<Vec<_>>()).to_string()
    }

    /// The paper's colour, as red, green and blue.
    pub fn paper(&self) -> Vec<u8> {
        paper_colour(&self.0).to_vec()
    }

    /// The square crop about a box, as a canvas's pixels, resized to `size` unless that is zero.
    ///
    /// Pass the original detection to preserve faint edges inside it.
    /// Pass the flat corner rectangles to hide neighbouring ink on isolated columns.
    #[allow(clippy::too_many_arguments)]
    pub fn crop(
        &self,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        padding: f64,
        size: usize,
        paper: &[u8],
        original: Option<Vec<i32>>,
        corners: Option<Vec<i32>>,
    ) -> Result<Crop, JsValue> {
        let side = w.max(h) * (1.0 + 2.0 * padding);
        let far = [x, y].iter().any(|at| !at.is_finite() || at.abs() > 1e6);
        let fits = w > 0.0 && h > 0.0 && padding >= 0.0 && side <= LONGEST as f64;
        if far || !fits || size > LONGEST {
            return Err(failure("the box cannot be cut"));
        }
        let paper = paper.try_into().map_err(failure)?;
        let original = match original.as_deref() {
            Some(&[x, y, w, h]) => Some(Rect::new(x as f64, y as f64, w as f64, h as f64)),
            Some(_) => return Err(failure("expected four original bounds")),
            None => None,
        };
        let corners = corners.unwrap_or_default();
        if !corners.len().is_multiple_of(4) || corners.len() > 16 {
            return Err(failure("expected up to four corner rectangles"));
        }
        let masks: Vec<_> = corners
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[x, y, w, h]| Rect::new(x as f64, y as f64, w as f64, h as f64))
            .collect();
        let (image, square) =
            crop_square_with_corners(&self.0, &Rect::new(x, y, w, h), padding, size, paper, original, &masks);
        let rgba = image.data.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [r, g, b, 255]).collect();
        Ok(Crop { rgba, width: image.width, x: square.x as f64, y: square.y as f64, side: square.side })
    }
}

/// A square cut from a page: its pixels, `width` a side, and its place on the page.
#[wasm_bindgen]
pub struct Crop {
    rgba: Vec<u8>,
    pub width: usize,
    pub x: f64,
    pub y: f64,
    pub side: usize,
}

#[wasm_bindgen]
impl Crop {
    #[wasm_bindgen(getter)]
    pub fn rgba(&self) -> Vec<u8> {
        self.rgba.clone()
    }
}
