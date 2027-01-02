//! Turn a character box into a square crop and record it.

#[cfg(feature = "native")]
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

#[cfg(feature = "native")]
use anyhow::{Context, Result};
#[cfg(feature = "native")]
use serde_json::Value;

#[cfg(feature = "native")]
use crate::codec::{self, Format};
#[cfg(feature = "native")]
use crate::json;
use crate::num::Histogram;
use crate::raster::{Filter, Rgb};
use crate::schema::Rect;

/// The page's paper colour, as the per-channel median of a small copy.
pub fn paper_colour(image: &Rgb) -> [u8; 3] {
    let small = image.resize(image.width.min(128), image.height.min(128), Filter::Bicubic);
    std::array::from_fn(|channel| {
        Histogram::of(small.data.iter().skip(channel).step_by(3).copied()).median() as u8
    })
}

/// The smallest square about `rect` with `padding` of its side added on each side.
///
/// The square is moved inside the page where it fits, and centred on an edge where it does not.
pub fn square_box(rect: &Rect, width: usize, height: usize, padding: f64) -> Rect {
    let side = rect.w.max(rect.h) * (1.0 + 2.0 * padding);
    let place = |centre: f64, length: f64| {
        if side <= length { (centre - side / 2.0).max(0.0).min(length - side) } else { (length - side) / 2.0 }
    };
    let (x, y) = rect.centre();
    Rect::new(place(x, width as f64), place(y, height as f64), side, side)
}

/// The square actually cut from a page, in page pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Square {
    pub x: i64,
    pub y: i64,
    pub side: usize,
}

/// A square crop about `rect`, filled with paper where the square reaches past the page, and resized
/// to `size` unless that is zero.
pub fn crop_square(image: &Rgb, rect: &Rect, padding: f64, size: usize, paper: [u8; 3]) -> (Rgb, Square) {
    crop_square_with_clip(image, rect, padding, size, paper, None)
}

/// Keep one pixel of fringe within the original detection when the bounds change.
pub fn crop_square_with_clip(
    image: &Rgb,
    rect: &Rect,
    padding: f64,
    size: usize,
    paper: [u8; 3],
    original: Option<Rect>,
) -> (Rgb, Square) {
    crop_square_with_corners(image, rect, padding, size, paper, original, &[])
}

/// Keep the full tips of interlocking strokes on either side of a paper path.
pub fn crop_square_with_corners(
    image: &Rgb,
    rect: &Rect,
    padding: f64,
    size: usize,
    paper: [u8; 3],
    original: Option<Rect>,
    corners: &[Rect],
) -> (Rgb, Square) {
    let square = square_box(rect, image.width, image.height, padding);
    let (x, y) = (square.x.floor() as i64, square.y.floor() as i64);
    let side = (square.w.ceil() as usize).max(1);
    let mut canvas = Rgb::new(side, side, paper);
    if let Some(source) = original.filter(|source| source != rect) {
        let left = x.max(0).max((rect.x - 1.).max(source.x).floor() as i64);
        let top = y.max(0).max((rect.y - 1.).max(source.y).floor() as i64);
        let right =
            (x + side as i64).min(image.width as i64).min((rect.x2() + 1.).min(source.x2()).ceil() as i64);
        let bottom =
            (y + side as i64).min(image.height as i64).min((rect.y2() + 1.).min(source.y2()).ceil() as i64);
        if left < right {
            for row in top..bottom {
                let source = &image.row(row as usize)[left as usize * 3..right as usize * 3];
                let at = (left - x) as usize * 3;
                canvas.row_mut((row - y) as usize)[at..at + source.len()].copy_from_slice(source);
            }
        }
    } else {
        canvas.paste_from(image, x, y);
    }
    for corner in corners {
        let [u, v, w, h] = corner.rounded();
        let col = |at: i64| (at - x).clamp(0, side as i64) as usize;
        let (left, right) = (col(u), col(u + w));
        if left < right {
            for row in (v - y).max(0)..(v + h - y).min(side as i64) {
                canvas.row_mut(row as usize)[left * 3..right * 3].as_chunks_mut::<3>().0.fill(paper);
            }
        }
    }
    if size > 0 && side != size {
        canvas = canvas.resize(size, size, Filter::Lanczos);
    }
    (canvas, Square { x, y, side })
}

/// Writes a crop, creating its directory.
#[cfg(feature = "native")]
pub fn save_crop(image: &Rgb, path: &Path, format: Format, quality: u8) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let bytes = codec::encode(image, format, quality)?;
    std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))
}

/// A JSONL manifest of crops, one row each.
#[cfg(feature = "native")]
pub struct Manifest {
    handle: BufWriter<File>,
}

#[cfg(feature = "native")]
impl Manifest {
    pub fn create(directory: &Path) -> Result<Self> {
        std::fs::create_dir_all(directory).with_context(|| format!("creating {}", directory.display()))?;
        let path = directory.join("manifest.jsonl");
        let handle = File::create(&path).with_context(|| format!("creating {}", path.display()))?;
        Ok(Self { handle: BufWriter::new(handle) })
    }

    pub fn add(&mut self, row: &Value) -> Result<()> {
        writeln!(self.handle, "{}", json::dumps(row)).context("writing manifest.jsonl")
    }

    pub fn close(mut self) -> Result<()> {
        self.handle.flush().context("writing manifest.jsonl")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_box_adds_padding_on_both_axes() {
        let square = square_box(&Rect::new(90.0, 90.0, 20.0, 40.0), 200, 200, 0.1);
        assert_eq!(square, Rect::new(76.0, 86.0, 48.0, 48.0));
    }

    #[test]
    fn square_box_stays_inside_the_page() {
        let square = square_box(&Rect::new(0.0, 0.0, 20.0, 20.0), 100, 100, 0.5);
        assert_eq!((square.x, square.y, square.w), (0.0, 0.0, 40.0));
    }

    #[test]
    fn a_square_larger_than_the_page_is_filled_with_paper() {
        let page = Rgb::new(20, 60, [10, 20, 30]);
        let (cut, square) = crop_square(&page, &Rect::new(0.0, 0.0, 20.0, 60.0), 0.0, 0, [250, 240, 230]);
        assert_eq!(square, Square { x: -20, y: 0, side: 60 });
        assert_eq!(cut.pixel(0, 0), [250, 240, 230]);
        assert_eq!(cut.pixel(30, 30), [10, 20, 30]);
    }

    #[test]
    fn padding_a_clipped_box_keeps_adjacent_ink_out_of_the_square() {
        let paper = [250, 240, 230];
        let page = Rgb::new(40, 40, [0, 0, 0]);
        let rect = Rect::new(10.0, 15.0, 20.0, 10.0);
        let (cut, square) =
            crop_square_with_clip(&page, &rect, 0.1, 0, paper, Some(Rect::new(9., 14., 21., 12.)));
        assert_eq!(square, Square { x: 8, y: 8, side: 24 });
        for row in 0..24 {
            for col in 0..24 {
                let expected =
                    if (1..22).contains(&col) && (6..18).contains(&row) { [0, 0, 0] } else { paper };
                assert_eq!(cut.pixel(col, row), expected);
            }
        }
        let (ordinary, same_square) = crop_square(&page, &rect, 0.1, 0, paper);
        assert_eq!(same_square, square);
        assert_eq!(ordinary.pixel(0, 0), [0, 0, 0]);
    }

    #[test]
    fn paper_is_the_median_colour() {
        let mut page = Rgb::new(100, 100, [230, 220, 200]);
        page.data[..3000].fill(0);
        assert_eq!(paper_colour(&page), [230, 220, 200]);
    }
}
