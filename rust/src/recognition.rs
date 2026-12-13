//! Crop corrections matching checks.py and ocr_pipe.py.
use crate::det::{quad_bbox, quad_center, Quad};
use crate::imgproc::{
    copy_make_border_const, cubic_weights, median_f32, quantile_f32, resize_bicubic_u8, GrayImage,
    RgbImage,
};
use std::collections::HashSet;

fn bounds(
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    ink: impl Fn(usize, usize) -> bool,
) -> Option<[usize; 4]> {
    let (mut l, mut t, mut r, mut b) = (xs.end, ys.end, 0, 0);
    for y in ys {
        for x in xs.clone() {
            if ink(x, y) {
                l = l.min(x);
                t = t.min(y);
                r = r.max(x + 1);
                b = b.max(y + 1);
            }
        }
    }
    if r <= l || b <= t {
        return None;
    }
    Some([l, t, r - l, b - t])
}

fn largest_gap(lines: impl Iterator<Item = usize>) -> Option<(usize, usize)> {
    let mut prev = None;
    let mut best = None;
    let mut width = 0;
    for x in lines {
        if let Some(p) = prev {
            if x - p > width {
                width = x - p;
                best = Some((p + 1, x));
            }
        }
        prev = Some(x);
    }
    best
}

pub fn unframe_cell(a: &GrayImage) -> Option<GrayImage> {
    if !(40..=160).contains(&a.w) {
        return None;
    }
    let (top, bottom) = largest_gap((0..a.h).filter(|&y| {
        100 * a.data[y * a.w..(y + 1) * a.w]
            .iter()
            .filter(|&&v| v < 200)
            .count()
            >= 72 * a.w
    }))?;
    if !(10..=22).contains(&(bottom - top)) {
        return None;
    }
    let (left, right) = largest_gap((0..a.w).filter(|&x| {
        100 * (top..bottom).filter(|&y| a.data[y * a.w + x] < 200).count() >= 85 * (bottom - top)
    }))?;
    if 5 * (right - left) < 3 * a.w {
        return None;
    }
    let [x, y, w, h] = bounds(left..right, top + 1..bottom - 1, |x, y| {
        a.data[y * a.w + x] < 180
    })?;
    if !(4..=10).contains(&h) || w < 2 * h {
        return None;
    }
    let pad = ((h as f32 * 0.25).round_ties_even() as usize).max(2);
    let tight = copy_make_border_const(&a.crop_rect(x, y, x + w, y + h), pad, pad, pad, pad, 255);
    Some(resize_bicubic_u8(
        &tight,
        (32. * tight.w as f64 / tight.h as f64).round_ties_even() as usize,
        32,
    ))
}

fn cell_ink(rgb: &RgbImage, q: &Quad) -> Option<[usize; 4]> {
    let [l, t, r, b] = quad_bbox(q);
    let (w, h) = (r - l, b - t);
    if w.min(h) < 10.
        || w.max(h) > 96.
        || w.max(h) > 3. * w.min(h)
        || (q[1][1] - q[0][1]).abs() > 2.
    {
        return None;
    }
    let [cx, cy] = quad_center(q);
    let (x, y) = (cx.round_ties_even() as usize, cy.round_ties_even() as usize);
    let radius = (0.48 * w) as usize;
    if x < radius || x + radius >= rgb.w || cy < 0. || y >= rgb.h {
        return None;
    }
    let pixel = |x: usize, y: usize| {
        let i = 3 * (y * rgb.w + x);
        &rgb.data[i..i + 3]
    };
    let bg = pixel(x - radius, y);
    let low = *bg.iter().min()?;
    if low < 170 || *bg.iter().max()? - low < 22 {
        return None;
    }
    let edge = |row: &usize| {
        [x - radius, x + radius].iter().any(|&col| {
            pixel(col, *row)
                .iter()
                .zip(bg)
                .any(|(&a, &b)| a.abs_diff(b) > 8)
        })
    };
    if edge(&y) {
        return None;
    }
    let top = (y.saturating_sub(3 * radius)..y).rev().find(edge)? + 1;
    let bottom = (y + 1..rgb.h.min(y + 3 * radius + 1)).find(edge)?;
    let height = (bottom - top) as f32;
    if height < 1.2 * radius as f32 || height > 4. * radius as f32 {
        return None;
    }
    let ink = bounds(x - radius..x + radius + 1, top..bottom, |i, j| {
        pixel(i, j).iter().zip(bg).all(|(&a, &b)| a <= b - 38)
    })?;
    let [u, v, w, h] = ink.map(|v| v as f32);
    if w < 0.70 * h
        || w > 1.35 * h
        || h < 0.28 * height
        || h > 0.72 * height
        || (u + w / 2. - x as f32).abs() > 0.25 * w
        || (v + h / 2. - top as f32 - height / 2.).abs() > 0.25 * h
    {
        return None;
    }
    Some(ink)
}

pub fn refine_color_cells(rgb: &RgbImage, quads: &mut Vec<Quad>) -> Vec<bool> {
    let mut seen = HashSet::new();
    let mut cells = Vec::with_capacity(quads.len());
    quads.retain_mut(|q| {
        let ink = cell_ink(rgb, q);
        if let Some(key) = ink {
            if !seen.insert(key) {
                return false;
            }
            let [x, y, w, h] = key.map(|v| v as f32);
            let (l, t, r, b) = (x - 0.45 * h, y - 0.18 * h, x + w + 0.45 * h, y + 1.18 * h);
            *q = [[l, t], [r, t], [r, b], [l, b]];
        }
        cells.push(ink.is_some());
        true
    });
    cells
}

// Match warpAffine's 1/32-pixel cubic grid, with constant white outside.
fn cubic_sample(src: &GrayImage, x: f32, y: f32) -> u8 {
    let x = (x * 32.).round_ties_even() / 32.;
    let y = (y * 32.).round_ties_even() / 32.;
    let mut value = 0.;
    for (j, wy) in cubic_weights(y - y.floor()).into_iter().enumerate() {
        let row = y.floor() as isize + j as isize - 1;
        for (i, wx) in cubic_weights(x - x.floor()).into_iter().enumerate() {
            let col = x.floor() as isize + i as isize - 1;
            let v = if (row as usize) < src.h && (col as usize) < src.w {
                src.data[row as usize * src.w + col as usize]
            } else {
                255
            };
            value += wx * wy * v as f32;
        }
    }
    value.round().clamp(0., 255.) as u8
}

pub fn straighten_line(a: &GrayImage) -> Option<GrayImage> {
    if a.h != 32 || a.w < 192 {
        return None;
    }
    let step = a.w / 8;
    let mut centers = [0f32; 8];
    for (i, center) in centers.iter_mut().enumerate() {
        let (mut count, mut sum) = (0, 0);
        for (y, row) in a.data.chunks_exact(a.w).enumerate() {
            let n = row[i * step..(i + 1) * step]
                .iter()
                .filter(|&&v| v < 140)
                .count();
            count += n;
            sum += y * n;
        }
        if count < 16 {
            return None;
        }
        *center = sum as f32 / count as f32;
    }
    let max = centers.into_iter().fold(f32::MIN, f32::max);
    let min = centers.into_iter().fold(f32::MAX, f32::min);
    if max - min < 5. {
        return None;
    }
    let mut slopes = [0.; 21];
    let mut n = 0;
    for i in 0..8 {
        for j in i + 2..8 {
            slopes[n] = (centers[j] - centers[i]) / (j - i) as f32;
            n += 1;
        }
    }
    let drift = 8. * median_f32(&slopes);
    if !(6.0..=24f32.min(0.07 * a.w as f32)).contains(&drift.abs()) {
        return None;
    }
    let slope = drift / (8 * step) as f32;
    let offsets: [f32; 8] = std::array::from_fn(|i| centers[i] - drift * (i as f32 + 0.5) / 8.);
    let intercept = median_f32(&offsets);
    if offsets
        .iter()
        .filter(|&&v| (v - intercept).abs() < 2.)
        .count()
        < 6
    {
        return None;
    }
    let mut ink = Vec::new();
    let (mut top, mut bottom) = (a.h, 0);
    for (y, row) in a.data.chunks_exact(a.w).enumerate() {
        for (x, &v) in row.iter().enumerate() {
            if v < 140 {
                ink.push(y as f32 - slope * x as f32);
                top = top.min(y);
                bottom = bottom.max(y);
            }
        }
    }
    let (lo, hi) = (quantile_f32(&ink, 0.02), quantile_f32(&ink, 0.98));
    let height = hi - lo + 1.;
    if !(7.0..=21.0).contains(&height) || height > 0.82 * (bottom - top + 1) as f32 {
        return None;
    }
    let scale = 2.5f32.min(23. / height).min(4800. / a.w as f32);
    let mut dst = GrayImage::new((a.w as f32 * scale).round_ties_even() as usize, 32, 255);
    for (y, row) in dst.data.chunks_exact_mut(dst.w).enumerate() {
        for (x, v) in row.iter_mut().enumerate() {
            let sx = x as f32 / scale;
            *v = cubic_sample(
                a,
                sx,
                (y as f32 - 15.5) / scale + (lo + hi) / 2. + slope * sx,
            );
        }
    }
    Some(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_colored_ink_is_kept_once() {
        let mut rgb = RgbImage {
            w: 100,
            h: 70,
            data: vec![255; 100 * 70 * 3],
        };
        for y in 12..56 {
            for x in 10..90 {
                let start = 3 * (100 * y + x);
                let color = if (24..44).contains(&y) && (40..60).contains(&x) {
                    [100, 80, 40]
                } else {
                    [250, 230, 190]
                };
                rgb.data[start..start + 3].copy_from_slice(&color);
            }
        }
        let mut boxes: Vec<Quad> = [16., 32.]
            .into_iter()
            .map(|y| [[30., y], [70., y], [70., y + 16.], [30., y + 16.]])
            .collect();
        assert_eq!(refine_color_cells(&rgb, &mut boxes), vec![true]);
        assert_eq!(quad_center(&boxes[0]), [50., 34.]);
    }

    #[test]
    fn complete_frame_required() {
        let mut a = GrayImage::new(62, 32, 255);
        for y in [4, 22] {
            a.data[y * 62..(y + 1) * 62].fill(0);
        }
        for y in 10..16 {
            for x in (12..45).step_by(2) {
                a.data[y * 62 + x] = 0;
            }
        }
        assert!(unframe_cell(&a).is_none());
        for y in 4..23 {
            for x in [5, 55] {
                a.data[y * 62 + x] = 0;
            }
        }
        assert!(unframe_cell(&a).unwrap().w > 62);
    }

    #[test]
    fn consistent_tilt_only() {
        for tilt in [false, true] {
            let mut a = GrayImage::new(320, 32, 255);
            for x in (4..315).step_by(10) {
                let y0 = if tilt { 4 + x * 35 / 1000 } else { 9 };
                for y in y0..y0 + 13 {
                    a.data[y * 320 + x..y * 320 + x + 5].fill(0);
                }
            }
            assert_eq!(straighten_line(&a).is_some_and(|b| b.w > 320), tilt);
        }
    }
}
