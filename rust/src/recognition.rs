//! Crop refinement, missing-slot gap recovery, and disagreement masking matching ocr/checks.py.
use crate::det::{quad_bbox, quad_center, Quad};
use crate::imgproc::{copy_make_border_const, median_f32, resize_bicubic_u8, GrayImage, RgbImage};
use crate::reader::{decoded_char_probs, is_icon_shape_alias};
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
    if 5 * (right - left) < 3 * a.w || bottom <= top + 2 {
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
    let nw = ((32.0 * tight.w as f64 / tight.h.max(1) as f64).round_ties_even() as usize).max(16);
    Some(resize_bicubic_u8(&tight, nw, 32))
}

fn cell_ink(rgb: &RgbImage, q: &Quad) -> Option<[usize; 4]> {
    let [l, t, r, b] = quad_bbox(q);
    let (w, h) = (r - l, b - t);
    if w.min(h) < 10.0
        || w.max(h) > 96.0
        || w.max(h) > 3.0 * w.min(h)
        || (q[1][1] - q[0][1]).abs() > 2.0
    {
        return None;
    }
    let [cx, cy] = quad_center(q);
    if cx < 0.0 || cy < 0.0 {
        return None;
    }
    let (x, y) = (cx.round_ties_even() as usize, cy.round_ties_even() as usize);
    let radius = (0.48 * w) as usize;
    if radius == 0 || x < radius || x + radius >= rgb.w || y >= rgb.h {
        return None;
    }
    let pixel = |px: usize, py: usize| -> &[u8] {
        let i = 3 * (py * rgb.w + px);
        &rgb.data[i..i + 3]
    };
    let bg = pixel(x - radius, y);
    let low = *bg.iter().min()?;
    if low < 170 || *bg.iter().max()? - low < 22 {
        return None;
    }
    let edge = |row: &usize| -> bool {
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
    if height < 1.2 * radius as f32 || height > 4.0 * radius as f32 {
        return None;
    }
    let ink = bounds(x - radius..x + radius + 1, top..bottom, |i, j| {
        pixel(i, j).iter().zip(bg).all(|(&a, &b)| a <= b.saturating_sub(38))
    })?;
    let [u, v, iw, ih] = ink.map(|val| val as f32);
    if iw < 0.70 * ih
        || iw > 1.35 * ih
        || ih < 0.28 * height
        || ih > 0.72 * height
        || (u + iw / 2.0 - x as f32).abs() > 0.25 * iw
        || (v + ih / 2.0 - top as f32 - height / 2.0).abs() > 0.25 * ih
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

pub fn ink_gap(text: &str, raw_ids: &[usize], crop: &GrayImage) -> Option<usize> {
    let n_ch = text.chars().count();
    if n_ch < 5
        || raw_ids.is_empty()
        || crop.h != 32
        || text.chars().any(|c| c.is_ascii() || c.is_whitespace() || c == '□')
    {
        return None;
    }
    let starts: Vec<usize> = raw_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v > 0 && (i == 0 || v != raw_ids[i - 1])).then_some(i))
        .collect();
    if starts.len() != n_ch {
        return None;
    }
    let gaps: Vec<f32> = starts.windows(2).map(|a| (a[1] - a[0]) as f32).collect();
    let pitch = median_f32(&gaps);
    let (k, &gap) = gaps.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    if pitch < 5.0
        || gap < 1.65 * pitch
        || gap > 2.4 * pitch
        || gaps.iter().filter(|&&g| (g - pitch).abs() > 0.35 * pitch).count() != 1
    {
        return None;
    }
    let scale = crop.w as f64 / raw_ids.len() as f64;
    let l = (((starts[k] as f64) + 0.40 * (pitch as f64)) * scale)
        .round_ties_even()
        .max(0.0) as usize;
    let r = (((starts[k] as f64) + 1.10 * (pitch as f64)) * scale)
        .round_ties_even()
        .max(0.0) as usize;
    let r = r.min(crop.w);
    if l >= r {
        return None;
    }
    let count: usize = (4..28)
        .map(|y| {
            crop.data[y * crop.w + l..y * crop.w + r]
                .iter()
                .filter(|&&v| v < 160)
                .count()
        })
        .sum();
    (count * 100 >= 8 * 24 * (r - l)).then_some(k + 1)
}

pub fn recover_gap(
    text: &str,
    raw_ids: &[usize],
    crop: &GrayImage,
    other: &str,
    other_ids: &[usize],
    other_probs: &[f32],
) -> Option<String> {
    let n_main = text.chars().count();
    let mut chars: Vec<char> = other.chars().collect();
    if chars.len() != n_main + 1 {
        return None;
    }
    let i = ink_gap(text, raw_ids, crop)?;
    if chars[..i].iter().chain(&chars[i + 1..]).copied().ne(text.chars()) {
        return None;
    }
    let ps = decoded_char_probs(other_ids, other_probs, chars.len())?;
    if ps.iter().enumerate().any(|(j, &p)| j != i && p < 0.90) {
        return None;
    }
    if ps[i] < 0.97 {
        chars[i] = '□';
    }
    Some(chars.into_iter().collect())
}

pub fn mask_disagreement(
    text: &mut String,
    main_ids: &[usize],
    main_probs: &[f32],
    other: &str,
    other_ids: &[usize],
    other_probs: &[f32],
) {
    if text.is_ascii() || text.contains('□') || other.is_empty() || *text == other {
        return;
    }
    let mut chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if n < 3 || n != other.chars().count() {
        return;
    }
    let mut diff = chars
        .iter()
        .zip(other.chars())
        .enumerate()
        .filter(|(_, (&x, y))| x != *y);
    let Some((i, _)) = diff.next() else {
        return;
    };
    if i == 0
        || i + 1 == n
        || diff.next().is_some()
        || chars[i].is_ascii()
        || ('０'..='９').contains(&chars[i])
        || ('①'..='⑨').contains(&chars[i])
    {
        return;
    }
    let threshold = if n < 5 { 0.45 } else { 0.70 };
    for (ids, probs) in [(main_ids, main_probs), (other_ids, other_probs)] {
        let Some(ps) = decoded_char_probs(ids, probs, n) else {
            return;
        };
        if ps[i] >= threshold || ps.iter().enumerate().any(|(k, &p)| k != i && p < 0.90) {
            return;
        }
    }
    chars[i] = '□';
    *text = chars.into_iter().collect();
}

pub fn is_protected_color_cell_text(refined: bool, text: &str, conf: f32) -> bool {
    refined
        && conf >= 0.97
        && text.chars().count() == 1
        && text
            .chars()
            .all(|c| ('一'..='鿿').contains(&c) && !is_icon_shape_alias(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_frame_required_for_unframe() {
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
    fn gap_recovery_and_disagreement_masking() {
        let mut crop = GrayImage::new(144, 32, 255);
        for y in 8..24 {
            crop.data[y * 144 + 50..y * 144 + 60].fill(0);
        }
        let mut m_ids = vec![0usize; 72];
        let _m_pr = vec![0.99f32; 72];
        for (i, &x) in [10usize, 20, 40, 50, 60].iter().enumerate() {
            m_ids[x] = i + 1;
        }
        let mut a_ids = vec![0usize; 72];
        let mut a_pr = vec![0.99f32; 72];
        for (i, &x) in [10usize, 20, 30, 40, 50, 60].iter().enumerate() {
            a_ids[x] = i + 1;
        }
        assert_eq!(
            recover_gap("確認承認済", &m_ids, &crop, "確認印承認済", &a_ids, &a_pr).as_deref(),
            Some("確認印承認済")
        );
        a_pr[30] = 0.55;
        assert_eq!(
            recover_gap("確認承認済", &m_ids, &crop, "確認印承認済", &a_ids, &a_pr).as_deref(),
            Some("確認□承認済")
        );

        let mut d_pr1 = a_pr.clone();
        d_pr1[30] = 0.60;
        let mut d_pr2 = a_pr.clone();
        d_pr2[30] = 0.50;
        let mut t = "確認⑱承認済".to_string();
        mask_disagreement(&mut t, &a_ids, &d_pr1, "確認秘承認済", &a_ids, &d_pr2);
        assert_eq!(t, "確認□承認済");
    }
}
