//! Isolated glyph verification, kept in sync with ocr/glyph_verifier.py.
use crate::det::Quad;
use crate::imgproc::{copy_make_border_const, resize_bilinear_u8, GrayImage, RgbImage};
use crate::ort_api::Session;

/// Use projection only when the entire foreground consists of separate grayscale rows.
pub fn isolated_rows(rgb: &RgbImage) -> Option<Vec<Quad>> {
    if rgb.w.min(rgb.h) < 48 {
        return None;
    }
    let mut bands: Vec<(usize, usize)> = Vec::new();
    for (y, row) in rgb.data.chunks_exact(rgb.w * 3).enumerate() {
        let mut ink = false;
        for pix in row.chunks_exact(3) {
            if pix[0] != pix[1] || pix[1] != pix[2] {
                return None;
            }
            ink |= pix[1] < 180;
        }
        if ink {
            if let Some((_, b)) = bands.last_mut().filter(|(_, b)| y < *b + 4) {
                *b = y + 1
            } else {
                bands.push((y, y + 1))
            }
        }
    }
    let mut boxes = Vec::new();
    let mut last = 0;
    for (t, b) in bands {
        let h = b - t;
        if h < 18 || (last > 0 && t - last < h / 2) {
            return None;
        }
        let mut cols = vec![false; rgb.w];
        let mut darkest = 255;
        for row in rgb.data[t * rgb.w * 3..b * rgb.w * 3].chunks_exact(rgb.w * 3) {
            for (flag, pix) in cols.iter_mut().zip(row.chunks_exact(3)) {
                *flag |= pix[1] < 180;
                darkest = darkest.min(pix[1]);
            }
        }
        let l = cols.iter().position(|&v| v)?;
        let r = cols.iter().rposition(|&v| v)? + 1;
        if r - l < 3 * h
            || r - l > 16 * h
            || t.min(l).min(rgb.h - b).min(rgb.w - r) < 2
            || darkest > 100
        {
            return None;
        }
        let mut prev = l;
        for x in l..r {
            if cols[x] {
                if x - prev > h {
                    return None;
                }
                prev = x;
            }
        }
        boxes.push([
            [l as f32, t as f32],
            [r as f32, t as f32],
            [r as f32, b as f32],
            [l as f32, b as f32],
        ]);
        last = b;
    }
    (!boxes.is_empty()).then_some(boxes)
}

pub fn clean_line(rgb: &RgbImage, q: &Quad) -> Option<GrayImage> {
    let x = q.map(|pt| pt[0].round_ties_even() as i32);
    let y = q.map(|pt| pt[1].round_ties_even() as i32);
    if y[0].abs_diff(y[1]) > 2 || y[2].abs_diff(y[3]) > 2 {
        return None;
    }
    let (l, r, t, b) = (
        *x.iter().min()?,
        *x.iter().max()?,
        *y.iter().min()?,
        *y.iter().max()?,
    );
    let (w, h) = (r - l, b - t);
    if h < 18 || w < 3 * h || w > 16 * h {
        return None;
    }
    let pad = h / 6;
    let (x0, x1, y0, y1) = (
        (l - pad).max(0) as usize,
        ((r + pad).max(0) as usize).min(rgb.w),
        (t - pad).max(0) as usize,
        ((b + pad).max(0) as usize).min(rgb.h),
    );
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let mut a = GrayImage::new(x1 - x0, y1 - y0, 255);
    let (mut l, mut r, mut t, mut b) = (a.w, 0, a.h, 0);
    let mut min = 255;
    for y in 0..a.h {
        for x in 0..a.w {
            let i = 3 * ((y + y0) * rgb.w + x + x0);
            let p = rgb.data[i + 1];
            if p != rgb.data[i] || p != rgb.data[i + 2] || ((y == 0 || y + 1 == a.h) && p < 235) {
                return None;
            }
            a.data[y * a.w + x] = p;
            min = min.min(p);
            if p < 180 {
                l = l.min(x);
                r = r.max(x + 1);
                t = t.min(y);
                b = b.max(y + 1);
            }
        }
    }
    if min > 100
        || l == 0
        || t == 0
        || b >= a.h
        || r >= a.w
        || b < t + 18
        || r < l + 3 * (b - t)
        || r > l + 16 * (b - t)
    {
        return None;
    }
    let line = resize_bilinear_u8(
        &a.crop_rect(l, t, r, b),
        ((r - l) * 24 + (b - t) / 2) / (b - t),
        24,
    );
    Some(copy_make_border_const(&line, 4, 4, 16, 16, 255))
}

fn split(crop: &GrayImage, n: usize) -> Option<Vec<f32>> {
    if crop.h != 32 || crop.w < 76 {
        return None;
    }
    let mut cols = vec![false; crop.w];
    for row in crop.data.chunks_exact(crop.w) {
        for (flag, &p) in cols.iter_mut().zip(row) {
            *flag |= p < 180;
        }
    }
    let start = cols.iter().position(|&p| p)?;
    let width = cols.iter().rposition(|&p| p)? + 1 - start;
    let (_, bounds) = ((n - 1).max(4)..=n + 1)
        .filter_map(|k| {
            if width < 19 * k || width > 32 * k {
                return None;
            }
            let mut bounds = vec![start];
            let mut cost = 0;
            for j in 1..k {
                let x = start + (width * j + k / 2) / k;
                let pos = [x, x - 1, x + 1, x - 2, x + 2, x - 3, x + 3, x - 4, x + 4]
                    .into_iter()
                    .find(|&v| !cols[v])?;
                bounds.push(pos);
                cost += x.abs_diff(pos);
            }
            bounds.push(start + width);
            Some((
                cost * 2 + n.abs_diff(k) * 3 + width.abs_diff(26 * k) / 4,
                bounds,
            ))
        })
        .min()?;
    let mut batch = vec![0.; (bounds.len() - 1) * 576];
    for (pair, tile) in bounds.windows(2).zip(batch.chunks_exact_mut(576)) {
        let (mut l, mut r, mut t, mut b) = (pair[1], pair[0], crop.h, 0);
        for y in 0..crop.h {
            for x in pair[0]..pair[1] {
                if crop.data[y * crop.w + x] < 180 {
                    l = l.min(x);
                    r = r.max(x + 1);
                    t = t.min(y);
                    b = b.max(y + 1);
                }
            }
        }
        if r <= l {
            return None;
        }
        let d = (r - l).max(b - t);
        let w = (((r - l) * 22 + d / 2) / d).max(1);
        let h = (((b - t) * 22 + d / 2) / d).max(1);
        let a = resize_bilinear_u8(&crop.crop_rect(l, t, r, b), w, h);
        for y in 0..h {
            for x in 0..w {
                tile[(y + (24 - h) / 2) * 24 + x + (24 - w) / 2] =
                    (255 - a.data[y * w + x]) as f32 / 255.;
            }
        }
    }
    Some(batch)
}

pub fn verify(
    session: &Session,
    chars: &[char],
    text: &str,
    probs: &[f32],
    crop: &GrayImage,
    fallback: &str,
    rescue_only: bool,
) -> Option<String> {
    let n = probs.len();
    if !(3..=16).contains(&n)
        || text.chars().filter(|c| ('一'..='鿿').contains(c)).count()
            < if rescue_only { 2 } else { 3 }
    {
        return None;
    }
    if rescue_only
        && (n < 5 || text.matches('□').count() != 1 || text.starts_with('□') || text.ends_with('□'))
    {
        return None;
    }
    let batch = split(crop, n)?;
    let m = batch.len() / 576;
    let result = session.run_f32(&batch, &[m as i64, 1, 24, 24]).ok()?;
    let z = &result.first()?.data;
    if z.len() != m * (chars.len() + 1) {
        return None;
    }
    let mut decoded = Vec::new();
    let mut ps = Vec::new();
    let mut gaps = Vec::new();
    for row in z.chunks_exact(chars.len() + 1) {
        let k = (1..row.len()).fold(0, |a, b| if row[b] > row[a] { b } else { a });
        decoded.push(if k == 0 { '□' } else { chars[k - 1] });
        ps.push(1. / row.iter().map(|v| (v - row[k]).exp()).sum::<f32>());
        gaps.push(row[k] - row[0]);
    }
    let original: Vec<_> = text.chars().collect();
    if rescue_only {
        let i = original.iter().position(|&c| c == '□')?;
        if n == m
            && decoded[i] != '□'
            && ps[i] >= 0.75
            && (0..n)
                .filter(|&j| original[j] == decoded[j] && ps[j] > 0.8)
                .count()
                >= 3.max(n.div_ceil(2))
            && crate::glyph_shapes::confirms(decoded[i], &batch[576 * i..576 * (i + 1)], 0.83)
        {
            let mut out = original;
            out[i] = decoded[i];
            return Some(out.into_iter().collect());
        }
        return None;
    }
    if n != m {
        if ps.iter().filter(|&&p| p > 0.90).count() < m - 1 {
            return None;
        }
        for i in 1..m - 1 {
            if original[..i] == decoded[..i] && original[i + 1 + n - m..] == decoded[i + 1..] {
                if ps[i] < 0.85 {
                    decoded[i] = '□'
                }
                return Some(decoded.into_iter().collect());
            }
        }
        return None;
    }
    if (0..n)
        .filter(|&i| original[i] == decoded[i] && ps[i] > 0.8)
        .count()
        < 2.max(n - 2)
    {
        return None;
    }
    let mut out: Vec<_> = fallback.chars().collect();
    for i in 1..n - 1 {
        let (c, p) = (decoded[i], ps[i]);
        if "△▲●○◎◆☆★×→".contains(c)
            && p >= 0.55
            && crate::glyph_shapes::confirms(c, &batch[576 * i..576 * (i + 1)], 0.75)
        {
            out[i] = c;
            continue;
        }
        if c == '□' && p >= 0.95 {
            out[i] = '□'
        } else if c != '□' && (p >= 0.995 || (p >= 0.75 && c == original[i])) {
            out[i] = c
        } else if c != original[i] && c != '□' && p < 0.90 && gaps[i] < 3. && probs[i] < 0.98 {
            out[i] = '□'
        }
    }
    Some(out.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_rows_and_fallback() {
        let mut image = RgbImage {
            w: 160,
            h: 112,
            data: vec![255; 160 * 112 * 3],
        };
        for top in [8, 68] {
            for left in (12..132).step_by(24) {
                for y in top..top + 22 {
                    let start = (y * 160 + left) * 3;
                    image.data[start..start + 54].fill(0);
                }
            }
        }
        let rows = isolated_rows(&image).unwrap();
        assert_eq!(rows.len(), 2);
        let line = clean_line(&image, &rows[0]).unwrap();
        assert_eq!(split(&line, 4).unwrap().len(), 5 * 576);
        image.data[(8 * 160 + 12) * 3] = 200;
        assert!(isolated_rows(&image).is_none());
        image.data[(8 * 160 + 12) * 3] = 0;
        image.data[49 * 160 * 3..51 * 160 * 3].fill(0);
        assert!(isolated_rows(&image).is_none());
    }
}
