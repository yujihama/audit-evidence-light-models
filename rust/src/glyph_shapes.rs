//! Conservative printed-glyph verification. See ocr/glyph_shapes.py for the generator.
use crate::imgproc::GrayImage;

// Sorted records: Unicode scalar (little endian), width, height, 64 four-bit densities.
const SIZE: usize = 38;
const DATA: &[u8] = include_bytes!("../../ocr/models/glyph_shapes.bin");

struct Signature {
    w: usize,
    h: usize,
    v: [f64; 64],
}

fn similarity(ch: char, sig: &Signature) -> Option<f64> {
    let key = |r: &[u8]| u32::from_le_bytes(r[..4].try_into().unwrap());
    let refs = DATA.as_chunks::<SIZE>().0;
    let first = refs.partition_point(|r| key(r) < ch as u32);
    if first == refs.len() || key(&refs[first]) != ch as u32 {
        return None;
    }
    let Signature { w, h, v } = sig;
    let norm = v.iter().map(|x| x * x).sum::<f64>();
    let mut best = 0f64;
    for r in &refs[first..] {
        if key(r) != ch as u32 {
            break;
        }
        let (u, t) = (w * r[5] as usize, h * r[4] as usize);
        let aspect = u.min(t) as f64 / u.max(t) as f64;
        let (mut dot, mut sq) = (0., 0.);
        for (i, x) in v.iter().enumerate() {
            let q = r[6 + i / 2];
            let y = if i % 2 == 0 { q >> 4 } else { q & 15 } as f64;
            dot += x * y;
            sq += y * y;
        }
        best = best.max(dot / (norm * sq).sqrt().max(1.) * (0.6 + 0.4 * aspect));
    }
    Some(best)
}

fn signature(crop: &GrayImage, a: usize, b: usize) -> Option<Signature> {
    let (mut left, mut right, mut top, mut bottom) = (b, a, crop.h, 0);
    for (y, row) in crop.data.chunks_exact(crop.w).enumerate() {
        for x in a..b {
            if row[x] < 180 {
                left = left.min(x);
                right = right.max(x + 1);
                top = top.min(y);
                bottom = bottom.max(y + 1);
            }
        }
    }
    if right < left + 3 || bottom < top + 3 {
        return None;
    }
    let (w, h) = (right - left, bottom - top);
    let mut v = [0.; 64];
    for (i, cell) in v.iter_mut().enumerate() {
        let (x, y) = (i % 8, i / 8);
        let x0 = left + x * w / 8;
        let x1 = left + ((x + 1) * w).div_ceil(8);
        let y0 = top + y * h / 8;
        let y1 = top + ((y + 1) * h).div_ceil(8);
        let mut sum = 0u32;
        for yy in y0..y1 {
            for &px in &crop.data[yy * crop.w + x0..yy * crop.w + x1] {
                sum += (255 - px) as u32;
            }
        }
        *cell = sum as f64 / ((x1 - x0) * (y1 - y0)) as f64;
    }
    Some(Signature { w, h, v })
}

pub fn confirms(c: char, tile: &[f32], threshold: f64) -> bool {
    let image = GrayImage {
        w: 24,
        h: 24,
        data: tile
            .iter()
            .map(|v| 255 - (v * 255.).round() as u8)
            .collect(),
    };
    signature(&image, 0, 24)
        .and_then(|sig| similarity(c, &sig))
        .is_some_and(|v| v >= threshold)
}

fn graphic(sig: &Signature) -> char {
    let (mut best, mut second, mut label) = (0., 0f64, '□');
    for c in "△▲●○◎◆☆★×→".chars() {
        let score = similarity(c, sig).unwrap_or_default();
        if score > best {
            second = best;
            best = score;
            label = c;
        } else {
            second = second.max(score);
        }
    }
    if best >= 0.92 && best - second >= 0.06 {
        label
    } else {
        '□'
    }
}

pub fn verify(text: &str, probs: &[f32], crop: &GrayImage) -> Option<String> {
    let n = probs.len();
    if n < 4
        || crop.h != 32
        || crop.w < 16 * n
        || text.chars().any(|c| c.is_ascii() || c.is_whitespace())
        || probs[1..n - 1].iter().all(|&p| p >= 0.9995)
    {
        return None;
    }
    let mut ink = vec![false; crop.w];
    for row in crop.data.chunks_exact(crop.w) {
        for (flag, &p) in ink.iter_mut().zip(row) {
            *flag |= p < 180;
        }
    }
    let start = ink.iter().position(|&v| v)?;
    let width = ink.iter().rposition(|&v| v)? + 1 - start;
    if !(16 * n..=34 * n).contains(&width) {
        return None;
    }
    let boundary = |k: usize| {
        let x = start + (width * k + n / 2) / n;
        [x, x - 1, x + 1, x - 2, x + 2, x - 3, x + 3]
            .into_iter()
            .find(|&j| !ink[j])
    };
    let mut chars: Vec<_> = text.chars().collect();
    let mut changed = false;
    for i in 1..n - 1 {
        let p = probs[i];
        if p >= 0.9995 || probs[i - 1].min(probs[i + 1]) < 0.45 {
            continue;
        }
        if let (Some(a), Some(b)) = (boundary(i), boundary(i + 1)) {
            let limit = if p >= 0.98 {
                0.70
            } else if p >= 0.50 {
                0.80
            } else {
                0.87
            };
            let Some(sig) = signature(crop, a, b) else {
                continue;
            };
            if similarity(chars[i], &sig).is_some_and(|score| score < limit) {
                chars[i] = graphic(&sig);
                changed = true;
            }
        }
    }
    changed.then(|| chars.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_reject_separated_printed_glyphs() {
        assert_eq!(DATA.len() % SIZE, 0);
        let mut image = GrayImage::new(96, 32, 255);
        for y in 5..27 {
            for (a, b) in [(2, 22), (33, 38), (50, 70), (74, 94)] {
                image.data[y * 96 + a..y * 96 + b].fill(0);
            }
        }
        let ps = [1., 0.90, 1., 1.];
        assert_eq!(verify("管理台帳", &ps, &image).as_deref(), Some("管□台帳"));
        for text in ["管理A帳", "管１台帳", "管□台帳"] {
            assert_eq!(verify(text, &ps, &image), None);
        }
        image.data[15 * 96..16 * 96].fill(0);
        assert_eq!(verify("管理台帳", &ps, &image), None);
    }
}
