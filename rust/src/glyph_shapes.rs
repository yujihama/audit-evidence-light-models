//! Compact 8x8 ink-density glyph shape references matching ocr/glyph_shapes.py.
use crate::imgproc::GrayImage;

const SIZE: usize = 38;
const DATA: &[u8] = include_bytes!("../../ocr/models/glyph_shapes.bin");

pub struct Signature {
    pub w: usize,
    pub h: usize,
    pub v: [f64; 64],
}

#[inline]
fn record_key(r: &[u8]) -> u32 {
    u32::from_le_bytes([r[0], r[1], r[2], r[3]])
}

pub fn has_reference(ch: char) -> bool {
    let n = DATA.len() / SIZE;
    let target = ch as u32;
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let k = record_key(&DATA[mid * SIZE..(mid + 1) * SIZE]);
        if k < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo < n && record_key(&DATA[lo * SIZE..(lo + 1) * SIZE]) == target
}

pub fn similarity(ch: char, sig: &Signature) -> Option<f64> {
    let n = DATA.len() / SIZE;
    let target = ch as u32;
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let k = record_key(&DATA[mid * SIZE..(mid + 1) * SIZE]);
        if k < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo >= n || record_key(&DATA[lo * SIZE..(lo + 1) * SIZE]) != target {
        return None;
    }
    let norm: f64 = sig.v.iter().map(|x| x * x).sum();
    let mut best = 0.0f64;
    for idx in lo..n {
        let r = &DATA[idx * SIZE..(idx + 1) * SIZE];
        if record_key(r) != target {
            break;
        }
        let u = sig.w * (r[5] as usize);
        let t = sig.h * (r[4] as usize);
        let aspect = (u.min(t) as f64) / (u.max(t).max(1) as f64);
        let mut dot = 0.0f64;
        let mut sq = 0.0f64;
        for (i, &x) in sig.v.iter().enumerate() {
            let q = r[6 + i / 2];
            let y = if i % 2 == 0 { q >> 4 } else { q & 15 } as f64;
            dot += x * y;
            sq += y * y;
        }
        let denom = (norm * sq).sqrt().max(1.0);
        best = best.max((dot / denom) * (0.6 + 0.4 * aspect));
    }
    Some(best)
}

pub fn signature_slice(crop: &GrayImage, a: usize, b: usize) -> Option<Signature> {
    if a >= b || b > crop.w || crop.h == 0 {
        return None;
    }
    let (mut left, mut right, mut top, mut bottom) = (b, a, crop.h, 0usize);
    for (y, row) in crop.data.chunks_exact(crop.w).enumerate() {
        for (x, &px) in row[a..b].iter().enumerate() {
            if px < 180 {
                let gx = a + x;
                left = left.min(gx);
                right = right.max(gx + 1);
                top = top.min(y);
                bottom = bottom.max(y + 1);
            }
        }
    }
    if right < left + 3 || bottom < top + 3 {
        return None;
    }
    let (w, h) = (right - left, bottom - top);
    let mut v = [0.0f64; 64];
    for (i, cell) in v.iter_mut().enumerate() {
        let (gx, gy) = (i % 8, i / 8);
        let x0 = left + gx * w / 8;
        let x1 = left + ((gx + 1) * w + 7) / 8;
        let y0 = top + gy * h / 8;
        let y1 = top + ((gy + 1) * h + 7) / 8;
        let mut sum = 0u32;
        for yy in y0..y1 {
            for &px in &crop.data[yy * crop.w + x0..yy * crop.w + x1] {
                sum += (255 - px) as u32;
            }
        }
        *cell = (sum as f64) / (((x1 - x0) * (y1 - y0)).max(1) as f64);
    }
    Some(Signature { w, h, v })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_reference_table_is_sorted_and_queryable() {
        assert_eq!(DATA.len() % SIZE, 0);
        assert!(has_reference('恒'));
        assert!(has_reference('÷'));
        assert!(!has_reference('薔'));
        assert!(!has_reference('A'));
    }
}
