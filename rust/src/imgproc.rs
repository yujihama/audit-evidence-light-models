use std::cmp::{max, min};

#[derive(Clone)]
pub struct GrayImage {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

#[derive(Clone)]
pub struct RgbImage {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>, // RGB interleaved
}

impl GrayImage {
    pub fn new(w: usize, h: usize, val: u8) -> Self {
        Self {
            w,
            h,
            data: vec![val; w * h],
        }
    }

    pub fn crop_rect(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        let x1 = x1.min(self.w);
        let y1 = y1.min(self.h);
        let x0 = x0.min(x1);
        let y0 = y0.min(y1);
        let cw = x1 - x0;
        let ch = y1 - y0;
        let mut out = vec![0u8; cw * ch];
        for r in 0..ch {
            let src = (y0 + r) * self.w + x0;
            out[r * cw..(r + 1) * cw].copy_from_slice(&self.data[src..src + cw]);
        }
        Self { w: cw, h: ch, data: out }
    }
}

impl RgbImage {
    pub fn crop_rect(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        let x1 = x1.min(self.w);
        let y1 = y1.min(self.h);
        let x0 = x0.min(x1);
        let y0 = y0.min(y1);
        let cw = x1 - x0;
        let ch = y1 - y0;
        let mut out = vec![0u8; cw * ch * 3];
        for r in 0..ch {
            let src = ((y0 + r) * self.w + x0) * 3;
            let dst = r * cw * 3;
            out[dst..dst + cw * 3].copy_from_slice(&self.data[src..src + cw * 3]);
        }
        Self { w: cw, h: ch, data: out }
    }

    pub fn to_gray(&self) -> GrayImage {
        let n = self.w * self.h;
        let mut out = Vec::with_capacity(n);
        for px in self.data.chunks_exact(3) {
            let y = (4899u32 * px[0] as u32 + 9617u32 * px[1] as u32 + 1868u32 * px[2] as u32 + 8192) >> 14;
            out.push(y.min(255) as u8);
        }
        GrayImage {
            w: self.w,
            h: self.h,
            data: out,
        }
    }
}

#[inline]
fn clamp_i(v: i32, lo: i32, hi: i32) -> usize {
    v.max(lo).min(hi) as usize
}

/// Exact separable OpenCV-matching INTER_AREA downsampling (and bilinear upsampling fallback).
pub fn resize_area_u8(src: &GrayImage, dst_w: usize, dst_h: usize) -> GrayImage {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    if src.w == dst_w && src.h == dst_h {
        return src.clone();
    }
    if dst_w > src.w || dst_h > src.h {
        return resize_bilinear_u8(src, dst_w, dst_h);
    }
    let sx = src.w as f64 / dst_w as f64;
    let sy = src.h as f64 / dst_h as f64;

    let mut x_spans: Vec<(usize, usize, f32, f32)> = Vec::with_capacity(dst_w);
    let inv_sx = (1.0 / sx) as f32;
    for dx in 0..dst_w {
        let fx0 = dx as f64 * sx;
        let fx1 = (dx + 1) as f64 * sx;
        let ix0 = (fx0.floor() as usize).min(src.w - 1);
        let ix1_raw = fx1.ceil() as usize;
        let ix1 = ix1_raw.clamp(ix0 + 1, src.w);
        let w_left = (ix0 as f64 + 1.0 - fx0).min(fx1 - fx0) as f32;
        let w_right = (fx1 - (ix1 as f64 - 1.0)).max(0.0).min(1.0) as f32;
        x_spans.push((ix0, ix1, w_left, w_right));
    }

    let mut cached_y: Option<usize> = None;
    let mut cached_row = vec![0.0f32; dst_w];
    let mut cur_row = vec![0.0f32; dst_w];
    let mut acc = vec![0.0f32; dst_w];
    let fill_row = |r: usize, dst: &mut [f32]| {
        let srow = &src.data[r * src.w..(r + 1) * src.w];
        for (dx, &(ix0, ix1, wl, wr)) in x_spans.iter().enumerate() {
            if ix1 == ix0 + 1 {
                dst[dx] = srow[ix0] as f32;
            } else {
                let mut a = srow[ix0] as f32 * wl;
                for x in (ix0 + 1)..(ix1 - 1) {
                    a += srow[x] as f32;
                }
                a += srow[ix1 - 1] as f32 * wr;
                dst[dx] = a * inv_sx;
            }
        }
    };

    let inv_sy = (1.0 / sy) as f32;
    let mut out = vec![0u8; dst_w * dst_h];
    for dy in 0..dst_h {
        let fy0 = dy as f64 * sy;
        let fy1 = (dy + 1) as f64 * sy;
        let iy0 = (fy0.floor() as usize).min(src.h - 1);
        let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, src.h);
        let orow = &mut out[dy * dst_w..(dy + 1) * dst_w];
        if iy1 == iy0 + 1 {
            if cached_y != Some(iy0) {
                fill_row(iy0, &mut cached_row);
                cached_y = Some(iy0);
            }
            for dx in 0..dst_w {
                orow[dx] = cached_row[dx].round().clamp(0.0, 255.0) as u8;
            }
        } else {
            let hl = (iy0 as f64 + 1.0 - fy0).min(fy1 - fy0) as f32;
            let hr = (fy1 - (iy1 as f64 - 1.0)).max(0.0).min(1.0) as f32;
            if cached_y == Some(iy0) {
                for dx in 0..dst_w {
                    acc[dx] = cached_row[dx] * hl;
                }
            } else {
                fill_row(iy0, &mut cur_row);
                for dx in 0..dst_w {
                    acc[dx] = cur_row[dx] * hl;
                }
            }
            for y in (iy0 + 1)..(iy1 - 1) {
                fill_row(y, &mut cur_row);
                for dx in 0..dst_w {
                    acc[dx] += cur_row[dx];
                }
            }
            fill_row(iy1 - 1, &mut cached_row);
            cached_y = Some(iy1 - 1);
            for dx in 0..dst_w {
                orow[dx] = ((acc[dx] + cached_row[dx] * hr) * inv_sy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    GrayImage {
        w: dst_w,
        h: dst_h,
        data: out,
    }
}

pub fn resize_area_rgb(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    if src.w == dst_w && src.h == dst_h {
        return src.clone();
    }
    if dst_w > src.w || dst_h > src.h {
        return resize_bilinear_rgb(src, dst_w, dst_h);
    }
    let sx = src.w as f64 / dst_w as f64;
    let sy = src.h as f64 / dst_h as f64;
    let inv_area = (1.0 / (sx * sy)) as f32;

    let mut x_spans = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let fx0 = dx as f64 * sx;
        let fx1 = (dx + 1) as f64 * sx;
        let ix0 = (fx0.floor() as usize).min(src.w - 1);
        let ix1 = (fx1.ceil() as usize).clamp(ix0 + 1, src.w);
        let wl = (ix0 as f64 + 1.0 - fx0).min(fx1 - fx0) as f32;
        let wr = (fx1 - (ix1 as f64 - 1.0)).max(0.0).min(1.0) as f32;
        x_spans.push((ix0, ix1, wl, wr));
    }
    let sx_f = sx as f32;
    let mut cached_y: Option<usize> = None;
    let mut cached_row = vec![0.0f32; dst_w * 3];
    let mut cur_row = vec![0.0f32; dst_w * 3];
    let mut acc = vec![0.0f32; dst_w * 3];
    let fill_row = |r: usize, dst: &mut [f32]| {
        let srow = &src.data[r * src.w * 3..(r + 1) * src.w * 3];
        for (dx, &(ix0, ix1, wl, wr)) in x_spans.iter().enumerate() {
            if ix1 == ix0 + 1 {
                let b = ix0 * 3;
                dst[dx * 3] = srow[b] as f32 * sx_f;
                dst[dx * 3 + 1] = srow[b + 1] as f32 * sx_f;
                dst[dx * 3 + 2] = srow[b + 2] as f32 * sx_f;
            } else {
                let mut a0 = srow[ix0 * 3] as f32 * wl;
                let mut a1 = srow[ix0 * 3 + 1] as f32 * wl;
                let mut a2 = srow[ix0 * 3 + 2] as f32 * wl;
                for x in (ix0 + 1)..(ix1 - 1) {
                    let b = x * 3;
                    a0 += srow[b] as f32;
                    a1 += srow[b + 1] as f32;
                    a2 += srow[b + 2] as f32;
                }
                let bl = (ix1 - 1) * 3;
                dst[dx * 3] = a0 + srow[bl] as f32 * wr;
                dst[dx * 3 + 1] = a1 + srow[bl + 1] as f32 * wr;
                dst[dx * 3 + 2] = a2 + srow[bl + 2] as f32 * wr;
            }
        }
    };
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let k_inv_sx = (1.0 / sx) as f32;
    for dy in 0..dst_h {
        let fy0 = dy as f64 * sy;
        let fy1 = (dy + 1) as f64 * sy;
        let iy0 = (fy0.floor() as usize).min(src.h - 1);
        let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, src.h);
        let orow = &mut out[dy * dst_w * 3..(dy + 1) * dst_w * 3];
        if iy1 == iy0 + 1 {
            if cached_y != Some(iy0) {
                fill_row(iy0, &mut cached_row);
                cached_y = Some(iy0);
            }
            for i in 0..dst_w * 3 {
                orow[i] = (cached_row[i] * k_inv_sx).round().clamp(0.0, 255.0) as u8;
            }
        } else {
            let hl = (iy0 as f64 + 1.0 - fy0).min(fy1 - fy0) as f32;
            let hr = (fy1 - (iy1 as f64 - 1.0)).max(0.0).min(1.0) as f32;
            if cached_y == Some(iy0) {
                for i in 0..dst_w * 3 {
                    acc[i] = cached_row[i] * hl;
                }
            } else {
                fill_row(iy0, &mut cur_row);
                for i in 0..dst_w * 3 {
                    acc[i] = cur_row[i] * hl;
                }
            }
            for y in (iy0 + 1)..(iy1 - 1) {
                fill_row(y, &mut cur_row);
                for i in 0..dst_w * 3 {
                    acc[i] += cur_row[i];
                }
            }
            fill_row(iy1 - 1, &mut cached_row);
            cached_y = Some(iy1 - 1);
            for i in 0..dst_w * 3 {
                orow[i] = ((acc[i] + cached_row[i] * hr) * inv_area).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage {
        w: dst_w,
        h: dst_h,
        data: out,
    }
}

pub fn resize_bilinear_u8(src: &GrayImage, dst_w: usize, dst_h: usize) -> GrayImage {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    let sx = src.w as f64 / dst_w as f64;
    let sy = src.h as f64 / dst_h as f64;
    let mut xs = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let fx = (dx as f64 + 0.5) * sx - 0.5;
        let x0 = fx.floor() as i32;
        let wx = (fx - x0 as f64) as f32;
        xs.push((
            clamp_i(x0, 0, src.w as i32 - 1),
            clamp_i(x0 + 1, 0, src.w as i32 - 1),
            1.0 - wx,
            wx,
        ));
    }
    let mut out = vec![0u8; dst_w * dst_h];
    for dy in 0..dst_h {
        let fy = (dy as f64 + 0.5) * sy - 0.5;
        let y0 = fy.floor() as i32;
        let wy = (fy - y0 as f64) as f32;
        let iy0 = clamp_i(y0, 0, src.h as i32 - 1);
        let iy1 = clamp_i(y0 + 1, 0, src.h as i32 - 1);
        let r0 = &src.data[iy0 * src.w..(iy0 + 1) * src.w];
        let r1 = &src.data[iy1 * src.w..(iy1 + 1) * src.w];
        let orow = &mut out[dy * dst_w..(dy + 1) * dst_w];
        for (dx, &(ix0, ix1, w0, w1)) in xs.iter().enumerate() {
            let v0 = r0[ix0] as f32 * w0 + r0[ix1] as f32 * w1;
            let v1 = r1[ix0] as f32 * w0 + r1[ix1] as f32 * w1;
            orow[dx] = (v0 * (1.0 - wy) + v1 * wy).round().clamp(0.0, 255.0) as u8;
        }
    }
    GrayImage { w: dst_w, h: dst_h, data: out }
}

pub fn resize_bilinear_rgb(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    let sx = src.w as f64 / dst_w as f64;
    let sy = src.h as f64 / dst_h as f64;
    let mut xs = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let fx = (dx as f64 + 0.5) * sx - 0.5;
        let x0 = fx.floor() as i32;
        let wx = (fx - x0 as f64) as f32;
        xs.push((
            clamp_i(x0, 0, src.w as i32 - 1),
            clamp_i(x0 + 1, 0, src.w as i32 - 1),
            1.0 - wx,
            wx,
        ));
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for dy in 0..dst_h {
        let fy = (dy as f64 + 0.5) * sy - 0.5;
        let y0 = fy.floor() as i32;
        let wy = (fy - y0 as f64) as f32;
        let wy0 = 1.0 - wy;
        let iy0 = clamp_i(y0, 0, src.h as i32 - 1);
        let iy1 = clamp_i(y0 + 1, 0, src.h as i32 - 1);
        let r0 = &src.data[iy0 * src.w * 3..(iy0 + 1) * src.w * 3];
        let r1 = &src.data[iy1 * src.w * 3..(iy1 + 1) * src.w * 3];
        let orow = &mut out[dy * dst_w * 3..(dy + 1) * dst_w * 3];
        for (dx, &(ix0, ix1, w0, w1)) in xs.iter().enumerate() {
            for c in 0..3 {
                let v0 = r0[ix0 * 3 + c] as f32 * w0 + r0[ix1 * 3 + c] as f32 * w1;
                let v1 = r1[ix0 * 3 + c] as f32 * w0 + r1[ix1 * 3 + c] as f32 * w1;
                orow[dx * 3 + c] = (v0 * wy0 + v1 * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage { w: dst_w, h: dst_h, data: out }
}

#[inline]
fn cubic_weights(t: f32) -> [f32; 4] {
    let a = -0.75f32;
    [
        ((a * (t + 1.0) - 5.0 * a) * (t + 1.0) + 8.0 * a) * (t + 1.0) - 4.0 * a,
        ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0,
        ((a + 2.0) * (1.0 - t) - (a + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0,
        ((a * (2.0 - t) - 5.0 * a) * (2.0 - t) + 8.0 * a) * (2.0 - t) - 4.0 * a,
    ]
}

pub fn resize_bicubic_u8(src: &GrayImage, dst_w: usize, dst_h: usize) -> GrayImage {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    if src.w == dst_w && src.h == dst_h {
        return src.clone();
    }
    let sx = src.w as f64 / dst_w as f64;
    let sy = src.h as f64 / dst_h as f64;
    let mut xs = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let fx = (dx as f64 + 0.5) * sx - 0.5;
        let x0 = fx.floor() as i32;
        let t = (fx - x0 as f64) as f32;
        let idx = [
            clamp_i(x0 - 1, 0, src.w as i32 - 1),
            clamp_i(x0, 0, src.w as i32 - 1),
            clamp_i(x0 + 1, 0, src.w as i32 - 1),
            clamp_i(x0 + 2, 0, src.w as i32 - 1),
        ];
        xs.push((idx, cubic_weights(t)));
    }
    let mut tmp = vec![0.0f32; src.h * dst_w];
    for r in 0..src.h {
        let srow = &src.data[r * src.w..(r + 1) * src.w];
        let trow = &mut tmp[r * dst_w..(r + 1) * dst_w];
        for (dx, &(ix, w)) in xs.iter().enumerate() {
            trow[dx] = srow[ix[0]] as f32 * w[0]
                + srow[ix[1]] as f32 * w[1]
                + srow[ix[2]] as f32 * w[2]
                + srow[ix[3]] as f32 * w[3];
        }
    }
    let mut out = vec![0u8; dst_w * dst_h];
    for dy in 0..dst_h {
        let fy = (dy as f64 + 0.5) * sy - 0.5;
        let y0 = fy.floor() as i32;
        let wy = cubic_weights((fy - y0 as f64) as f32);
        let iy = [
            clamp_i(y0 - 1, 0, src.h as i32 - 1),
            clamp_i(y0, 0, src.h as i32 - 1),
            clamp_i(y0 + 1, 0, src.h as i32 - 1),
            clamp_i(y0 + 2, 0, src.h as i32 - 1),
        ];
        let orow = &mut out[dy * dst_w..(dy + 1) * dst_w];
        for dx in 0..dst_w {
            let v = tmp[iy[0] * dst_w + dx] * wy[0]
                + tmp[iy[1] * dst_w + dx] * wy[1]
                + tmp[iy[2] * dst_w + dx] * wy[2]
                + tmp[iy[3] * dst_w + dx] * wy[3];
            orow[dx] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    GrayImage { w: dst_w, h: dst_h, data: out }
}

pub fn resize_bicubic_rgb(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    if src.w == dst_w && src.h == dst_h {
        return src.clone();
    }
    let sx = src.w as f64 / dst_w as f64;
    let sy = src.h as f64 / dst_h as f64;
    let mut xs = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let fx = (dx as f64 + 0.5) * sx - 0.5;
        let x0 = fx.floor() as i32;
        let t = (fx - x0 as f64) as f32;
        let idx = [
            clamp_i(x0 - 1, 0, src.w as i32 - 1),
            clamp_i(x0, 0, src.w as i32 - 1),
            clamp_i(x0 + 1, 0, src.w as i32 - 1),
            clamp_i(x0 + 2, 0, src.w as i32 - 1),
        ];
        xs.push((idx, cubic_weights(t)));
    }
    let mut tmp = vec![0.0f32; src.h * dst_w * 3];
    for r in 0..src.h {
        let srow = &src.data[r * src.w * 3..(r + 1) * src.w * 3];
        let trow = &mut tmp[r * dst_w * 3..(r + 1) * dst_w * 3];
        for (dx, &(ix, w)) in xs.iter().enumerate() {
            for c in 0..3 {
                trow[dx * 3 + c] = srow[ix[0] * 3 + c] as f32 * w[0]
                    + srow[ix[1] * 3 + c] as f32 * w[1]
                    + srow[ix[2] * 3 + c] as f32 * w[2]
                    + srow[ix[3] * 3 + c] as f32 * w[3];
            }
        }
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for dy in 0..dst_h {
        let fy = (dy as f64 + 0.5) * sy - 0.5;
        let y0 = fy.floor() as i32;
        let wy = cubic_weights((fy - y0 as f64) as f32);
        let iy = [
            clamp_i(y0 - 1, 0, src.h as i32 - 1),
            clamp_i(y0, 0, src.h as i32 - 1),
            clamp_i(y0 + 1, 0, src.h as i32 - 1),
            clamp_i(y0 + 2, 0, src.h as i32 - 1),
        ];
        let orow = &mut out[dy * dst_w * 3..(dy + 1) * dst_w * 3];
        for dx in 0..dst_w {
            for c in 0..3 {
                let v = tmp[(iy[0] * dst_w + dx) * 3 + c] * wy[0]
                    + tmp[(iy[1] * dst_w + dx) * 3 + c] * wy[1]
                    + tmp[(iy[2] * dst_w + dx) * 3 + c] * wy[2]
                    + tmp[(iy[3] * dst_w + dx) * 3 + c] * wy[3];
                orow[dx * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage { w: dst_w, h: dst_h, data: out }
}

#[cfg_attr(not(feature = "table"), allow(dead_code))]
pub fn median_blur_u8(src: &GrayImage, ksize: usize) -> GrayImage {
    let rad = ksize / 2;
    let w = src.w;
    let h = src.h;
    if w == 0 || h == 0 || ksize <= 1 {
        return src.clone();
    }
    let mut out = vec![0u8; w * h];
    let target = (ksize * ksize) / 2;
    let mut col_hist = vec![[0u16; 256]; w];
    for r in 0..h {
        let mut hwin = [0u16; 256];
        if r == 0 {
            for y in 0..ksize {
                let sy = clamp_i(y as i32 - rad as i32, 0, h as i32 - 1);
                for x in 0..w {
                    col_hist[x][src.data[sy * w + x] as usize] += 1;
                }
            }
        } else {
            let y_out = clamp_i(r as i32 - rad as i32 - 1, 0, h as i32 - 1);
            let y_in = clamp_i(r as i32 + rad as i32, 0, h as i32 - 1);
            if y_out != y_in {
                for x in 0..w {
                    col_hist[x][src.data[y_out * w + x] as usize] -= 1;
                    col_hist[x][src.data[y_in * w + x] as usize] += 1;
                }
            }
        }
        for x in 0..ksize {
            let sx = clamp_i(x as i32 - rad as i32, 0, w as i32 - 1);
            for b in 0..256 {
                hwin[b] += col_hist[sx][b];
            }
        }
        for x in 0..w {
            if x > 0 {
                let x_out = clamp_i(x as i32 - rad as i32 - 1, 0, w as i32 - 1);
                let x_in = clamp_i(x as i32 + rad as i32, 0, w as i32 - 1);
                if x_out != x_in {
                    for b in 0..256 {
                        hwin[b] = hwin[b] + col_hist[x_in][b] - col_hist[x_out][b];
                    }
                }
            }
            let mut acc = 0usize;
            let mut med = 0u8;
            for (b, &cnt) in hwin.iter().enumerate() {
                acc += cnt as usize;
                if acc > target {
                    med = b as u8;
                    break;
                }
            }
            out[r * w + x] = med;
        }
    }
    GrayImage { w, h, data: out }
}

pub fn median_blur_rgb(src: &RgbImage, ksize: usize) -> RgbImage {
    let rad = ksize / 2;
    let w = src.w;
    let h = src.h;
    let mut out = vec![0u8; w * h * 3];
    let target = (ksize * ksize) / 2;
    for c in 0..3 {
        let mut col_hist = vec![[0u16; 256]; w];
        for r in 0..h {
            let mut hwin = [0u16; 256];
            if r == 0 {
                for y in 0..ksize {
                    let sy = clamp_i(y as i32 - rad as i32, 0, h as i32 - 1);
                    for x in 0..w {
                        col_hist[x][src.data[(sy * w + x) * 3 + c] as usize] += 1;
                    }
                }
            } else {
                let y_out = clamp_i(r as i32 - rad as i32 - 1, 0, h as i32 - 1);
                let y_in = clamp_i(r as i32 + rad as i32, 0, h as i32 - 1);
                if y_out != y_in {
                    for x in 0..w {
                        col_hist[x][src.data[(y_out * w + x) * 3 + c] as usize] -= 1;
                        col_hist[x][src.data[(y_in * w + x) * 3 + c] as usize] += 1;
                    }
                }
            }
            for x in 0..ksize {
                let sx = clamp_i(x as i32 - rad as i32, 0, w as i32 - 1);
                for b in 0..256 {
                    hwin[b] += col_hist[sx][b];
                }
            }
            for x in 0..w {
                if x > 0 {
                    let x_out = clamp_i(x as i32 - rad as i32 - 1, 0, w as i32 - 1);
                    let x_in = clamp_i(x as i32 + rad as i32, 0, w as i32 - 1);
                    if x_out != x_in {
                        for b in 0..256 {
                            hwin[b] = hwin[b] + col_hist[x_in][b] - col_hist[x_out][b];
                        }
                    }
                }
                let mut acc = 0usize;
                let mut med = 0u8;
                for (b, &cnt) in hwin.iter().enumerate() {
                    acc += cnt as usize;
                    if acc > target {
                        med = b as u8;
                        break;
                    }
                }
                out[(r * w + x) * 3 + c] = med;
            }
        }
    }
    RgbImage { w, h, data: out }
}

fn erode_rgb_3x3(src: &RgbImage) -> RgbImage {
    let w = src.w;
    let h = src.h;
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h.saturating_sub(1));
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w.saturating_sub(1));
            for c in 0..3 {
                let mut mn = 255u8;
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        mn = mn.min(src.data[(yy * w + xx) * 3 + c]);
                    }
                }
                out[(y * w + x) * 3 + c] = mn;
            }
        }
    }
    RgbImage { w, h, data: out }
}

fn dilate_rgb_3x3(src: &RgbImage) -> RgbImage {
    let w = src.w;
    let h = src.h;
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h.saturating_sub(1));
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w.saturating_sub(1));
            for c in 0..3 {
                let mut mx = 0u8;
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        mx = mx.max(src.data[(yy * w + xx) * 3 + c]);
                    }
                }
                out[(y * w + x) * 3 + c] = mx;
            }
        }
    }
    RgbImage { w, h, data: out }
}

fn resize_bilinear_rgb_roi(
    src: &RgbImage,
    dst_w: usize,
    dst_h: usize,
    fx0: usize,
    fy0: usize,
    fx1: usize,
    fy1: usize,
) -> RgbImage {
    let rw = fx1.saturating_sub(fx0);
    let rh = fy1.saturating_sub(fy0);
    if rw == 0 || rh == 0 || src.w == 0 || src.h == 0 {
        return RgbImage { w: rw, h: rh, data: Vec::new() };
    }
    let sx = src.w as f64 / dst_w.max(1) as f64;
    let sy = src.h as f64 / dst_h.max(1) as f64;
    let mut xs = Vec::with_capacity(rw);
    for dx in fx0..fx1 {
        let fx = (dx as f64 + 0.5) * sx - 0.5;
        let x0 = fx.floor() as i32;
        let wx = (fx - x0 as f64) as f32;
        xs.push((
            clamp_i(x0, 0, src.w as i32 - 1),
            clamp_i(x0 + 1, 0, src.w as i32 - 1),
            1.0 - wx,
            wx,
        ));
    }
    let mut out = vec![0u8; rw * rh * 3];
    for (ry, dy) in (fy0..fy1).enumerate() {
        let fy = (dy as f64 + 0.5) * sy - 0.5;
        let y0 = fy.floor() as i32;
        let wy = (fy - y0 as f64) as f32;
        let wy0 = 1.0 - wy;
        let iy0 = clamp_i(y0, 0, src.h as i32 - 1);
        let iy1 = clamp_i(y0 + 1, 0, src.h as i32 - 1);
        let r0 = &src.data[iy0 * src.w * 3..(iy0 + 1) * src.w * 3];
        let r1 = &src.data[iy1 * src.w * 3..(iy1 + 1) * src.w * 3];
        let orow = &mut out[ry * rw * 3..(ry + 1) * rw * 3];
        for (rx, &(ix0, ix1, w0, w1)) in xs.iter().enumerate() {
            for c in 0..3 {
                let v0 = r0[ix0 * 3 + c] as f32 * w0 + r0[ix1 * 3 + c] as f32 * w1;
                let v1 = r1[ix0 * 3 + c] as f32 * w0 + r1[ix1 * 3 + c] as f32 * w1;
                orow[rx * 3 + c] = (v0 * wy0 + v1 * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage { w: rw, h: rh, data: out }
}

/// Exact port of ocr_pipe.ocr_to_gray(bgr, pol) operating on RGB image,
/// including dark-ink-gated highlighter transmission and step-edge-immune chromatic stroke contrast.
pub fn ocr_to_gray(rgb: &RgbImage, pol: &str) -> GrayImage {
    let mut y = rgb.to_gray();
    let h = y.h;
    let w = y.w;
    if pol != "color" || h == 0 || w == 0 {
        return y;
    }

    let sw_sm = (w / 8).max(16);
    let sh_sm = (h / 8).max(16);
    let sm = if w >= sw_sm * 8 && h >= sh_sm * 8 && w.max(h) >= 3200 {
        let mut sdata = vec![0u8; sw_sm * sh_sm * 3];
        for sy in 0..sh_sm {
            let y0 = sy * 8;
            let dst = &mut sdata[sy * sw_sm * 3..(sy + 1) * sw_sm * 3];
            let mut row_acc = vec![0u32; sw_sm * 3];
            for dy in 0..8 {
                let srow = &rgb.data[(y0 + dy) * w * 3..(y0 + dy) * w * 3 + sw_sm * 24];
                for (sx, px8) in srow.chunks_exact(24).enumerate() {
                    let a = &mut row_acc[sx * 3..sx * 3 + 3];
                    for dx in 0..8 {
                        a[0] += px8[dx * 3] as u32;
                        a[1] += px8[dx * 3 + 1] as u32;
                        a[2] += px8[dx * 3 + 2] as u32;
                    }
                }
            }
            for i in 0..sw_sm * 3 {
                dst[i] = ((row_acc[i] + 32) / 64) as u8;
            }
        }
        RgbImage { w: sw_sm, h: sh_sm, data: sdata }
    } else {
        resize_area_rgb(rgb, sw_sm, sh_sm)
    };
    let total_sm = sm.w * sm.h;
    let mut sat_cnt_24 = 0usize;
    let mut sm_sat_28 = vec![0u8; total_sm];
    let mut hl_cand = vec![0u8; total_sm];
    let mut dark_achrom = vec![0u8; total_sm];
    let mut white_bg = vec![0u8; total_sm];
    let mut hl_cnt = 0usize;
    for (idx, px) in sm.data.chunks_exact(3).enumerate() {
        let mx = px[0].max(px[1]).max(px[2]) as i16;
        let mn = px[0].min(px[1]).min(px[2]) as i16;
        let sat = mx - mn;
        let lum = ((4899u32 * px[0] as u32 + 9617u32 * px[1] as u32 + 1868u32 * px[2] as u32 + 8192) >> 14) as i16;
        if sat >= 24 {
            sat_cnt_24 += 1;
        }
        if sat >= 28 {
            sm_sat_28[idx] = 255;
        }
        if mx < 105 && sat < 42 {
            dark_achrom[idx] = 1;
        }
        if mn >= 225 && sat < 20 {
            white_bg[idx] = 1;
        }
        if mx >= 170 && sat >= 48 && lum >= 95 {
            hl_cand[idx] = 255;
            hl_cnt += 1;
        }
    }

    // (1) Dark-ink-gated highlighter band local transmission
    if hl_cnt >= 12 {
        let hl_cl = morph_close_bin(&hl_cand, sm.w, sm.h, 7, 3);
        let (n_hl, lab_hl, st_hl) = connected_components_8(&hl_cl, sm.w, sm.h);
        let mut valid_hl = vec![0u8; total_sm];
        let mut any_hl = false;
        for k in 1..n_hl {
            let [hx, hy, hw, hh, harea] = st_hl[k];
            if harea >= 14 && (hw as f32) >= 1.45 * (hh.max(1) as f32) {
                let x0 = (hx.max(0) as usize).min(sm.w);
                let y0 = (hy.max(0) as usize).min(sm.h);
                let x1 = ((hx + hw).max(0) as usize).min(sm.w);
                let y1 = ((hy + hh).max(0) as usize).min(sm.h);
                let area_bb = ((x1 - x0) * (y1 - y0)).max(1);
                let mut d_cnt = 0usize;
                let mut w_cnt = 0usize;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        let ii = yy * sm.w + xx;
                        d_cnt += dark_achrom[ii] as usize;
                        w_cnt += white_bg[ii] as usize;
                    }
                }
                if (d_cnt as f32 / area_bb as f32) >= 0.025 && (w_cnt as f32 / area_bb as f32) < 0.45 {
                    any_hl = true;
                    for (i, &l) in lab_hl.iter().enumerate() {
                        if l == k as i32 {
                            valid_hl[i] = 255;
                        }
                    }
                }
            }
        }
        if any_hl {
            let dil_hl = dilate_rect_bin(&valid_hl, sm.w, sm.h, 5, 3);
            let mut hx0 = sm.w;
            let mut hy0 = sm.h;
            let mut hx1 = 0usize;
            let mut hy1 = 0usize;
            for sy in 0..sm.h {
                let r_sl = &dil_hl[sy * sm.w..(sy + 1) * sm.w];
                for sx in 0..sm.w {
                    if r_sl[sx] > 0 {
                        hx0 = hx0.min(sx);
                        hy0 = hy0.min(sy);
                        hx1 = hx1.max(sx + 1);
                        hy1 = hy1.max(sy + 1);
                    }
                }
            }
            if hx0 < hx1 && hy0 < hy1 {
                let fy0_h = hy0 * h / sm.h;
                let fy1_h = ((hy1 * h + sm.h - 1) / sm.h).min(h);
                let fx0_h = hx0 * w / sm.w;
                let fx1_h = ((hx1 * w + sm.w - 1) / sm.w).min(w);
                for yy in fy0_h..fy1_h {
                    let sy = (yy * sm.h / h).min(sm.h - 1);
                    let d_row = &dil_hl[sy * sm.w..];
                    for xx in fx0_h..fx1_h {
                        let sx = (xx * sm.w / w).min(sm.w - 1);
                        if d_row[sx] > 0 {
                            let idx = yy * w + xx;
                            let px = &rgb.data[idx * 3..idx * 3 + 3];
                            let mx_f = px[0].max(px[1]).max(px[2]);
                            let mn_f = px[0].min(px[1]).min(px[2]);
                            if mx_f >= 155 && (mx_f as i16 - mn_f as i16) >= 36 {
                                if mx_f > y.data[idx] {
                                    y.data[idx] = mx_f;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if sat_cnt_24 < 4 {
        return y;
    }

    // (2) Step-edge-immune 3x3 chromatic envelope stroke contrast restoration
    let f_bg = (320.0f32 / (h.max(w).max(1) as f32)).min(0.22);
    let bw_s = ((w as f32 * f_bg).round() as usize).max(16);
    let bh_s = ((h as f32 * f_bg).round() as usize).max(16);
    let bg_small = if sm.w >= bw_s && sm.h >= bh_s {
        resize_area_rgb(&sm, bw_s, bh_s)
    } else {
        resize_area_rgb(rgb, bw_s, bh_s)
    };
    let bg_s = median_blur_rgb(&bg_small, 7);
    let bg_lo_s = erode_rgb_3x3(&bg_s);
    let bg_hi_s = dilate_rgb_3x3(&bg_s);

    let mut min_bx = bw_s;
    let mut min_by = bh_s;
    let mut max_bx = 0usize;
    let mut max_by = 0usize;
    for sy in 0..bh_s {
        let sm_y_nn = (sy * sm.h / bh_s).min(sm.h - 1);
        for sx in 0..bw_s {
            let sm_x_nn = (sx * sm.w / bw_s).min(sm.w - 1);
            let idx = (sy * bw_s + sx) * 3;
            let br = bg_s.data[idx] as i32;
            let bg_ = bg_s.data[idx + 1] as i32;
            let bb = bg_s.data[idx + 2] as i32;
            let by_s = (4899 * br + 9617 * bg_ + 1868 * bb + 8192) >> 14;
            let h_mx = bg_hi_s.data[idx].max(bg_hi_s.data[idx + 1]).max(bg_hi_s.data[idx + 2]) as i32;
            let l_mn = bg_lo_s.data[idx].min(bg_lo_s.data[idx + 1]).min(bg_lo_s.data[idx + 2]) as i32;
            if sm_sat_28[sm_y_nn * sm.w + sm_x_nn] > 0 || by_s < 225 || (h_mx - l_mn) >= 24 {
                min_bx = min_bx.min(sx);
                min_by = min_by.min(sy);
                max_bx = max_bx.max(sx + 1);
                max_by = max_by.max(sy + 1);
            }
        }
    }
    if min_bx >= max_bx || min_by >= max_by {
        return y;
    }
    let bx0 = min_bx.saturating_sub(2);
    let by0 = min_by.saturating_sub(2);
    let bx1 = (max_bx + 2).min(bw_s);
    let by1 = (max_by + 2).min(bh_s);
    let fx0 = bx0 * w / bw_s;
    let fy0 = by0 * h / bh_s;
    let fx1 = ((bx1 * w + bw_s - 1) / bw_s).min(w);
    let fy1 = ((by1 * h + bh_s - 1) / bh_s).min(h);
    let rw = fx1.saturating_sub(fx0);
    let rh = fy1.saturating_sub(fy0);
    if rw == 0 || rh == 0 {
        return y;
    }

    let bg_roi = resize_bilinear_rgb_roi(&bg_s, w, h, fx0, fy0, fx1, fy1);
    let lo_roi = resize_bilinear_rgb_roi(&bg_lo_s, w, h, fx0, fy0, fx1, fy1);
    let hi_roi = resize_bilinear_rgb_roi(&bg_hi_s, w, h, fx0, fy0, fx1, fy1);

    let mut dark_ink_roi = vec![0u8; rw * rh];
    for ry in 0..rh {
        let yy = fy0 + ry;
        for rx in 0..rw {
            let xx = fx0 + rx;
            let i = (yy * w + xx) * 3;
            let r = rgb.data[i];
            let g_c = rgb.data[i + 1];
            let b = rgb.data[i + 2];
            let mx_c = r.max(g_c).max(b);
            let mn_c = r.min(g_c).min(b);
            if mx_c < 105 && (mx_c - mn_c) < 42 {
                dark_ink_roi[ry * rw + rx] = 255;
            }
        }
    }
    let near_dark = dilate_rect_bin(&dark_ink_roi, rw, rh, 55, 33);

    for ry in 0..rh {
        let yy = fy0 + ry;
        for rx in 0..rw {
            let xx = fx0 + rx;
            let i_full = yy * w + xx;
            let i_roi = ry * rw + rx;
            let p_full = &rgb.data[i_full * 3..i_full * 3 + 3];
            let mn_px = p_full[0].min(p_full[1]).min(p_full[2]) as i16;
            let sat_px = p_full[0].max(p_full[1]).max(p_full[2]) as i16 - mn_px;
            let p_bg = &bg_roi.data[i_roi * 3..i_roi * 3 + 3];
            let sat_bg = p_bg[0].max(p_bg[1]).max(p_bg[2]) as i16
                - p_bg[0].min(p_bg[1]).min(p_bg[2]) as i16;
            if sat_px.max(sat_bg) < 22 {
                continue;
            }
            let p_lo = &lo_roi.data[i_roi * 3..i_roi * 3 + 3];
            let p_hi = &hi_roi.data[i_roi * 3..i_roi * 3 + 3];

            let mut d_chr = 0i16;
            let mut d_chr_min = i16::MAX;
            for c in 0..3 {
                let da = p_full[c].saturating_sub(p_hi[c]);
                let db = p_lo[c].saturating_sub(p_full[c]);
                let dv = da.max(db) as i16;
                d_chr = d_chr.max(dv);
                d_chr_min = d_chr_min.min(dv);
            }
            if (d_chr - d_chr_min) < 14 {
                continue;
            }
            let by = ((4899i32 * p_bg[0] as i32 + 9617i32 * p_bg[1] as i32 + 1868i32 * p_bg[2] as i32 + 8192) >> 14) as i16;
            let yi = y.data[i_full] as i16;
            let dy = (yi - by).abs();
            let seal_guard = near_dark[i_roi] > 0 && by >= 195 && (p_full[0] as i16 - p_full[1] as i16) >= 18;
            let cond_iso = dy < 52 && d_chr >= 32 && (d_chr + 8) > dy;
            let cond_warm_cyan = by >= 190
                && yi < by
                && (p_full[1] as i16 - mn_px) >= 40
                && dy < 145
                && d_chr >= 90
                && d_chr >= dy + 32;
            if (cond_iso || cond_warm_cyan) && !seal_guard {
                y.data[i_full] = if yi > by + 10 {
                    (yi + d_chr).min(255) as u8
                } else {
                    (by - ((d_chr * 11) >> 3)).max(0) as u8
                };
            }
        }
    }
    y
}

pub fn otsu_threshold(data: &[u8]) -> u8 {
    let mut hist = [0u64; 256];
    for &v in data {
        hist[v as usize] += 1;
    }
    let total = data.len() as f64;
    if total == 0.0 {
        return 0;
    }
    let mut sum_all = 0.0f64;
    for (t, &c) in hist.iter().enumerate() {
        sum_all += (t as f64) * (c as f64);
    }
    let mut sum_b = 0.0f64;
    let mut w_b = 0.0f64;
    let mut max_var = -1.0f64;
    let mut thr = 0u8;
    for (t, &c) in hist.iter().enumerate() {
        w_b += c as f64;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0.0 {
            break;
        }
        sum_b += (t as f64) * (c as f64);
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let var = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if var > max_var {
            max_var = var;
            thr = t as u8;
        }
    }
    thr
}

pub fn median_u8(vals: &[u8]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut hist = [0u32; 256];
    for &v in vals {
        hist[v as usize] += 1;
    }
    let n = vals.len();
    let k1 = (n - 1) / 2;
    let k2 = n / 2;
    let mut acc = 0usize;
    let mut v1 = 0u8;
    let mut v2 = 0u8;
    let mut got1 = false;
    for (i, &c) in hist.iter().enumerate() {
        acc += c as usize;
        if !got1 && acc > k1 {
            v1 = i as u8;
            got1 = true;
        }
        if acc > k2 {
            v2 = i as u8;
            break;
        }
    }
    0.5 * (v1 as f32 + v2 as f32)
}

pub fn median_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

pub fn quantile_f32(vals: &[f32], q: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let pos = q.clamp(0.0, 1.0) * (v.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f32;
    v[lo] * (1.0 - frac) + v[hi] * frac
}

/// Fast 8-connected components labeling using path-compressed union-find.
/// Returns `(n_labels_including_0, labels, stats)` where `stats[k] = [x0, y0, w, h, area]`.
pub fn connected_components_8(mask: &[u8], w: usize, h: usize) -> (usize, Vec<i32>, Vec<[i32; 5]>) {
    let mut lab = vec![0i32; w * h];
    let mut parent: Vec<i32> = vec![0];
    #[inline]
    fn find(parent: &mut [i32], mut x: i32) -> i32 {
        while parent[x as usize] != x {
            let px = parent[x as usize];
            parent[x as usize] = parent[px as usize];
            x = px;
        }
        x
    }
    #[inline]
    fn unite(parent: &mut [i32], a: i32, b: i32) -> i32 {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra == rb {
            ra
        } else if ra < rb {
            parent[rb as usize] = ra;
            ra
        } else {
            parent[ra as usize] = rb;
            rb
        }
    }

    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            if mask[row_off + x] == 0 {
                continue;
            }
            let mut nbs = [0i32; 4];
            let mut nn = 0usize;
            if x > 0 && lab[row_off + x - 1] > 0 {
                nbs[nn] = lab[row_off + x - 1];
                nn += 1;
            }
            if y > 0 {
                let prev = (y - 1) * w;
                if x > 0 && lab[prev + x - 1] > 0 {
                    nbs[nn] = lab[prev + x - 1];
                    nn += 1;
                }
                if lab[prev + x] > 0 {
                    nbs[nn] = lab[prev + x];
                    nn += 1;
                }
                if x + 1 < w && lab[prev + x + 1] > 0 {
                    nbs[nn] = lab[prev + x + 1];
                    nn += 1;
                }
            }
            if nn == 0 {
                let id = parent.len() as i32;
                parent.push(id);
                lab[row_off + x] = id;
            } else {
                let mut best = find(&mut parent, nbs[0]);
                for &nb in &nbs[1..nn] {
                    best = unite(&mut parent, best, nb);
                }
                lab[row_off + x] = best;
            }
        }
    }

    let mut remap = vec![0i32; parent.len()];
    let mut n_out = 1i32;
    for i in 1..parent.len() {
        let r = find(&mut parent, i as i32);
        if remap[r as usize] == 0 {
            remap[r as usize] = n_out;
            n_out += 1;
        }
        remap[i] = remap[r as usize];
    }
    let n = n_out as usize;
    let mut stats = vec![[i32::MAX, i32::MAX, i32::MIN, i32::MIN, 0i32]; n];
    stats[0] = [0, 0, w as i32, h as i32, 0];
    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let l = lab[row_off + x];
            if l > 0 {
                let nl = remap[l as usize];
                lab[row_off + x] = nl;
                let st = &mut stats[nl as usize];
                let xi = x as i32;
                let yi = y as i32;
                st[0] = min(st[0], xi);
                st[1] = min(st[1], yi);
                st[2] = max(st[2], xi);
                st[3] = max(st[3], yi);
                st[4] += 1;
            } else {
                stats[0][4] += 1;
            }
        }
    }
    for st in stats.iter_mut().skip(1) {
        if st[4] > 0 {
            st[2] = st[2] - st[0] + 1;
            st[3] = st[3] - st[1] + 1;
        } else {
            *st = [0, 0, 0, 0, 0];
        }
    }
    (n, lab, stats)
}

/// Exact port of ocr_pipe._polar(a, pol).
pub fn polar(img: &GrayImage, pol: &str) -> GrayImage {
    let w = img.w;
    let h = img.h;
    if pol == "minority" {
        let t = otsu_threshold(&img.data);
        let le = img.data.iter().filter(|&&v| v <= t).count();
        if le * 2 > img.data.len() {
            return GrayImage {
                w,
                h,
                data: img.data.iter().map(|&v| 255 - v).collect(),
            };
        }
        return img.clone();
    }
    if pol != "color" {
        if median_u8(&img.data) < 110.0 {
            return GrayImage {
                w,
                h,
                data: img.data.iter().map(|&v| 255 - v).collect(),
            };
        }
        return img.clone();
    }

    if h < 6 || w < 6 || median_u8(&img.data) >= 185.0 {
        return img.clone();
    }
    let iy0 = ((h as f64 * 0.12).round() as usize).min(h - 1);
    let iy1 = ((h as f64 * 0.88).round() as usize).max(iy0 + 1).min(h);
    let (ix0, ix1) = if w >= 24 {
        let x0 = (w as f64 * 0.08).round() as usize;
        (x0, ((w as f64 * 0.92).round() as usize).max(x0 + 1).min(w))
    } else {
        (0, w)
    };
    let mut core = Vec::new();
    for y in iy0..iy1 {
        core.extend_from_slice(&img.data[y * w + ix0..y * w + ix1]);
    }
    if core.len() < 16 {
        core = img.data.clone();
    }
    let mut hist = [0.0f32; 32];
    for &v in &core {
        hist[(v >> 3) as usize] += 1.0;
    }
    let mut sm_h = [0.0f32; 32];
    let mut pk = 0usize;
    let mut best_h = -1.0f32;
    for i in 0..32 {
        let s = (if i > 0 { 0.25 * hist[i - 1] } else { 0.0 })
            + 0.5 * hist[i]
            + (if i + 1 < 32 { 0.25 * hist[i + 1] } else { 0.0 });
        sm_h[i] = s;
        if s > best_h {
            best_h = s;
            pk = i;
        }
    }
    if pk >= 27 && median_u8(&core) < 165.0 {
        let mut dark_pk = 0usize;
        let mut dark_best = 0.0f32;
        for (i, &s) in sm_h[..23].iter().enumerate() {
            if s > dark_best {
                dark_best = s;
                dark_pk = i;
            }
        }
        if dark_best > 0.0 {
            pk = dark_pk;
        }
    }
    let lo_b = ((pk as i32 - 1).max(0) * 8) as u8;
    let hi_b = ((pk as i32 + 2) * 8).min(255) as u8;
    let in_pk: Vec<u8> = core.iter().copied().filter(|&v| v >= lo_b && v <= hi_b).collect();
    let b_val = if !in_pk.is_empty() {
        median_u8(&in_pk)
    } else {
        (pk * 8 + 4) as f32
    };
    let csize = core.len().max(1) as f32;
    let dark_tail = core.iter().filter(|&&v| (v as f32) < b_val - 28.0).count() as f32 / csize;
    let bright_tail = core.iter().filter(|&&v| (v as f32) > b_val + 28.0).count() as f32 / csize;
    let inv = b_val < 175.0 && bright_tail >= 0.03 && bright_tail > dark_tail * 1.25;
    if !inv {
        if b_val >= 205.0 || dark_tail < 0.02 {
            return img.clone();
        }
        let scale = (242.0 / b_val.max(65.0)).min(2.3);
        return GrayImage {
            w,
            h,
            data: img.data.iter().map(|&v| (v as f32 * scale).clamp(0.0, 255.0) as u8).collect(),
        };
    }

    let mut work = img.data.clone();
    let fill_v = b_val.round().clamp(0.0, 255.0) as u8;
    let bmask: Vec<u8> = work.iter().map(|&v| u8::from((v as f32) > b_val + 24.0)).collect();
    let (n_cc, labels, _) = connected_components_8(&bmask, w, h);
    let mut border_cnt = vec![[0usize; 4]; n_cc];
    for x in 0..w {
        let l_top = labels[x] as usize;
        if l_top > 0 {
            border_cnt[l_top][0] += 1;
        }
        let l_bot = labels[(h - 1) * w + x] as usize;
        if l_bot > 0 {
            border_cnt[l_bot][1] += 1;
        }
    }
    for y in 0..h {
        let l_left = labels[y * w] as usize;
        if l_left > 0 {
            border_cnt[l_left][2] += 1;
        }
        let l_right = labels[y * w + (w - 1)] as usize;
        if l_right > 0 {
            border_cnt[l_right][3] += 1;
        }
    }
    let th_l = max(4, (0.45 * h as f32) as usize);
    let th_t = max(6, (0.28 * w as f32) as usize);
    let th_sum = max(8, (0.60 * h as f32) as usize);
    let mut drop_cid = vec![false; n_cc];
    for cid in 1..n_cc {
        let [tc, bc, lc, rc] = border_cnt[cid];
        if tc + bc + lc + rc == 0 {
            continue;
        }
        if lc >= th_l || rc >= th_l || tc >= th_t || bc >= th_t || (tc + bc + lc + rc) >= th_sum {
            drop_cid[cid] = true;
        }
    }
    for (i, &cid) in labels.iter().enumerate() {
        if cid > 0 && drop_cid[cid as usize] {
            work[i] = fill_v;
        }
    }

    let bright_px: Vec<f32> = core
        .iter()
        .filter(|&&v| (v as f32) > b_val + 24.0)
        .map(|&v| v as f32)
        .collect();
    let w_ink = (if !bright_px.is_empty() {
        quantile_f32(&bright_px, 0.90)
    } else {
        255.0
    })
    .max(b_val + 35.0);
    let denom = w_ink - b_val;
    let out = work
        .into_iter()
        .map(|v| (255.0 - ((v as f32 - b_val) / denom).clamp(0.0, 1.0) * 235.0).clamp(0.0, 255.0) as u8)
        .collect();
    GrayImage { w, h, data: out }
}

/// 2D Monotone Chain convex hull returning vertices in CCW order.
pub fn convex_hull_2d(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if pts.is_empty() {
        return Vec::new();
    }
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
    if p.len() <= 2 {
        return p;
    }
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f32 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower = Vec::new();
    for &pt in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], pt) <= 0.0 {
            lower.pop();
        }
        lower.push(pt);
    }
    let mut upper = Vec::new();
    for &pt in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], pt) <= 0.0 {
            upper.pop();
        }
        upper.push(pt);
    }
    lower.pop();
    upper.pop();
    [lower, upper].concat()
}

/// Rotating-calipers minimum area bounding rectangle matching cv2.minAreaRect.
pub fn min_area_rect(pts: &[[f32; 2]]) -> (f32, f32, f32, f32, f32) {
    if pts.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let hull = convex_hull_2d(pts);
    if hull.len() == 1 {
        return (hull[0][0], hull[0][1], 0.0, 0.0, 0.0);
    }
    if hull.len() == 2 {
        let dx = hull[1][0] - hull[0][0];
        let dy = hull[1][1] - hull[0][1];
        return (
            0.5 * (hull[0][0] + hull[1][0]),
            0.5 * (hull[0][1] + hull[1][1]),
            dx.hypot(dy),
            0.0,
            dy.atan2(dx).to_degrees(),
        );
    }

    let mut best_area = f32::INFINITY;
    let mut best = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let len = ex.hypot(ey);
        if len < 1e-6 {
            continue;
        }
        let ux = ex / len;
        let uy = ey / len;
        let vx = -uy;
        let vy = ux;
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &pt in &hull {
            let pu = pt[0] * ux + pt[1] * uy;
            let pv = pt[0] * vx + pt[1] * vy;
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }
        let rw = max_u - min_u;
        let rh = max_v - min_v;
        let area = rw * rh;
        if area < best_area {
            best_area = area;
            let cu = 0.5 * (min_u + max_u);
            let cv = 0.5 * (min_v + max_v);
            let cx = cu * ux + cv * vx;
            let cy = cu * uy + cv * vy;
            best = (cx, cy, rw, rh, uy.atan2(ux).to_degrees());
        }
    }
    best
}

pub fn get_perspective_transform(src: [[f32; 2]; 4], dst: [[f32; 2]; 4]) -> Option<[f64; 9]> {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let x = src[i][0] as f64;
        let y = src[i][1] as f64;
        let u = dst[i][0] as f64;
        let v = dst[i][1] as f64;
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, v];
    }
    for col in 0..8 {
        let mut piv = col;
        for r in (col + 1)..8 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        let div = a[col][col];
        for c in col..9 {
            a[col][c] /= div;
        }
        for r in 0..8 {
            if r != col {
                let f = a[r][col];
                if f != 0.0 {
                    for c in col..9 {
                        a[r][c] -= f * a[col][c];
                    }
                }
            }
        }
    }
    Some([
        a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0,
    ])
}

pub fn invert_3x3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = -(m[3] * m[8] - m[5] * m[6]);
    let c02 = m[3] * m[7] - m[4] * m[6];
    let c10 = -(m[1] * m[8] - m[2] * m[7]);
    let c11 = m[0] * m[8] - m[2] * m[6];
    let c12 = -(m[0] * m[7] - m[1] * m[6]);
    let c20 = m[1] * m[5] - m[2] * m[4];
    let c21 = -(m[0] * m[5] - m[2] * m[3]);
    let c22 = m[0] * m[4] - m[1] * m[3];
    let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if det.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        c00 * inv, c10 * inv, c20 * inv,
        c01 * inv, c11 * inv, c21 * inv,
        c02 * inv, c12 * inv, c22 * inv,
    ])
}

pub fn warp_perspective_bilinear_replicate(src: &GrayImage, m_fwd: &[f64; 9], ow: usize, oh: usize) -> GrayImage {
    let minv = match invert_3x3(m_fwd) {
        Some(v) => v,
        None => return GrayImage::new(ow, oh, 255),
    };
    let mut out = vec![0u8; ow * oh];
    let wmax = src.w as i32 - 1;
    let hmax = src.h as i32 - 1;
    for y in 0..oh {
        let yf = y as f64;
        for x in 0..ow {
            let xf = x as f64;
            let denom = minv[6] * xf + minv[7] * yf + minv[8];
            let sx = (minv[0] * xf + minv[1] * yf + minv[2]) / denom;
            let sy = (minv[3] * xf + minv[4] * yf + minv[5]) / denom;
            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let fx = (sx - x0 as f64) as f32;
            let fy = (sy - y0 as f64) as f32;
            let ix0 = clamp_i(x0, 0, wmax);
            let ix1 = clamp_i(x0 + 1, 0, wmax);
            let iy0 = clamp_i(y0, 0, hmax);
            let iy1 = clamp_i(y0 + 1, 0, hmax);
            let p00 = src.data[iy0 * src.w + ix0] as f32;
            let p01 = src.data[iy0 * src.w + ix1] as f32;
            let p10 = src.data[iy1 * src.w + ix0] as f32;
            let p11 = src.data[iy1 * src.w + ix1] as f32;
            let v0 = p00 + fx * (p01 - p00);
            let v1 = p10 + fx * (p11 - p10);
            out[y * ow + x] = (v0 + fy * (v1 - v0)).round().clamp(0.0, 255.0) as u8;
        }
    }
    GrayImage { w: ow, h: oh, data: out }
}

pub fn warp_perspective_bilinear_replicate_rgb(src: &RgbImage, m_fwd: &[f64; 9], ow: usize, oh: usize) -> RgbImage {
    let minv = match invert_3x3(m_fwd) {
        Some(v) => v,
        None => {
            return RgbImage {
                w: ow,
                h: oh,
                data: vec![255u8; ow * oh * 3],
            }
        }
    };
    let mut out = vec![0u8; ow * oh * 3];
    let wmax = src.w as i32 - 1;
    let hmax = src.h as i32 - 1;
    for y in 0..oh {
        let yf = y as f64;
        for x in 0..ow {
            let xf = x as f64;
            let denom = minv[6] * xf + minv[7] * yf + minv[8];
            let sx = (minv[0] * xf + minv[1] * yf + minv[2]) / denom;
            let sy = (minv[3] * xf + minv[4] * yf + minv[5]) / denom;
            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let fx = (sx - x0 as f64) as f32;
            let fy = (sy - y0 as f64) as f32;
            let ix0 = clamp_i(x0, 0, wmax);
            let ix1 = clamp_i(x0 + 1, 0, wmax);
            let iy0 = clamp_i(y0, 0, hmax);
            let iy1 = clamp_i(y0 + 1, 0, hmax);
            let dst = (y * ow + x) * 3;
            for c in 0..3 {
                let p00 = src.data[(iy0 * src.w + ix0) * 3 + c] as f32;
                let p01 = src.data[(iy0 * src.w + ix1) * 3 + c] as f32;
                let p10 = src.data[(iy1 * src.w + ix0) * 3 + c] as f32;
                let p11 = src.data[(iy1 * src.w + ix1) * 3 + c] as f32;
                let v0 = p00 + fx * (p01 - p00);
                let v1 = p10 + fx * (p11 - p10);
                out[dst + c] = (v0 + fy * (v1 - v0)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage { w: ow, h: oh, data: out }
}

pub fn copy_make_border_replicate(src: &GrayImage, top: usize, bot: usize, left: usize, right: usize) -> GrayImage {
    let nw = src.w + left + right;
    let nh = src.h + top + bot;
    let mut out = vec![0u8; nw * nh];
    for y in 0..nh {
        let sy = clamp_i(y as i32 - top as i32, 0, src.h as i32 - 1);
        for x in 0..nw {
            let sx = clamp_i(x as i32 - left as i32, 0, src.w as i32 - 1);
            out[y * nw + x] = src.data[sy * src.w + sx];
        }
    }
    GrayImage { w: nw, h: nh, data: out }
}

pub fn copy_make_border_replicate_rgb(src: &RgbImage, top: usize, bot: usize, left: usize, right: usize) -> RgbImage {
    let nw = src.w + left + right;
    let nh = src.h + top + bot;
    let mut out = vec![0u8; nw * nh * 3];
    for y in 0..nh {
        let sy = clamp_i(y as i32 - top as i32, 0, src.h as i32 - 1);
        for x in 0..nw {
            let sx = clamp_i(x as i32 - left as i32, 0, src.w as i32 - 1);
            let s = (sy * src.w + sx) * 3;
            let d = (y * nw + x) * 3;
            out[d..d + 3].copy_from_slice(&src.data[s..s + 3]);
        }
    }
    RgbImage { w: nw, h: nh, data: out }
}

/// Exact port of ocr_pipe.project_color_crop_u8: returns (projected_u8_or_None, trim_v, skip_empty).
pub fn project_color_crop_u8(rgb_crop: &RgbImage, gray_crop: &GrayImage, pol: &str) -> (Option<GrayImage>, bool, bool) {
    let h = gray_crop.h;
    let w = gray_crop.w;
    if pol != "color" || rgb_crop.w != w || rgb_crop.h != h || h < 6 || w < 6 {
        return (Some(polar(gray_crop, pol)), median_u8(&gray_crop.data) < 165.0, false);
    }
    let n_px = w * h;
    let sat_cnt = rgb_crop
        .data
        .chunks_exact(3)
        .filter(|px| px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]) >= 28)
        .count();
    if (sat_cnt as f32 / n_px.max(1) as f32) < 0.02 {
        return (Some(polar(gray_crop, pol)), median_u8(&gray_crop.data) < 165.0, false);
    }

    let iy0 = (h as f64 * 0.16).round() as usize;
    let iy1 = ((h as f64 * 0.84).round() as usize).max(iy0 + 1).min(h);
    let (ix0, ix1) = if w >= 20 {
        let x0 = (w as f64 * 0.04).round() as usize;
        (x0, ((w as f64 * 0.96).round() as usize).max(x0 + 1).min(w))
    } else {
        (0, w)
    };
    let mut core: Vec<[f32; 3]> = Vec::with_capacity((iy1 - iy0) * (ix1 - ix0));
    let mut core_bins: Vec<usize> = Vec::with_capacity((iy1 - iy0) * (ix1 - ix0));
    for y in iy0..iy1 {
        for x in ix0..ix1 {
            let p = &rgb_crop.data[(y * w + x) * 3..];
            core.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            let bin = (p[0] as usize >> 4) + ((p[1] as usize >> 4) << 4) + ((p[2] as usize >> 4) << 8);
            core_bins.push(bin);
        }
    }
    if core.len() < 8 {
        return (Some(polar(gray_crop, pol)), median_u8(&gray_crop.data) < 165.0, false);
    }

    let mut hist = [0u32; 4096];
    for &b in &core_bins {
        hist[b] += 1;
    }
    let top_bin = hist
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut m0 = [Vec::new(), Vec::new(), Vec::new()];
    for (px, &b) in core.iter().zip(core_bins.iter()) {
        if b == top_bin {
            m0[0].push(px[0]);
            m0[1].push(px[1]);
            m0[2].push(px[2]);
        }
    }
    let c_bg0 = [median_f32(&m0[0]), median_f32(&m0[1]), median_f32(&m0[2])];
    let d0: Vec<f32> = core
        .iter()
        .map(|px| {
            let dr = px[0] - c_bg0[0];
            let dg = px[1] - c_bg0[1];
            let db = px[2] - c_bg0[2];
            (dr * dr + dg * dg + db * db).sqrt()
        })
        .collect();
    let mut in_bg = [Vec::new(), Vec::new(), Vec::new()];
    for (px, &dist) in core.iter().zip(d0.iter()) {
        if dist <= 26.0 {
            in_bg[0].push(px[0]);
            in_bg[1].push(px[1]);
            in_bg[2].push(px[2]);
        }
    }
    let c_bg = if in_bg[0].len() >= 8 {
        [median_f32(&in_bg[0]), median_f32(&in_bg[1]), median_f32(&in_bg[2])]
    } else {
        c_bg0
    };

    let bg_lum = 0.299 * c_bg[0] + 0.587 * c_bg[1] + 0.114 * c_bg[2];
    let bg_sat = c_bg[0].max(c_bg[1]).max(c_bg[2]) - c_bg[0].min(c_bg[1]).min(c_bg[2]);
    let dark_neutral_cnt = core
        .iter()
        .filter(|px| {
            let mx = px[0].max(px[1]).max(px[2]);
            let mn = px[0].min(px[1]).min(px[2]);
            mx < 105.0 && (mx - mn) < 40.0
        })
        .count();
    if bg_lum >= 180.0 && (dark_neutral_cnt as f32 / core.len() as f32) >= 0.018 {
        if bg_sat >= 35.0 {
            let max_ch = GrayImage {
                w,
                h,
                data: rgb_crop
                    .data
                    .chunks_exact(3)
                    .map(|p| p[0].max(p[1]).max(p[2]))
                    .collect(),
            };
            return (Some(polar(&max_ch, pol)), false, false);
        }
        return (Some(polar(gray_crop, pol)), false, false);
    }

    let fg_thr = quantile_f32(&d0, 0.88).max(28.0);
    let mut fg_c = [Vec::new(), Vec::new(), Vec::new()];
    for (px, &dist) in core.iter().zip(d0.iter()) {
        if dist >= fg_thr {
            fg_c[0].push(px[0]);
            fg_c[1].push(px[1]);
            fg_c[2].push(px[2]);
        }
    }
    if fg_c[0].len() < 6 {
        if bg_sat >= 35.0 || bg_lum < 180.0 {
            return (None, false, true);
        }
        return (Some(polar(gray_crop, pol)), false, false);
    }
    let c_fg = [median_f32(&fg_c[0]), median_f32(&fg_c[1]), median_f32(&fg_c[2])];
    let vec = [c_fg[0] - c_bg[0], c_fg[1] - c_bg[1], c_fg[2] - c_bg[2]];
    let dist = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    if dist < 26.0 {
        if bg_sat >= 35.0 || bg_lum < 180.0 {
            return (None, false, true);
        }
        return (Some(polar(gray_crop, pol)), false, false);
    }

    let u = [vec[0] / dist, vec[1] / dist, vec[2] / dist];
    let mut lin_data = Vec::with_capacity(n_px);
    for px in rgb_crop.data.chunks_exact(3) {
        let proj = (((px[0] as f32 - c_bg[0]) * u[0]
            + (px[1] as f32 - c_bg[1]) * u[1]
            + (px[2] as f32 - c_bg[2]) * u[2])
            / dist)
            .clamp(-0.08, 1.08);
        lin_data.push((248.0 - proj * 224.0).clamp(0.0, 255.0) as u8);
    }

    let mb = ((0.11 * h as f32).round() as usize).max(2).min(h / 3);
    let mb_x = ((0.11 * h as f32).round() as usize).max(2).min(w / 4);
    if mb > 0 && mb_x > 0 && h > 2 * mb && w > 2 * mb_x {
        let bmask: Vec<u8> = lin_data.iter().map(|&v| u8::from(v < 185)).collect();
        let (n_cc, lab, st) = connected_components_8(&bmask, w, h);
        if n_cc > 1 {
            let mut in_cnt = vec![0i32; n_cc];
            let mut edge_mask = vec![false; n_cc];
            for x in 0..w {
                edge_mask[lab[x] as usize] = true;
                edge_mask[lab[(h - 1) * w + x] as usize] = true;
            }
            for y in 0..h {
                edge_mask[lab[y * w] as usize] = true;
                edge_mask[lab[y * w + (w - 1)] as usize] = true;
            }
            for y in mb..(h - mb) {
                for x in mb_x..(w - mb_x) {
                    let cid = lab[y * w + x] as usize;
                    if cid > 0 {
                        in_cnt[cid] += 1;
                    }
                }
            }
            let min_lr = max(4, (0.45 * h as f32) as usize);
            let min_tb = max(6, (0.28 * w as f32) as usize);
            let min_vh = max(6, (0.72 * h as f32) as usize);
            let min_hw = max(10, (0.35 * w as f32) as usize);
            let max_vw = max(3, mb_x + 1);
            let max_hh = max(3, mb + 1);
            let mut erase = vec![false; n_cc];
            for cid in 1..n_cc {
                let area_c = st[cid][4];
                if area_c <= 0 || !edge_mask[cid] {
                    continue;
                }
                let comp_w = st[cid][2].max(0) as usize;
                let comp_h = st[cid][3].max(0) as usize;
                let is_vborder = comp_w <= max_vw && comp_h >= min_vh;
                let is_hborder = comp_h <= max_hh && comp_w >= min_hw;
                if !(is_vborder || is_hborder) {
                    continue;
                }
                let in_c = in_cnt[cid];
                if in_c == 0 {
                    erase[cid] = true;
                } else if (in_c as f32) < 0.35 * (area_c as f32) {
                    let c_id = cid as i32;
                    let lft_rows = (0..h).filter(|&yy| (0..mb_x).any(|xx| lab[yy * w + xx] == c_id)).count();
                    let rgt_rows = (0..h).filter(|&yy| ((w - mb_x)..w).any(|xx| lab[yy * w + xx] == c_id)).count();
                    let top_cols = (0..w).filter(|&xx| (0..mb).any(|yy| lab[yy * w + xx] == c_id)).count();
                    let bot_cols = (0..w).filter(|&xx| ((h - mb)..h).any(|yy| lab[yy * w + xx] == c_id)).count();
                    if (is_vborder && lft_rows.max(rgt_rows) >= min_lr)
                        || (is_hborder && top_cols.max(bot_cols) >= min_tb)
                    {
                        erase[cid] = true;
                    }
                }
            }
            for (v, &cid) in lin_data.iter_mut().zip(lab.iter()) {
                if cid > 0 && erase[cid as usize] {
                    *v = 248;
                }
            }
        }
    }

    let mut inner_vals = Vec::with_capacity((iy1 - iy0) * (ix1 - ix0));
    for y in iy0..iy1 {
        for x in ix0..ix1 {
            inner_vals.push(lin_data[y * w + x] as f32);
        }
    }
    if inner_vals.is_empty() || (quantile_f32(&inner_vals, 0.96) - quantile_f32(&inner_vals, 0.04)) < 38.0 {
        return (None, false, true);
    }
    (
        Some(GrayImage { w, h, data: lin_data }),
        bg_lum < 165.0 || bg_sat >= 35.0,
        false,
    )
}

pub fn copy_make_border_const(src: &GrayImage, top: usize, bot: usize, left: usize, right: usize, val: u8) -> GrayImage {
    let nw = src.w + left + right;
    let nh = src.h + top + bot;
    let mut out = vec![val; nw * nh];
    for y in 0..src.h {
        let dst = (y + top) * nw + left;
        out[dst..dst + src.w].copy_from_slice(&src.data[y * src.w..(y + 1) * src.w]);
    }
    GrayImage { w: nw, h: nh, data: out }
}

pub fn adaptive_threshold_mean_inv(src: &GrayImage, block_size: usize, c_val: i32) -> Vec<u8> {
    let w = src.w;
    let h = src.h;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let r = (block_size / 2) as isize;
    let mut h_sum = vec![0u32; w * h];
    let mut ps = vec![0u32; w + 1];
    for y in 0..h {
        let row = &src.data[y * w..(y + 1) * w];
        for x in 0..w {
            ps[x + 1] = ps[x] + row[x] as u32;
        }
        let dst = &mut h_sum[y * w..(y + 1) * w];
        for x in 0..w {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r + 1).min(w as isize) as usize;
            dst[x] = ps[x1] - ps[x0];
        }
    }
    let mut col_acc = vec![0u32; w];
    let init_y1 = ((r + 1) as usize).min(h);
    for yy in 0..init_y1 {
        let hs = &h_sum[yy * w..(yy + 1) * w];
        for x in 0..w {
            col_acc[x] += hs[x];
        }
    }
    let mut out = vec![0u8; w * h];
    let mut cur_y0 = 0usize;
    let mut cur_y1 = init_y1;
    for y in 0..h {
        let y0 = (y as isize - r).max(0) as usize;
        let y1 = (y as isize + r + 1).min(h as isize) as usize;
        while cur_y1 < y1 {
            let hs = &h_sum[cur_y1 * w..(cur_y1 + 1) * w];
            for x in 0..w {
                col_acc[x] += hs[x];
            }
            cur_y1 += 1;
        }
        while cur_y0 < y0 {
            let hs = &h_sum[cur_y0 * w..(cur_y0 + 1) * w];
            for x in 0..w {
                col_acc[x] -= hs[x];
            }
            cur_y0 += 1;
        }
        let hy = (y1 - y0) as i32;
        let src_row = &src.data[y * w..(y + 1) * w];
        let out_row = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r + 1).min(w as isize) as usize;
            let cnt = hy * (x1 - x0) as i32;
            let s = col_acc[x] as i32;
            let lhs = (src_row[x] as i32 + c_val + 1) * cnt;
            if lhs <= s + (cnt >> 1) {
                out_row[x] = 255;
            }
        }
    }
    out
}

pub fn erode_rect_bin(mask: &[u8], w: usize, h: usize, kw: usize, kh: usize) -> Vec<u8> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    if kw <= 1 && kh <= 1 {
        return mask.iter().map(|&v| if v > 0 { 255 } else { 0 }).collect();
    }
    let rx0 = kw / 2;
    let rx1 = kw.saturating_sub(rx0 + 1);
    let ry0 = kh / 2;
    let ry1 = kh.saturating_sub(ry0 + 1);

    let tmp: Vec<u8> = if kw <= 1 {
        mask.iter().map(|&v| u8::from(v > 0)).collect()
    } else {
        let mut t_buf = vec![0u8; w * h];
        let mut ps = vec![0u32; w + 1];
        for y in 0..h {
            let row = &mask[y * w..(y + 1) * w];
            for x in 0..w {
                ps[x + 1] = ps[x] + u32::from(row[x] > 0);
            }
            let dst = &mut t_buf[y * w..(y + 1) * w];
            for x in 0..w {
                let l = x.saturating_sub(rx0);
                let r = (x + rx1 + 1).min(w);
                dst[x] = u8::from(ps[r] - ps[l] == (r - l) as u32);
            }
        }
        if kh <= 1 {
            for v in &mut t_buf {
                *v *= 255;
            }
            return t_buf;
        }
        t_buf
    };

    let mut out = vec![0u8; w * h];
    let mut col_sum = vec![0u32; w];
    let init_b = (ry1 + 1).min(h);
    for yy in 0..init_b {
        let r_sl = &tmp[yy * w..(yy + 1) * w];
        for x in 0..w {
            col_sum[x] += r_sl[x] as u32;
        }
    }
    let mut cur_t = 0usize;
    let mut cur_b = init_b;
    for y in 0..h {
        let t = y.saturating_sub(ry0);
        let b = (y + ry1 + 1).min(h);
        while cur_b < b {
            let r_sl = &tmp[cur_b * w..(cur_b + 1) * w];
            for x in 0..w {
                col_sum[x] += r_sl[x] as u32;
            }
            cur_b += 1;
        }
        while cur_t < t {
            let r_sl = &tmp[cur_t * w..(cur_t + 1) * w];
            for x in 0..w {
                col_sum[x] -= r_sl[x] as u32;
            }
            cur_t += 1;
        }
        let need = (b - t) as u32;
        let dst = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            if col_sum[x] == need {
                dst[x] = 255;
            }
        }
    }
    out
}

pub fn dilate_rect_bin(mask: &[u8], w: usize, h: usize, kw: usize, kh: usize) -> Vec<u8> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    if kw <= 1 && kh <= 1 {
        return mask.iter().map(|&v| if v > 0 { 255 } else { 0 }).collect();
    }
    let rx0 = kw / 2;
    let rx1 = kw.saturating_sub(rx0 + 1);
    let ry0 = kh / 2;
    let ry1 = kh.saturating_sub(ry0 + 1);

    let tmp: Vec<u8> = if kw <= 1 {
        mask.iter().map(|&v| u8::from(v > 0)).collect()
    } else {
        let mut t_buf = vec![0u8; w * h];
        let mut ps = vec![0u32; w + 1];
        for y in 0..h {
            let row = &mask[y * w..(y + 1) * w];
            if !row.iter().any(|&v| v > 0) {
                continue;
            }
            for x in 0..w {
                ps[x + 1] = ps[x] + u32::from(row[x] > 0);
            }
            let dst = &mut t_buf[y * w..(y + 1) * w];
            for x in 0..w {
                let l = x.saturating_sub(rx0);
                let r = (x + rx1 + 1).min(w);
                dst[x] = u8::from(ps[r] - ps[l] > 0);
            }
        }
        if kh <= 1 {
            for v in &mut t_buf {
                *v *= 255;
            }
            return t_buf;
        }
        t_buf
    };

    let mut out = vec![0u8; w * h];
    let mut col_sum = vec![0u32; w];
    let init_b = (ry1 + 1).min(h);
    for yy in 0..init_b {
        let r_sl = &tmp[yy * w..(yy + 1) * w];
        for x in 0..w {
            col_sum[x] += r_sl[x] as u32;
        }
    }
    let mut cur_t = 0usize;
    let mut cur_b = init_b;
    for y in 0..h {
        let t = y.saturating_sub(ry0);
        let b = (y + ry1 + 1).min(h);
        while cur_b < b {
            let r_sl = &tmp[cur_b * w..(cur_b + 1) * w];
            for x in 0..w {
                col_sum[x] += r_sl[x] as u32;
            }
            cur_b += 1;
        }
        while cur_t < t {
            let r_sl = &tmp[cur_t * w..(cur_t + 1) * w];
            for x in 0..w {
                col_sum[x] -= r_sl[x] as u32;
            }
            cur_t += 1;
        }
        let dst = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            if col_sum[x] > 0 {
                dst[x] = 255;
            }
        }
    }
    out
}

pub fn morph_open_bin(mask: &[u8], w: usize, h: usize, kw: usize, kh: usize) -> Vec<u8> {
    let e = erode_rect_bin(mask, w, h, kw, kh);
    dilate_rect_bin(&e, w, h, kw, kh)
}

pub fn morph_close_bin(mask: &[u8], w: usize, h: usize, kw: usize, kh: usize) -> Vec<u8> {
    let d = dilate_rect_bin(mask, w, h, kw, kh);
    erode_rect_bin(&d, w, h, kw, kh)
}

pub fn fill_convex_or_poly(mask: &mut [u8], w: usize, h: usize, poly: &[[f32; 2]; 4], val: u8) {
    let min_y = poly.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
    let max_y = poly.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil().min((h as i32 - 1) as f32) as usize;
    if min_y > max_y || h == 0 || w == 0 {
        return;
    }
    let mut xs = Vec::with_capacity(4);
    for y in min_y..=max_y {
        xs.clear();
        let yf = y as f32 + 0.5;
        for i in 0..4 {
            let p0 = poly[i];
            let p1 = poly[(i + 1) % 4];
            if (p0[1] <= yf && p1[1] > yf) || (p1[1] <= yf && p0[1] > yf) {
                let x = p0[0] + (yf - p0[1]) * (p1[0] - p0[0]) / (p1[1] - p0[1]);
                xs.push(x);
            }
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        for pair in xs.chunks_exact(2) {
            let x0 = pair[0].floor().max(0.0) as usize;
            let x1 = pair[1].ceil().min((w as i32 - 1) as f32) as usize;
            if x0 <= x1 {
                for x in x0..=x1 {
                    mask[y * w + x] = val;
                }
            }
        }
    }
}

/// Rotate image CCW by 90 * k degrees (k in 0..4), matching np.rot90(img, k).
pub fn rot90_u8(src: &GrayImage, k: usize) -> GrayImage {
    match k % 4 {
        0 => src.clone(),
        1 => {
            let nw = src.h;
            let nh = src.w;
            let mut out = vec![0u8; nw * nh];
            for y in 0..src.h {
                for x in 0..src.w {
                    let ny = src.w - 1 - x;
                    let nx = y;
                    out[ny * nw + nx] = src.data[y * src.w + x];
                }
            }
            GrayImage { w: nw, h: nh, data: out }
        }
        2 => {
            let mut out = src.data.clone();
            out.reverse();
            GrayImage { w: src.w, h: src.h, data: out }
        }
        3 => {
            let nw = src.h;
            let nh = src.w;
            let mut out = vec![0u8; nw * nh];
            for y in 0..src.h {
                for x in 0..src.w {
                    let ny = x;
                    let nx = src.h - 1 - y;
                    out[ny * nw + nx] = src.data[y * src.w + x];
                }
            }
            GrayImage { w: nw, h: nh, data: out }
        }
        _ => unreachable!(),
    }
}

pub fn rot90_rgb(src: &RgbImage, k: usize) -> RgbImage {
    match k % 4 {
        0 => src.clone(),
        1 => {
            let nw = src.h;
            let nh = src.w;
            let mut out = vec![0u8; nw * nh * 3];
            for y in 0..src.h {
                for x in 0..src.w {
                    let ny = src.w - 1 - x;
                    let nx = y;
                    let s = (y * src.w + x) * 3;
                    let d = (ny * nw + nx) * 3;
                    out[d..d + 3].copy_from_slice(&src.data[s..s + 3]);
                }
            }
            RgbImage { w: nw, h: nh, data: out }
        }
        2 => {
            let nw = src.w;
            let nh = src.h;
            let n = nw * nh;
            let mut out = vec![0u8; n * 3];
            for i in 0..n {
                let s = (n - 1 - i) * 3;
                let d = i * 3;
                out[d..d + 3].copy_from_slice(&src.data[s..s + 3]);
            }
            RgbImage { w: nw, h: nh, data: out }
        }
        3 => {
            let nw = src.h;
            let nh = src.w;
            let mut out = vec![0u8; nw * nh * 3];
            for y in 0..src.h {
                for x in 0..src.w {
                    let ny = x;
                    let nx = src.h - 1 - y;
                    let s = (y * src.w + x) * 3;
                    let d = (ny * nw + nx) * 3;
                    out[d..d + 3].copy_from_slice(&src.data[s..s + 3]);
                }
            }
            RgbImage { w: nw, h: nh, data: out }
        }
        _ => unreachable!(),
    }
}

#[inline]
pub fn rot180_u8(src: &GrayImage) -> GrayImage {
    rot90_u8(src, 2)
}

pub fn erode_u8_rect(src: &[u8], w: usize, h: usize, kw: usize, kh: usize) -> Vec<u8> {
    let rx0 = kw / 2;
    let rx1 = kw - rx0 - 1;
    let ry0 = kh / 2;
    let ry1 = kh - ry0 - 1;
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let l = x.saturating_sub(rx0);
            let r = (x + rx1 + 1).min(w);
            tmp[y * w + x] = row[l..r].iter().copied().min().unwrap_or(0);
        }
    }
    let mut out = vec![255u8; w * h];
    for y in 0..h {
        let t = y.saturating_sub(ry0);
        let b = (y + ry1 + 1).min(h);
        let dst = &mut out[y * w..(y + 1) * w];
        for yy in t..b {
            let r_sl = &tmp[yy * w..(yy + 1) * w];
            for x in 0..w {
                dst[x] = dst[x].min(r_sl[x]);
            }
        }
    }
    out
}

pub fn dilate_u8_rect(src: &[u8], w: usize, h: usize, kw: usize, kh: usize) -> Vec<u8> {
    let rx0 = kw / 2;
    let rx1 = kw - rx0 - 1;
    let ry0 = kh / 2;
    let ry1 = kh - ry0 - 1;
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let l = x.saturating_sub(rx0);
            let r = (x + rx1 + 1).min(w);
            tmp[y * w + x] = row[l..r].iter().copied().max().unwrap_or(0);
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let t = y.saturating_sub(ry0);
        let b = (y + ry1 + 1).min(h);
        let dst = &mut out[y * w..(y + 1) * w];
        for yy in t..b {
            let r_sl = &tmp[yy * w..(yy + 1) * w];
            for x in 0..w {
                dst[x] = dst[x].max(r_sl[x]);
            }
        }
    }
    out
}

pub fn morph_close_u8_rect(src: &[u8], w: usize, h: usize, kw: usize, kh: usize) -> Vec<u8> {
    let d = dilate_u8_rect(src, w, h, kw, kh);
    erode_u8_rect(&d, w, h, kw, kh)
}

pub fn gaussian_blur_u8_sigma(src: &[u8], w: usize, h: usize, sigma: f32) -> Vec<u8> {
    if w == 0 || h == 0 || sigma <= 0.05 {
        return src.to_vec();
    }
    let rad = ((3.0 * sigma).ceil() as usize).clamp(1, 16);
    let klen = 2 * rad + 1;
    let mut k = vec![0.0f32; klen];
    let mut sum = 0.0f32;
    for i in 0..klen {
        let d = i as f32 - rad as f32;
        k[i] = (-0.5 * d * d / (sigma * sigma)).exp();
        sum += k[i];
    }
    for v in &mut k {
        *v /= sum;
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0f32;
            for (i, &wgt) in k.iter().enumerate() {
                let sx = clamp_i(x as i32 + i as i32 - rad as i32, 0, w as i32 - 1);
                acc += row[sx] as f32 * wgt;
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0u8; w * h];
    let mut acc_row = vec![0.0f32; w];
    for y in 0..h {
        acc_row.fill(0.0);
        for (i, &wgt) in k.iter().enumerate() {
            let sy = clamp_i(y as i32 + i as i32 - rad as i32, 0, h as i32 - 1);
            let r_sl = &tmp[sy * w..(sy + 1) * w];
            for x in 0..w {
                acc_row[x] += r_sl[x] * wgt;
            }
        }
        let dst = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            dst[x] = acc_row[x].round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[cfg_attr(not(feature = "table"), allow(dead_code))]
pub fn gaussian_blur_u8_sigma2(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    gaussian_blur_u8_sigma(src, w, h, 2.0)
}

pub fn gaussian_blur_rgb_sigma(src: &RgbImage, sigma: f32) -> RgbImage {
    let w = src.w;
    let h = src.h;
    if w == 0 || h == 0 || sigma <= 0.05 {
        return src.clone();
    }
    let rad = ((3.0 * sigma).ceil() as usize).clamp(1, 12);
    let klen = 2 * rad + 1;
    let mut k = vec![0.0f32; klen];
    let mut sum = 0.0f32;
    for i in 0..klen {
        let d = i as f32 - rad as f32;
        k[i] = (-0.5 * d * d / (sigma * sigma)).exp();
        sum += k[i];
    }
    for v in &mut k {
        *v /= sum;
    }
    let mut tmp = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            for (i, &wgt) in k.iter().enumerate() {
                let sx = clamp_i(x as i32 + i as i32 - rad as i32, 0, w as i32 - 1);
                let idx = (y * w + sx) * 3;
                a0 += src.data[idx] as f32 * wgt;
                a1 += src.data[idx + 1] as f32 * wgt;
                a2 += src.data[idx + 2] as f32 * wgt;
            }
            let d = (y * w + x) * 3;
            tmp[d] = a0;
            tmp[d + 1] = a1;
            tmp[d + 2] = a2;
        }
    }
    let mut out = vec![0u8; w * h * 3];
    let mut acc_row = vec![0.0f32; w * 3];
    for y in 0..h {
        acc_row.fill(0.0);
        for (i, &wgt) in k.iter().enumerate() {
            let sy = clamp_i(y as i32 + i as i32 - rad as i32, 0, h as i32 - 1);
            let r_sl = &tmp[sy * w * 3..(sy + 1) * w * 3];
            for idx in 0..w * 3 {
                acc_row[idx] += r_sl[idx] * wgt;
            }
        }
        let dst = &mut out[y * w * 3..(y + 1) * w * 3];
        for idx in 0..w * 3 {
            dst[idx] = acc_row[idx].round().clamp(0.0, 255.0) as u8;
        }
    }
    RgbImage { w, h, data: out }
}

pub fn blur_box_f32(src: &[f32], w: usize, h: usize, kw: usize, kh: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    if kw <= 1 && kh <= 1 {
        return src.to_vec();
    }
    let rx0 = kw / 2;
    let rx1 = kw.saturating_sub(rx0 + 1);
    let ry0 = kh / 2;
    let ry1 = kh.saturating_sub(ry0 + 1);

    let tmp_owned: Option<Vec<f32>> = if kw <= 1 {
        None
    } else {
        let mut t_buf = vec![0.0f32; w * h];
        let mut ps = vec![0.0f64; w + 1];
        for y in 0..h {
            let row = &src[y * w..(y + 1) * w];
            for x in 0..w {
                ps[x + 1] = ps[x] + row[x] as f64;
            }
            let dst = &mut t_buf[y * w..(y + 1) * w];
            for x in 0..w {
                let l = x.saturating_sub(rx0);
                let r = (x + rx1 + 1).min(w);
                dst[x] = ((ps[r] - ps[l]) / (r - l) as f64) as f32;
            }
        }
        if kh <= 1 {
            return t_buf;
        }
        Some(t_buf)
    };
    let tmp: &[f32] = tmp_owned.as_deref().unwrap_or(src);

    let mut out = vec![0.0f32; w * h];
    let mut col_sum = vec![0.0f64; w];
    let init_b = (ry1 + 1).min(h);
    for yy in 0..init_b {
        let r_sl = &tmp[yy * w..(yy + 1) * w];
        for x in 0..w {
            col_sum[x] += r_sl[x] as f64;
        }
    }
    let mut cur_t = 0usize;
    let mut cur_b = init_b;
    for y in 0..h {
        let t = y.saturating_sub(ry0);
        let b = (y + ry1 + 1).min(h);
        while cur_b < b {
            let r_sl = &tmp[cur_b * w..(cur_b + 1) * w];
            for x in 0..w {
                col_sum[x] += r_sl[x] as f64;
            }
            cur_b += 1;
        }
        while cur_t < t {
            let r_sl = &tmp[cur_t * w..(cur_t + 1) * w];
            for x in 0..w {
                col_sum[x] -= r_sl[x] as f64;
            }
            cur_t += 1;
        }
        let inv = 1.0f64 / (b - t) as f64;
        let dst = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            dst[x] = (col_sum[x] * inv) as f32;
        }
    }
    out
}

pub fn blur_box_u8(src: &GrayImage, kw: usize, kh: usize) -> GrayImage {
    let f: Vec<f32> = src.data.iter().map(|&v| v as f32).collect();
    let bf = blur_box_f32(&f, src.w, src.h, kw, kh);
    GrayImage {
        w: src.w,
        h: src.h,
        data: bf.into_iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect(),
    }
}

fn order_quad_pts(mut p: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut l = [p[0], p[1]];
    l.sort_by(|a, b| a[1].total_cmp(&b[1]));
    let mut r = [p[2], p[3]];
    r.sort_by(|a, b| a[1].total_cmp(&b[1]));
    [l[0], r[0], r[1], l[1]]
}

fn rdp_open(pts: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let a = pts[0];
    let b = *pts.last().unwrap();
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    let mut max_d = -1.0f32;
    let mut max_i = 0usize;
    for (i, &p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = if len < 1e-6 {
            (p[0] - a[0]).hypot(p[1] - a[1])
        } else {
            ((dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]).abs()) / len
        };
        if d > max_d {
            max_d = d;
            max_i = i;
        }
    }
    if max_d > eps {
        let mut left = rdp_open(&pts[..=max_i], eps);
        let right = rdp_open(&pts[max_i..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![a, b]
    }
}

fn approx_poly_closed(hull: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    if hull.len() <= 3 {
        return hull.to_vec();
    }
    let mut i0 = 0usize;
    let mut i1 = 1usize;
    let mut best_d2 = -1.0f32;
    for i in 0..hull.len() {
        for j in (i + 1)..hull.len() {
            let d2 = (hull[i][0] - hull[j][0]).powi(2) + (hull[i][1] - hull[j][1]).powi(2);
            if d2 > best_d2 {
                best_d2 = d2;
                i0 = i;
                i1 = j;
            }
        }
    }
    let mut chain1 = Vec::new();
    let mut k = i0;
    loop {
        chain1.push(hull[k]);
        if k == i1 {
            break;
        }
        k = (k + 1) % hull.len();
    }
    let mut chain2 = Vec::new();
    let mut m = i1;
    loop {
        chain2.push(hull[m]);
        if m == i0 {
            break;
        }
        m = (m + 1) % hull.len();
    }
    let mut r1 = rdp_open(&chain1, eps);
    let mut r2 = rdp_open(&chain2, eps);
    r1.pop();
    r2.pop();
    r1.extend(r2);
    r1
}

/// Smartphone angled dark-desk document perspective rectification.
pub fn detect_paper_homography(rgb: &RgbImage) -> Option<(RgbImage, [f64; 9])> {
    let h = rgb.h;
    let w = rgb.w;
    if h < 320 || w < 320 {
        return None;
    }
    let g = rgb.to_gray();
    let f = (400.0f32 / (h.max(w) as f32)).min(1.0);
    let sw = ((w as f32 * f).round() as usize).max(32);
    let sh = ((h as f32 * f).round() as usize).max(32);
    let gs = resize_area_u8(&g, sw, sh);
    let cy0 = sh / 5;
    let cy1 = sh - sh / 5;
    let cx0 = sw / 5;
    let cx1 = sw - sw / 5;
    if cy1 <= cy0 || cx1 <= cx0 || (cy1 - cy0) * (cx1 - cx0) < 64 {
        return None;
    }
    let mut core_f = Vec::with_capacity((cy1 - cy0) * (cx1 - cx0));
    for y in cy0..cy1 {
        for x in cx0..cx1 {
            core_f.push(gs.data[y * sw + x] as f32);
        }
    }
    let paper_v = quantile_f32(&core_f, 0.78);
    if paper_v < 145.0 {
        return None;
    }
    let bd = ((0.025 * sw.min(sh) as f32).round() as usize).max(3);
    let top_b = gs.crop_rect(0, 0, sw, bd);
    let bot_b = gs.crop_rect(0, sh - bd, sw, sh);
    let lft_b = gs.crop_rect(0, 0, bd, sh);
    let rgt_b = gs.crop_rect(sw - bd, 0, sw, sh);
    let dark_meds: Vec<f32> = [&top_b, &bot_b, &lft_b, &rgt_b]
        .iter()
        .map(|b_s| median_u8(&b_s.data))
        .filter(|&m| m < paper_v - 58.0)
        .collect();
    if dark_meds.len() < 3 {
        return None;
    }
    let b_med = median_f32(&dark_meds);
    let thr = (b_med + 0.35 * (paper_v - b_med)).min(paper_v - 55.0).max(58.0);
    let blurred = gaussian_blur_u8_sigma(&gs.data, sw, sh, 1.1);
    let mask0: Vec<u8> = blurred.into_iter().map(|v| if (v as f32) >= thr { 255 } else { 0 }).collect();
    let mask = morph_close_bin(&mask0, sw, sh, 9, 9);
    let (n_cc, lab, st) = connected_components_8(&mask, sw, sh);
    if n_cc <= 1 {
        return None;
    }
    let mut best_k = 1usize;
    for k in 2..n_cc {
        if st[k][4] > st[best_k][4] {
            best_k = k;
        }
    }
    let area_r = st[best_k][4] as f32 / (sw * sh) as f32;
    if !(0.22..=0.96).contains(&area_r) {
        return None;
    }
    let mut bnd_pts = Vec::new();
    for y in 0..sh {
        for x in 0..sw {
            if lab[y * sw + x] == best_k as i32 {
                let is_edge = x == 0
                    || y == 0
                    || x + 1 == sw
                    || y + 1 == sh
                    || lab[y * sw + x - 1] != best_k as i32
                    || lab[y * sw + x + 1] != best_k as i32
                    || lab[(y - 1) * sw + x] != best_k as i32
                    || lab[(y + 1) * sw + x] != best_k as i32;
                if is_edge {
                    bnd_pts.push([x as f32, y as f32]);
                }
            }
        }
    }
    let hull = convex_hull_2d(&bnd_pts);
    if hull.len() < 4 {
        return None;
    }
    let mut peri = 0.0f32;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        peri += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    let mut quad_opt: Option<[[f32; 2]; 4]> = None;
    for eps_f in [0.015f32, 0.025, 0.04, 0.06] {
        let ap = approx_poly_closed(&hull, eps_f * peri);
        if ap.len() == 4 {
            quad_opt = Some([
                [ap[0][0] / f, ap[0][1] / f],
                [ap[1][0] / f, ap[1][1] / f],
                [ap[2][0] / f, ap[2][1] / f],
                [ap[3][0] / f, ap[3][1] / f],
            ]);
            break;
        }
    }
    let quad = order_quad_pts(quad_opt?);
    let w_top = (quad[1][0] - quad[0][0]).hypot(quad[1][1] - quad[0][1]);
    let w_bot = (quad[2][0] - quad[3][0]).hypot(quad[2][1] - quad[3][1]);
    let h_lft = (quad[3][0] - quad[0][0]).hypot(quad[3][1] - quad[0][1]);
    let h_rgt = (quad[2][0] - quad[1][0]).hypot(quad[2][1] - quad[1][1]);
    let ow = w_top.max(w_bot).round() as usize;
    let oh = h_lft.max(h_rgt).round() as usize;
    if ow < 160 || oh < 160 {
        return None;
    }
    let keystone = (w_top - w_bot).abs() / w_top.max(w_bot).max(1.0)
        + (h_lft - h_rgt).abs() / h_lft.max(h_rgt).max(1.0);
    if keystone < 0.025 && area_r > 0.88 {
        return None;
    }
    let dst = [
        [0.0, 0.0],
        [(ow - 1) as f32, 0.0],
        [(ow - 1) as f32, (oh - 1) as f32],
        [0.0, (oh - 1) as f32],
    ];
    let m_fwd = get_perspective_transform(quad, dst)?;
    let m_inv = get_perspective_transform(dst, quad)?;
    let warped = warp_perspective_bilinear_replicate_rgb(rgb, &m_fwd, ow, oh);
    Some((warped, m_inv))
}

/// Page-level adaptive degradation cleanup:
/// (1) 1-bit bilevel FAX 1px scanline dropout bridge,
/// (2) Bimodal duplex bleed-through ghost suppression,
/// (3) Severe illumination shadow gradient flattening.
pub fn preprocess_page_gray(g: &GrayImage, rgb_opt: Option<&RgbImage>) -> GrayImage {
    let h = g.h;
    let w = g.w;
    if h < 64 || w < 64 {
        return g.clone();
    }
    let n_px = w * h;

    // (1) 1-bit Bilevel FAX scanline 1px dropout bridge
    let non_bg_cnt = g.data.iter().filter(|&&v| v < 238).count();
    let mid_cnt = if non_bg_cnt > 0 {
        g.data.iter().filter(|&&v| v > 24 && v < 231).count()
    } else {
        0
    };
    if non_bg_cnt > 0
        && (mid_cnt as f32 / n_px as f32) <= 0.015
        && (mid_cnt as f32 / non_bg_cnt as f32) <= 0.12
    {
        let dark_cnt = g.data.iter().filter(|&&v| v <= 128).count();
        let dark_frac = dark_cnt as f32 / n_px as f32;
        if (0.002..=0.25).contains(&dark_frac) {
            let mut b: Vec<bool> = g.data.iter().map(|&v| v <= 128).collect();
            let b0 = b.clone();
            let mut changed = false;
            for y in 1..(h - 1) {
                for x in 0..w {
                    let i = y * w + x;
                    if !b0[i] && b0[i - w] && b0[i + w] {
                        b[i] = true;
                        changed = true;
                    }
                }
            }
            for y in 0..h {
                for x in 1..(w - 1) {
                    let i = y * w + x;
                    if !b0[i] && b0[i - 1] && b0[i + 1] {
                        b[i] = true;
                        changed = true;
                    }
                }
            }
            if changed {
                return GrayImage {
                    w,
                    h,
                    data: b.into_iter().map(|on| if on { 0 } else { 255 }).collect(),
                };
            }
        }
        return g.clone();
    }

    let mut out = g.clone();

    // (3) Strong one-sided illumination shadow envelope normalization
    let f_env = (320.0f32 / (h.max(w) as f32)).min(0.25);
    let ew = ((w as f32 * f_env).round() as usize).max(16);
    let eh = ((h as f32 * f_env).round() as usize).max(16);
    let gs = resize_area_u8(&out, ew, eh);
    let env_cl = morph_close_u8_rect(&gs.data, ew, eh, 9, 9);
    let env_s = GrayImage {
        w: ew,
        h: eh,
        data: gaussian_blur_u8_sigma(&env_cl, ew, eh, 2.5),
    };
    let ey0 = eh / 8;
    let ey1 = eh - eh / 8;
    let ex0 = ew / 8;
    let ex1 = ew - ew / 8;
    if ey1 > ey0 && ex1 > ex0 && (ey1 - ey0) * (ex1 - ex0) >= 32 {
        let mut core_e = Vec::with_capacity((ey1 - ey0) * (ex1 - ex0));
        for y in ey0..ey1 {
            for x in ex0..ex1 {
                core_e.push(env_s.data[y * ew + x] as f32);
            }
        }
        let p10 = quantile_f32(&core_e, 0.10);
        let p90 = quantile_f32(&core_e, 0.90);
        if p90 >= 208.0 && (45.0..=136.0).contains(&p10) && (p90 - p10) >= 75.0 {
            let mid_env = core_e
                .iter()
                .filter(|&&v| v > p10 + 22.0 && v < p90 - 22.0)
                .count() as f32
                / core_e.len().max(1) as f32;
            let mut dark_sat_ok = true;
            if let Some(rgb) = rgb_opt.filter(|r| r.w == w && r.h == h) {
                let cs_e = resize_area_rgb(rgb, ew, eh);
                let mut dark_sat_sum = 0.0f32;
                let mut dark_cnt = 0usize;
                for y in ey0..ey1 {
                    for x in ex0..ex1 {
                        if env_s.data[y * ew + x] as f32 <= p10 + 16.0 {
                            let idx = (y * ew + x) * 3;
                            let r = cs_e.data[idx] as f32;
                            let gv = cs_e.data[idx + 1] as f32;
                            let b = cs_e.data[idx + 2] as f32;
                            dark_sat_sum += r.max(gv).max(b) - r.min(gv).min(b);
                            dark_cnt += 1;
                        }
                    }
                }
                if dark_cnt > 0 && (dark_sat_sum / dark_cnt as f32) >= 30.0 {
                    dark_sat_ok = false;
                }
            }
            if mid_env >= 0.20 && dark_sat_ok {
                let bg_full = resize_bilinear_u8(&env_s, w, h);
                for (p, &b_v) in out.data.iter_mut().zip(bg_full.data.iter()) {
                    *p = ((*p as f32) * 246.0 / (b_v as f32).max(45.0)).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    // (2) Bimodal duplex bleed-through ghost suppression (pre-gated on downscaled gs + 3x3 min peak OD)
    let mid_ghost_cnt = gs
        .data
        .iter()
        .zip(env_s.data.iter())
        .filter(|(&gv, &ev)| {
            let od_p = (ev as f32 - gv as f32) / (ev as f32).max(60.0);
            (0.09..=0.30).contains(&od_p)
        })
        .count();
    let mut has_mid_ghost = (mid_ghost_cnt as f32 / (ew * eh).max(1) as f32) >= 0.0045;
    let mut paper_ok = false;
    if has_mid_ghost {
        let mut hist = [0u32; 256];
        for &v in &out.data {
            hist[v as usize] += 1;
        }
        let target82 = ((0.82 * out.data.len() as f64) as usize).min(out.data.len().saturating_sub(1));
        let mut acc = 0usize;
        let mut p82 = 0u8;
        for (bin, &cnt) in hist.iter().enumerate() {
            acc += cnt as usize;
            if acc > target82 {
                p82 = bin as u8;
                break;
            }
        }
        paper_ok = (p82 as f32) >= 215.0;
        if paper_ok {
            let hw = (w + 1) / 2;
            let hh = (h + 1) / 2;
            let mut half = vec![255u8; hw * hh];
            for hy in 0..hh {
                let sy = (hy * 2).min(h - 1);
                for hx in 0..hw {
                    let sx = (hx * 2).min(w - 1);
                    half[hy * hw + hx] = out.data[sy * w + sx];
                }
            }
            let mut half_er = half.clone();
            for hy in 0..hh {
                let y0 = hy.saturating_sub(1);
                let y1 = (hy + 1).min(hh - 1);
                for hx in 0..hw {
                    let x0 = hx.saturating_sub(1);
                    let x1 = (hx + 1).min(hw - 1);
                    let mut mn = 255u8;
                    for yy in y0..=y1 {
                        for xx in x0..=x1 {
                            mn = mn.min(half[yy * hw + xx]);
                        }
                    }
                    half_er[hy * hw + hx] = mn;
                }
            }
            let gs_pk_pre = resize_area_u8(&GrayImage { w: hw, h: hh, data: half_er }, ew, eh);
            let pk_mid_cnt = gs_pk_pre
                .data
                .iter()
                .zip(env_s.data.iter())
                .filter(|(&gv, &ev)| {
                    let od_pk = (ev as f32 - gv as f32) / (ev as f32).max(60.0);
                    (0.10..=0.31).contains(&od_pk)
                })
                .count();
            has_mid_ghost = (pk_mid_cnt as f32 / (ew * eh).max(1) as f32) >= 0.0020;
        }
    }
    if has_mid_ghost && paper_ok {
        let f_b = (1200.0f32 / (h.max(w) as f32)).min(1.0);
        let bw_s = ((w as f32 * f_b).round() as usize).max(32);
        let bh_s = ((h as f32 * f_b).round() as usize).max(32);
        let gb = if f_b < 1.0 { resize_area_u8(&out, bw_s, bh_s) } else { out.clone() };
        let gb_pk = if f_b < 0.85 {
            let mut er2 = out.data.clone();
            for y in 0..h.saturating_sub(1) {
                let r0 = y * w;
                let r1 = (y + 1) * w;
                for x in 0..w.saturating_sub(1) {
                    er2[r0 + x] = out.data[r0 + x]
                        .min(out.data[r0 + x + 1])
                        .min(out.data[r1 + x])
                        .min(out.data[r1 + x + 1]);
                }
            }
            resize_area_u8(&GrayImage { w, h, data: er2 }, bw_s, bh_s)
        } else {
            gb.clone()
        };
        let bg_cl = morph_close_u8_rect(&gb.data, bw_s, bh_s, 11, 11);
        let bg_loc_u8 = gaussian_blur_u8_sigma(&bg_cl, bw_s, bh_s, 3.0);
        let od: Vec<f32> = gb
            .data
            .iter()
            .zip(bg_loc_u8.iter())
            .map(|(&v, &b)| (b as f32 - v as f32) / (b as f32).max(60.0))
            .collect();
        let od_pk: Vec<f32> = gb_pk
            .data
            .iter()
            .zip(bg_loc_u8.iter())
            .map(|(&v, &b)| (b as f32 - v as f32) / (b as f32).max(60.0))
            .collect();
        let fg_all: Vec<u8> = od.iter().map(|&d| if d >= 0.11 { 255 } else { 0 }).collect();
        let (n_cc, _, st_cc) = connected_components_8(&fg_all, bw_s, bh_s);
        if n_cc >= 25 {
            let mut peaks = Vec::new();
            for k in 1..n_cc.min(1500) {
                let [x_c, y_c, w_c, h_c, ar_c] = st_cc[k];
                if (6..=2500).contains(&ar_c) && (3..=160).contains(&w_c) && (3..=160).contains(&h_c) {
                    let mut pk = 0.0f32;
                    for yy in (y_c as usize)..((y_c + h_c) as usize).min(bh_s) {
                        for xx in (x_c as usize)..((x_c + w_c) as usize).min(bw_s) {
                            pk = pk.max(od_pk[yy * bw_s + xx]);
                        }
                    }
                    peaks.push(pk);
                }
            }
            if peaks.len() >= 24 {
                let n_ghost = peaks.iter().filter(|&&d| (0.12..=0.28).contains(&d)).count();
                let n_mid = peaks.iter().filter(|&&d| d > 0.29 && d < 0.47).count();
                let n_front = peaks.iter().filter(|&&d| d >= 0.50).count();
                if n_front >= 10 && n_ghost >= 12 && n_mid <= ((0.10 * (n_front + n_ghost) as f32) as usize).max(2) {
                    let bg_loc_im = GrayImage {
                        w: bw_s,
                        h: bh_s,
                        data: bg_loc_u8,
                    };
                    let bg_f = if f_b < 1.0 {
                        resize_bilinear_u8(&bg_loc_im, w, h)
                    } else {
                        bg_loc_im
                    };
                    let mut keep_core = vec![0u8; n_px];
                    let has_rgb = rgb_opt.map_or(false, |r| r.w == w && r.h == h);
                    for i in 0..n_px {
                        let bf = bg_f.data[i] as f32;
                        let odf = (bf - out.data[i] as f32) / bf.max(60.0);
                        let yy = i / w;
                        let xx = i % w;
                        let mut mn3 = out.data[i];
                        let mut mx3 = out.data[i];
                        for ny in yy.saturating_sub(1)..=(yy + 1).min(h - 1) {
                            let row_o = ny * w;
                            for nx in xx.saturating_sub(1)..=(xx + 1).min(w - 1) {
                                let v = out.data[row_o + nx];
                                mn3 = mn3.min(v);
                                mx3 = mx3.max(v);
                            }
                        }
                        let mut kc = odf >= 0.34 || (odf >= 0.13 && mx3.saturating_sub(mn3) >= 42);
                        if !kc && has_rgb {
                            let rgb = rgb_opt.unwrap();
                            let px = &rgb.data[i * 3..i * 3 + 3];
                            let sat = px[0].max(px[1]).max(px[2]) as i16 - px[0].min(px[1]).min(px[2]) as i16;
                            if sat >= 32 {
                                kc = true;
                            }
                        }
                        if kc {
                            keep_core[i] = 255;
                        }
                    }
                    let halo = dilate_rect_bin(&keep_core, w, h, 9, 9);
                    for i in 0..n_px {
                        if halo[i] == 0 {
                            let bf = bg_f.data[i] as f32;
                            let odf = (bf - out.data[i] as f32) / bf.max(60.0);
                            if odf > 0.04 && odf < 0.31 {
                                out.data[i] = bg_f.data[i];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn adaptive_dense_and_aspect_limits(g: &GrayImage, base_det_limit: usize, base_tf_long: usize) -> (usize, usize) {
    let h = g.h;
    let w = g.w;
    let mut det_lim = base_det_limit;
    let mut tf_lim = base_tf_long;
    let m_max = h.max(w);
    let m_min = h.min(w).max(1);
    let asp = m_max as f32 / m_min as f32;

    if asp >= 2.15 {
        det_lim = det_lim.max(((base_det_limit as f32 * (asp * 0.78).sqrt()).round() as usize).min(4480));
        tf_lim = tf_lim.max(((base_tf_long as f32 * (asp * 0.75).sqrt()).round() as usize).min(3200));
    }
    if asp >= 1.65 && m_min >= 680 {
        let short_keep = m_min.min(1344);
        det_lim = det_lim.max(((short_keep as f32 * asp).round() as usize).min(4160));
        tf_lim = tf_lim.max(((m_min.min(1120) as f32 * asp).round() as usize).min(2880));
    } else if w > h && w >= 2200 {
        det_lim = det_lim.max(w.min(1920));
    }
    if det_lim < 1792 && m_max >= 1150 {
        let s = (1280.0f32 / m_max as f32).min(1.0);
        let gs = if s < 1.0 {
            resize_area_u8(g, ((w as f32 * s).round() as usize).max(16), ((h as f32 * s).round() as usize).max(16))
        } else {
            g.clone()
        };
        let hs = gs.h;
        let ws = gs.w;
        let thr = otsu_threshold(&gs.data);
        let b: Vec<u8> = gs.data.iter().map(|&v| if v <= thr { 255 } else { 0 }).collect();
        let n_on = b.iter().filter(|&&v| v > 0).count();
        let mut speck = 0usize;
        if n_on > 0 {
            for y in 0..hs {
                for x in 0..ws {
                    if b[y * ws + x] == 0 {
                        continue;
                    }
                    let mut nb = 0u8;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let ny = y as i32 + dy;
                            let nx = x as i32 + dx;
                            if ny >= 0 && ny < hs as i32 && nx >= 0 && nx < ws as i32 && b[ny as usize * ws + nx as usize] > 0 {
                                nb += 1;
                            }
                        }
                    }
                    if nb <= 2 {
                        speck += 1;
                    }
                }
            }
        }
        let noise = if n_on > 0 { speck as f32 / n_on as f32 } else { 0.0 };
        if noise < 0.08 {
            let (n_cc, _, st) = connected_components_8(&b, ws, hs);
            if n_cc > 45 {
                let mut ok_pts: Vec<(f32, f32, bool, f32)> = Vec::new();
                let mut band_pts: Vec<(f32, bool, f32, f32, bool)> = Vec::new();
                for k in 1..n_cc {
                    let [x0, y0, cw_i, ch_i, ar] = st[k];
                    let cw = cw_i as f32;
                    let ch = ch_i as f32;
                    let big = cw.max(ch);
                    let thin = cw.min(ch);
                    if (2.5..=60.0).contains(&big) && ar >= 4 && big <= 6.0 * thin + 4.0 {
                        let cx = x0 as f32 + 0.5 * cw;
                        let cy = y0 as f32 + 0.5 * ch;
                        let sm_t = big < 7.0 || (ch <= 6.5 && cw <= 22.0 && cw >= 1.35 * ch);
                        let sm_b = big < 7.5 || (ch <= 7.0 && cw <= 24.0 && cw >= 1.30 * ch);
                        let non_rule = cw <= 3.5 * ch.max(1.0);
                        ok_pts.push((cx, cy, sm_t, big));
                        band_pts.push((cy, sm_b, big, ch, non_rule));
                    }
                }
                let n_ok = ok_pts.len();
                if n_ok >= 45 {
                    for bi in 0..6usize {
                        let by0 = bi as f32 * hs as f32 / 6.0;
                        let by1 = (bi + 1) as f32 * hs as f32 / 6.0;
                        let mut b_bigs = Vec::new();
                        let mut b_chs = Vec::new();
                        let mut b_smc = 0usize;
                        for &(cy, sm_b, big, ch, non_rule) in &band_pts {
                            if cy >= by0 && cy < by1 {
                                b_bigs.push(big);
                                if sm_b {
                                    b_smc += 1;
                                }
                                if non_rule {
                                    b_chs.push(ch);
                                }
                            }
                        }
                        if b_bigs.len() >= 22
                            && (b_smc as f32 / b_bigs.len() as f32) >= 0.55
                            && median_f32(&b_bigs) <= 6.8
                        {
                            let p85_h = if b_chs.len() >= 10 { quantile_f32(&b_chs, 0.85) } else { 8.0 };
                            if p85_h <= 10.5 {
                                let cap_lim = if p85_h <= 7.5 { 1920 } else { 1664 };
                                det_lim = det_lim.max(m_max.max(1600).min(cap_lim));
                                break;
                            }
                        }
                    }
                }
                if n_ok >= 180 {
                    let glob_sm = ok_pts.iter().filter(|p| p.2).count() as f32 / n_ok as f32;
                    let all_bigs: Vec<f32> = ok_pts.iter().map(|p| p.3).collect();
                    let med_big = median_f32(&all_bigs);
                    let (ny, nx) = if hs >= ws { (3usize, 2usize) } else { (2usize, 3usize) };
                    let mut dense_tiles = 0usize;
                    let mut single_quad_4in1 = false;
                    for ty in 0..ny {
                        let y0 = ty as f32 * hs as f32 / ny as f32;
                        let y1 = (ty + 1) as f32 * hs as f32 / ny as f32;
                        for tx in 0..nx {
                            let x0 = tx as f32 * ws as f32 / nx as f32;
                            let x1 = (tx + 1) as f32 * ws as f32 / nx as f32;
                            let mut tile_bigs = Vec::new();
                            let mut smc = 0usize;
                            for &(cx, cy, sm_t, big) in &ok_pts {
                                if cx >= x0 && cx < x1 && cy >= y0 && cy < y1 {
                                    tile_bigs.push(big);
                                    if sm_t {
                                        smc += 1;
                                    }
                                }
                            }
                            if tile_bigs.len() >= 100 && (smc as f32 / tile_bigs.len() as f32) >= 0.48 {
                                dense_tiles += 1;
                                if tile_bigs.len() >= 180 && median_f32(&tile_bigs) <= 7.5 {
                                    single_quad_4in1 = true;
                                }
                            }
                        }
                    }
                    if (med_big <= 9.5 && (dense_tiles >= 2 || n_ok >= 950))
                        || single_quad_4in1
                        || (n_ok >= 1100 && glob_sm >= 0.45)
                    {
                        if n_ok >= 950 || single_quad_4in1 {
                            det_lim = det_lim.max(m_max.max(1600).min(1920));
                            tf_lim = tf_lim.max(m_max.max(1280).min(1440));
                        } else {
                            det_lim = det_lim.max(m_max.min(1600));
                        }
                    }
                }
            }
        }
    }
    (det_lim, tf_lim)
}

#[allow(dead_code)]
pub struct ActiveView {
    pub is_active: bool,
    pub persp_rgb: RgbImage,
    pub persp_g: GrayImage,
    pub work_rgb: RgbImage,
    pub work_g: GrayImage,
    pub rx0: f32,
    pub ry0: f32,
    pub rx1: usize,
    pub ry1: usize,
    pub rw: usize,
    pub rh: usize,
    pub sx: f32,
    pub sy: f32,
    pub ys_scale: f32,
    pub up_s: f32,
    pub det_limit: usize,
    pub tf_long: usize,
    pub orig_w: usize,
    pub orig_h: usize,
    pub h_inv: Option<[f64; 9]>,
}

impl ActiveView {
    #[inline]
    fn apply_h_inv(pt: [f32; 2], h_inv: &[f64; 9]) -> [f32; 2] {
        let xf = pt[0] as f64;
        let yf = pt[1] as f64;
        let denom = (h_inv[6] * xf + h_inv[7] * yf + h_inv[8]).max(1e-9);
        let ox = (h_inv[0] * xf + h_inv[1] * yf + h_inv[2]) / denom;
        let oy = (h_inv[3] * xf + h_inv[4] * yf + h_inv[5]) / denom;
        [ox as f32, oy as f32]
    }

    pub fn map_quad_to_persp(&self, q: &[[f32; 2]; 4]) -> [[f32; 2]; 4] {
        let mut out = [[0.0f32; 2]; 4];
        for (i, &[x, y]) in q.iter().enumerate() {
            let ox = self.rx0 + x * self.sx;
            let oy = self.ry0 + y * self.sy;
            out[i] = [(ox * 10.0).round() / 10.0, (oy * 10.0).round() / 10.0];
        }
        out
    }

    pub fn map_quad_persp_to_orig(&self, q: &[[f32; 2]; 4]) -> [[f32; 2]; 4] {
        let Some(ref h_inv) = self.h_inv else {
            return [
                [(q[0][0] * 10.0).round() / 10.0, (q[0][1] * 10.0).round() / 10.0],
                [(q[1][0] * 10.0).round() / 10.0, (q[1][1] * 10.0).round() / 10.0],
                [(q[2][0] * 10.0).round() / 10.0, (q[2][1] * 10.0).round() / 10.0],
                [(q[3][0] * 10.0).round() / 10.0, (q[3][1] * 10.0).round() / 10.0],
            ];
        };
        let mut out = [[0.0f32; 2]; 4];
        for (i, &pt) in q.iter().enumerate() {
            let [ox, oy] = Self::apply_h_inv(pt, h_inv);
            out[i] = [(ox * 10.0).round() / 10.0, (oy * 10.0).round() / 10.0];
        }
        out
    }

    pub fn map_quad(&self, q: &[[f32; 2]; 4]) -> [[f32; 2]; 4] {
        if !self.is_active {
            return [
                [(q[0][0] * 10.0).round() / 10.0, (q[0][1] * 10.0).round() / 10.0],
                [(q[1][0] * 10.0).round() / 10.0, (q[1][1] * 10.0).round() / 10.0],
                [(q[2][0] * 10.0).round() / 10.0, (q[2][1] * 10.0).round() / 10.0],
                [(q[3][0] * 10.0).round() / 10.0, (q[3][1] * 10.0).round() / 10.0],
            ];
        }
        let mut out = [[0.0f32; 2]; 4];
        for (i, &[x, y]) in q.iter().enumerate() {
            let mut pt = [self.rx0 + x * self.sx, self.ry0 + y * self.sy];
            if let Some(ref h_inv) = self.h_inv {
                pt = Self::apply_h_inv(pt, h_inv);
            }
            out[i] = [(pt[0] * 10.0).round() / 10.0, (pt[1] * 10.0).round() / 10.0];
        }
        out
    }

    pub fn map_box_persp_to_orig(&self, box_px: [i32; 4]) -> [i32; 4] {
        let Some(ref h_inv) = self.h_inv else {
            return box_px;
        };
        let corners = [
            [box_px[0] as f32, box_px[1] as f32],
            [box_px[2] as f32, box_px[1] as f32],
            [box_px[2] as f32, box_px[3] as f32],
            [box_px[0] as f32, box_px[3] as f32],
        ];
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for pt in corners {
            let [ox, oy] = Self::apply_h_inv(pt, h_inv);
            min_x = min_x.min(ox);
            min_y = min_y.min(oy);
            max_x = max_x.max(ox);
            max_y = max_y.max(oy);
        }
        [
            (min_x.round() as i32).max(0),
            (min_y.round() as i32).max(0),
            (max_x.round() as i32).min(self.orig_w as i32),
            (max_y.round() as i32).min(self.orig_h as i32),
        ]
    }
}

pub fn prepare_active_view(rgb_orig: &RgbImage, pol: &str, base_det_limit: usize, base_tf_long: usize) -> ActiveView {
    let h0 = rgb_orig.h;
    let w0 = rgb_orig.w;
    if h0 < 48 || w0 < 48 {
        let g0 = ocr_to_gray(rgb_orig, pol);
        return ActiveView {
            is_active: false,
            persp_rgb: rgb_orig.clone(),
            persp_g: g0.clone(),
            work_rgb: rgb_orig.clone(),
            work_g: g0,
            rx0: 0.0,
            ry0: 0.0,
            rx1: w0,
            ry1: h0,
            rw: w0,
            rh: h0,
            sx: 1.0,
            sy: 1.0,
            ys_scale: 1.0,
            up_s: 1.0,
            det_limit: base_det_limit,
            tf_long: base_tf_long,
            orig_w: w0,
            orig_h: h0,
            h_inv: None,
        };
    }

    let (persp_rgb, h_inv) = match detect_paper_homography(rgb_orig) {
        Some((warped, minv)) => (warped, Some(minv)),
        None => (rgb_orig.clone(), None),
    };
    let hp = persp_rgb.h;
    let wp = persp_rgb.w;
    let mut pre_sx = 1.0f32;
    let mut pre_sy = 1.0f32;
    let mut pre_down = false;
    let src_rgb = if hp.max(wp) > 2600 && (hp.max(wp) as f32 / (hp.min(wp).max(1) as f32)) < 1.65 {
        let sc_pre = 2400.0f32 / (hp.max(wp) as f32);
        let nw_p = ((wp as f32 * sc_pre).round() as usize).max(48);
        let nh_p = ((hp as f32 * sc_pre).round() as usize).max(48);
        pre_sx = wp as f32 / nw_p as f32;
        pre_sy = hp as f32 / nh_p as f32;
        pre_down = true;
        resize_area_rgb(&persp_rgb, nw_p, nh_p)
    } else {
        persp_rgb.clone()
    };
    let g_raw = ocr_to_gray(&src_rgb, pol);
    let persp_g = preprocess_page_gray(&g_raw, Some(&src_rgb));
    let h = persp_g.h;
    let w = persp_g.w;

    let f = (640.0f32 / h.max(w) as f32).min(1.0);
    let sw = ((w as f32 * f).round() as usize).max(1);
    let sh = ((h as f32 * f).round() as usize).max(1);
    let gs = resize_area_u8(&persp_g, sw, sh);
    let mut mn = 255u8;
    let mut mx = 0u8;
    for &v in &gs.data {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    if mx.saturating_sub(mn) < 15 {
        let (det_l, tf_l) = adaptive_dense_and_aspect_limits(&persp_g, base_det_limit, base_tf_long);
        return ActiveView {
            is_active: h_inv.is_some() || pre_down,
            work_rgb: src_rgb,
            work_g: persp_g.clone(),
            persp_rgb,
            persp_g,
            rx0: 0.0,
            ry0: 0.0,
            rx1: w,
            ry1: h,
            rw: w,
            rh: h,
            sx: pre_sx,
            sy: pre_sy,
            ys_scale: 1.0,
            up_s: 1.0,
            det_limit: det_l,
            tf_long: tf_l,
            orig_w: w0,
            orig_h: h0,
            h_inv,
        };
    }

    let gb = blur_box_u8(&gs, 3, 3);
    let mut b = adaptive_threshold_mean_inv(&gb, 25, 15);
    let b0_cl = morph_close_bin(&b, sw, sh, 7, 2);
    let (n0_cc, l0_cc, s0_cc) = connected_components_8(&b0_cl, sw, sh);
    let mut skip_crop_probe = false;
    if n0_cc > 1 {
        let mut keep0 = vec![false; n0_cc];
        for k in 1..n0_cc {
            let [_, _, cw, ch, area] = s0_cc[k];
            if area >= 16 && (cw >= 6 || ch >= 6) {
                keep0[k] = true;
            }
        }
        let mut xs0 = Vec::new();
        let mut ys0 = Vec::new();
        for y in 0..sh {
            for x in 0..sw {
                let l = l0_cc[y * sw + x] as usize;
                if l > 0 && keep0[l] {
                    xs0.push(x as f32);
                    ys0.push(y as f32);
                }
            }
        }
        if xs0.len() >= 60 {
            let w0_span = (quantile_f32(&xs0, 0.99) - quantile_f32(&xs0, 0.01)) / f;
            let h0_span = (quantile_f32(&ys0, 0.99) - quantile_f32(&ys0, 0.01)) / f;
            if w0_span * h0_span >= 0.55 * (w * h) as f32 {
                skip_crop_probe = true;
            }
        }
    }

    let (mut rx0, mut ry0, mut rx1, mut ry1) = (0usize, 0usize, w, h);
    let mut cropped = false;
    let mut ar = 1.0f32;
    if !skip_crop_probe {
        let b_fine = adaptive_threshold_mean_inv(&gs, 19, 10);
        let mut f_conn = vec![0u8; sw * sh];
        for y in 0..sh {
            for x in 0..sw {
                if b_fine[y * sw + x] == 0 {
                    continue;
                }
                let mut nb = 0u8;
                for ny in y.saturating_sub(1)..=(y + 1).min(sh - 1) {
                    for nx in x.saturating_sub(1)..=(x + 1).min(sw - 1) {
                        if b_fine[ny * sw + nx] > 0 {
                            nb += 1;
                        }
                    }
                }
                if nb >= 2 {
                    f_conn[y * sw + x] = 255;
                }
            }
        }
        let f_line = morph_close_bin(&f_conn, sw, sh, 9, 1);
        let (nf_cc, lf_cc, sf_cc) = connected_components_8(&f_line, sw, sh);
        if nf_cc > 1 {
            let mut keep_f = vec![false; nf_cc];
            for k in 1..nf_cc {
                let [_, _, cw, ch, area] = sf_cc[k];
                if area >= 12 && cw >= 10 && ch <= 18 {
                    keep_f[k] = true;
                }
            }
            for i in 0..(sw * sh) {
                let l = lf_cc[i] as usize;
                if l > 0 && keep_f[l] {
                    b[i] = 255;
                }
            }
        }
        let cs_s = resize_area_rgb(&src_rgb, sw, sh);
        for (i, px) in cs_s.data.chunks_exact(3).enumerate() {
            let sat = px[0].max(px[1]).max(px[2]) as i16 - px[0].min(px[1]).min(px[2]) as i16;
            if sat >= 32 && gs.data[i] < 235 {
                b[i] = 255;
            }
        }
        let cl_h = morph_close_bin(&b, sw, sh, 7, 2);
        let cl_v = morph_close_bin(&b, sw, sh, 2, 7);
        let b_cl: Vec<u8> = cl_h
            .iter()
            .zip(cl_v.iter())
            .map(|(&a, &c)| if a > 0 || c > 0 { 255 } else { 0 })
            .collect();
        let (n_cc, lab, st) = connected_components_8(&b_cl, sw, sh);
        let mut keep_cc = vec![false; n_cc];
        for i in 1..n_cc {
            let [_, _, cw, ch, area] = st[i];
            if area >= 10 && (cw >= 5 || ch >= 5) {
                keep_cc[i] = true;
            }
        }
        let mut xs_k = Vec::new();
        let mut ys_k = Vec::new();
        for y in 0..sh {
            for x in 0..sw {
                let l = lab[y * sw + x];
                if l > 0 && keep_cc[l as usize] {
                    xs_k.push(x as f32);
                    ys_k.push(y as f32);
                }
            }
        }
        if xs_k.len() >= 20 {
            let pad = (0.025 * h.max(w) as f32).round() as i32;
            let cx0 = ((quantile_f32(&xs_k, 0.002) / f).trunc() as i32 - pad).max(0) as usize;
            let cy0 = ((quantile_f32(&ys_k, 0.002) / f).trunc() as i32 - pad).max(0) as usize;
            let cx1 = ((quantile_f32(&xs_k, 0.998) / f).trunc() as i32 + pad).clamp(0, w as i32) as usize;
            let cy1 = ((quantile_f32(&ys_k, 0.998) / f).trunc() as i32 + pad).clamp(0, h as i32) as usize;
            if cx1 > cx0 && cy1 > cy0 {
                let cw_a = cx1 - cx0;
                let ch_a = cy1 - cy0;
                ar = (cw_a * ch_a) as f32 / (w * h) as f32;
                if ar < 0.50 && cw_a >= 80 && ch_a >= 48 {
                    rx0 = cx0;
                    ry0 = cy0;
                    rx1 = cx1;
                    ry1 = cy1;
                    cropped = true;
                }
            }
        }
    }

    let roi_g = if cropped { persp_g.crop_rect(rx0, ry0, rx1, ry1) } else { persp_g.clone() };
    let roi_rgb = if cropped { src_rgb.crop_rect(rx0, ry0, rx1, ry1) } else { src_rgb.clone() };
    let rw = roi_g.w;
    let rh = roi_g.h;

    let mut up_s = 1.0f32;
    if w.max(h) < 1080 {
        up_s = (1280.0f32 / (rw.max(rh).max(1) as f32)).min(2.25);
    } else if cropped && ar < 0.14 && rw.max(rh) < 640 {
        up_s = (1120.0f32 / (rw.max(rh).max(1) as f32)).min(2.25);
    } else if w.min(h) <= 260 && w.max(h) >= 800 {
        up_s = (360.0f32 / (w.min(h).max(1) as f32)).min(1.75);
    }

    let mut ys_scale = 1.0f32;
    let asp_roi = rw as f32 / (rh as f32).max(1.0);
    if cropped && up_s <= 1.12 && rw > rh && asp_roi >= 2.15 && rw >= 600 {
        let b_roi = adaptive_threshold_mean_inv(&roi_g, 25, 15);
        let lh = morph_open_bin(&b_roi, rw, rh, 21, 1);
        let lv = morph_open_bin(&b_roi, rw, rh, 1, 21);
        let chars_b: Vec<u8> = (0..rw * rh)
            .map(|i| if b_roi[i] > 0 && lh[i] == 0 && lv[i] == 0 { 255 } else { 0 })
            .collect();
        let (nc, _, stc) = connected_components_8(&chars_b, rw, rh);
        let mut chs: Vec<f32> = Vec::new();
        for i in 1..nc {
            let [_, _, cw, ch, area] = stc[i];
            if area >= 8 && (3..=80).contains(&cw) && (3..=80).contains(&ch) {
                chs.push(ch as f32);
            }
        }
        if chs.len() >= 15 {
            let med_h = median_f32(&chs);
            if med_h <= 9.5 || med_h <= 0.0068 * rw as f32 {
                ys_scale = (0.42 * asp_roi).clamp(1.35, 1.75);
            }
        }
    }

    let asp_full = w.max(h) as f32 / (w.min(h).max(1) as f32);
    if up_s <= 1.12 && ys_scale <= 1.05 && asp_full >= 1.65 && w.min(h) < 1450 {
        let b_chk = adaptive_threshold_mean_inv(&roi_g, 25, 15);
        let lh_w = morph_open_bin(&b_chk, rw, rh, 21, 1);
        let lv_w = morph_open_bin(&b_chk, rw, rh, 1, 21);
        let ch_b: Vec<u8> = (0..rw * rh)
            .map(|i| if b_chk[i] > 0 && lh_w[i] == 0 && lv_w[i] == 0 { 255 } else { 0 })
            .collect();
        let (nc_w, _, st_w) = connected_components_8(&ch_b, rw, rh);
        let mut chs_w: Vec<f32> = Vec::new();
        for i in 1..nc_w {
            let [_, _, cw, ch, area] = st_w[i];
            if area >= 6 && (3..=80).contains(&cw) && (3..=80).contains(&ch) {
                chs_w.push(if rw >= rh { ch as f32 } else { cw as f32 });
            }
        }
        if chs_w.len() >= 40 {
            let med_hw = median_f32(&chs_w);
            if med_hw <= 14.5 {
                let t_up = (19.0f32 / med_hw.max(6.0)).clamp(1.30, 2.25);
                up_s = t_up.min(4480.0f32 / (rw.max(rh).max(1) as f32));
            }
        }
    }

    let (work_g, work_rgb) = if up_s > 1.12 {
        let nw_u = ((rw as f32 * up_s).round() as usize).max(32);
        let nh_u = ((rh as f32 * up_s).round() as usize).max(32);
        (resize_bicubic_u8(&roi_g, nw_u, nh_u), resize_bicubic_rgb(&roi_rgb, nw_u, nh_u))
    } else if ys_scale > 1.0 {
        let nh2 = ((rh as f32 * ys_scale).round() as usize).max(32);
        (resize_bicubic_u8(&roi_g, rw, nh2), resize_bicubic_rgb(&roi_rgb, rw, nh2))
    } else {
        (roi_g, roi_rgb)
    };

    let (mut det_limit, mut tf_long) = adaptive_dense_and_aspect_limits(&work_g, base_det_limit, base_tf_long);
    if ys_scale > 1.0 {
        let wh2 = work_g.h as f64;
        let ww2 = work_g.w as f64;
        let max_px_det = (base_det_limit as f64) * (base_det_limit as f64 * 0.72);
        det_limit = det_limit.max(
            ((max_px_det * ww2 / wh2.max(1.0)).sqrt().round() as usize)
                .max(base_det_limit)
                .min(2240),
        );
        if work_g.w.max(work_g.h) >= 2200 {
            det_limit = det_limit.max(work_g.w.max(work_g.h).min(1920));
        }
        let max_px_tf = (base_tf_long as f64) * (base_tf_long as f64 * 0.72);
        tf_long = tf_long.max(
            ((max_px_tf * ww2 / wh2.max(1.0)).sqrt().round() as usize)
                .max(base_tf_long)
                .min(1920),
        );
    }

    let is_active = cropped || up_s > 1.12 || ys_scale > 1.0 || h_inv.is_some() || pre_down;
    let sx = (rw as f32 / work_g.w as f32) * pre_sx;
    let sy = (rh as f32 / work_g.h as f32) * pre_sy;
    ActiveView {
        is_active,
        persp_rgb,
        persp_g,
        work_rgb,
        work_g,
        rx0: rx0 as f32 * pre_sx,
        ry0: ry0 as f32 * pre_sy,
        rx1,
        ry1,
        rw,
        rh,
        sx,
        sy,
        ys_scale: ys_scale * up_s,
        up_s,
        det_limit,
        tf_long,
        orig_w: w0,
        orig_h: h0,
        h_inv,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bin_morph_and_box_blur_exact() {
        let w = 23usize;
        let h = 17usize;
        let mut mask = vec![0u8; w * h];
        let mut fsrc = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = (x * 7 + y * 13) % 11;
                mask[y * w + x] = if v < 4 { 255 } else { 0 };
                fsrc[y * w + x] = ((x * 17 + y * 31) % 251) as f32;
            }
        }
        for &(kw, kh) in &[(1, 1), (5, 1), (1, 5), (5, 3), (7, 5)] {
            let dil = dilate_rect_bin(&mask, w, h, kw, kh);
            let ero = erode_rect_bin(&mask, w, h, kw, kh);
            let blr = blur_box_f32(&fsrc, w, h, kw, kh);
            let rx0 = kw / 2;
            let rx1 = kw.saturating_sub(rx0 + 1);
            let ry0 = kh / 2;
            let ry1 = kh.saturating_sub(ry0 + 1);
            for y in 0..h {
                let t = y.saturating_sub(ry0);
                let b = (y + ry1 + 1).min(h);
                for x in 0..w {
                    let l = x.saturating_sub(rx0);
                    let r = (x + rx1 + 1).min(w);
                    let mut any_on = false;
                    let mut all_on = true;
                    let mut sum = 0.0f64;
                    for yy in t..b {
                        for xx in l..r {
                            let on = mask[yy * w + xx] > 0;
                            any_on |= on;
                            all_on &= on;
                            sum += fsrc[yy * w + xx] as f64;
                        }
                    }
                    assert_eq!(dil[y * w + x], if any_on { 255 } else { 0 });
                    assert_eq!(ero[y * w + x], if all_on { 255 } else { 0 });
                    let exp_b = (sum / ((b - t) * (r - l)) as f64) as f32;
                    assert!((blr[y * w + x] - exp_b).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn test_u8_morph_and_gaussian_exact() {
        let w = 19usize;
        let h = 15usize;
        let mut src = vec![0u8; w * h];
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 29 + y * 43) % 256) as u8;
                src[y * w + x] = v;
                let i = (y * w + x) * 3;
                rgb[i] = v;
                rgb[i + 1] = v.wrapping_mul(3);
                rgb[i + 2] = 255 - v;
            }
        }
        let er = erode_u8_rect(&src, w, h, 5, 3);
        let di = dilate_u8_rect(&src, w, h, 5, 3);
        for y in 0..h {
            let t = y.saturating_sub(1);
            let b = (y + 2).min(h);
            for x in 0..w {
                let l = x.saturating_sub(2);
                let r = (x + 3).min(w);
                let mut mn = 255u8;
                let mut mx = 0u8;
                for yy in t..b {
                    for xx in l..r {
                        mn = mn.min(src[yy * w + xx]);
                        mx = mx.max(src[yy * w + xx]);
                    }
                }
                assert_eq!(er[y * w + x], mn);
                assert_eq!(di[y * w + x], mx);
            }
        }
        let gb = gaussian_blur_u8_sigma(&src, w, h, 1.5);
        assert_eq!(gb.len(), w * h);
        let rgb_im = RgbImage { w, h, data: rgb };
        let gbr = gaussian_blur_rgb_sigma(&rgb_im, 1.5);
        assert_eq!(gbr.data.len(), w * h * 3);
    }

    #[test]
    fn test_resize_area_streaming_consistency() {
        let w = 67usize;
        let h = 49usize;
        let mut g_data = vec![0u8; w * h];
        let mut rgb_data = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 3 + y * 5) % 240) as u8;
                g_data[y * w + x] = v;
                let i = (y * w + x) * 3;
                rgb_data[i] = v;
                rgb_data[i + 1] = 255 - v;
                rgb_data[i + 2] = (v / 2) + 40;
            }
        }
        let g = GrayImage { w, h, data: g_data };
        let rgb = RgbImage { w, h, data: rgb_data };
        for &(dw, dh) in &[(16, 12), (21, 17), (67, 25), (33, 49)] {
            let rg = resize_area_u8(&g, dw, dh);
            let rr = resize_area_rgb(&rgb, dw, dh);
            assert_eq!((rg.w, rg.h, rg.data.len()), (dw, dh, dw * dh));
            assert_eq!((rr.w, rr.h, rr.data.len()), (dw, dh, dw * dh * 3));
        }
        // Uniform image should stay uniform
        let uni = RgbImage { w: 40, h: 30, data: [120u8, 60, 210].repeat(40 * 30) };
        let ur = resize_area_rgb(&uni, 11, 7);
        for px in ur.data.chunks_exact(3) {
            assert_eq!(px, [120, 60, 210]);
        }
    }

    #[test]
    fn test_project_color_crop_u8_preserves_glyph_erases_thin_border() {
        // White background with red leftmost glyph stroke touching x=0..8 AND a 1px thin border on x=w-1.
        let w = 120usize;
        let h = 32usize;
        let mut rgb = RgbImage { w, h, data: vec![250u8; w * h * 3] };
        let set_px = |im: &mut RgbImage, x: usize, y: usize, c: [u8; 3]| {
            let i = (y * im.w + x) * 3;
            im.data[i..i + 3].copy_from_slice(&c);
        };
        // Wide red glyph body starting at x=0 (width 9 > max_vw=4 -> must NOT be erased)
        for y in 4..28 {
            for x in 0..9 {
                set_px(&mut rgb, x, y, [215, 35, 35]);
            }
        }
        // Extra interior red strokes so total crop contrast passes skip_empty
        for y in 6..26 {
            for x in 20..40 {
                if (x + y) % 3 == 0 {
                    set_px(&mut rgb, x, y, [215, 35, 35]);
                }
            }
        }
        // Thin 1px vertical cell border at x=w-1 spanning full height (comp_w=1 <= max_vw -> MUST erase)
        for y in 0..h {
            set_px(&mut rgb, w - 1, y, [40, 40, 40]);
        }
        let g = rgb.to_gray();
        let (proj_opt, _, skip) = project_color_crop_u8(&rgb, &g, "color");
        assert!(!skip);
        let proj = proj_opt.expect("projected image");
        // Leftmost glyph stroke at x=0, y=15 stays dark (< 185), not erased to 248.
        assert!(proj.data[15 * w] < 185, "left glyph erased: {}", proj.data[15 * w]);
        // Thin vertical border at x=w-1 is erased to 248.
        assert_eq!(proj.data[15 * w + (w - 1)], 248);
    }
}
