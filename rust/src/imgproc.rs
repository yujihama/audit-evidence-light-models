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
            // OpenCV RGB2GRAY coefficients: 0.299*R + 0.587*G + 0.114*B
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

    // Horizontal pass into f32 buffer [src.h x dst_w]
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

    let mut tmp = vec![0.0f32; src.h * dst_w];
    for r in 0..src.h {
        let srow = &src.data[r * src.w..(r + 1) * src.w];
        let trow = &mut tmp[r * dst_w..(r + 1) * dst_w];
        for (dx, &(ix0, ix1, wl, wr)) in x_spans.iter().enumerate() {
            if ix1 == ix0 + 1 {
                trow[dx] = srow[ix0] as f32;
            } else {
                let mut acc = srow[ix0] as f32 * wl;
                for x in (ix0 + 1)..(ix1 - 1) {
                    acc += srow[x] as f32;
                }
                acc += srow[ix1 - 1] as f32 * wr;
                trow[dx] = acc * inv_sx;
            }
        }
    }

    let inv_sy = (1.0 / sy) as f32;
    let mut out = vec![0u8; dst_w * dst_h];
    for dy in 0..dst_h {
        let fy0 = dy as f64 * sy;
        let fy1 = (dy + 1) as f64 * sy;
        let iy0 = (fy0.floor() as usize).min(src.h - 1);
        let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, src.h);
        let orow = &mut out[dy * dst_w..(dy + 1) * dst_w];
        if iy1 == iy0 + 1 {
            let trow = &tmp[iy0 * dst_w..(iy0 + 1) * dst_w];
            for dx in 0..dst_w {
                orow[dx] = trow[dx].round().clamp(0.0, 255.0) as u8;
            }
        } else {
            let hl = (iy0 as f64 + 1.0 - fy0).min(fy1 - fy0) as f32;
            let hr = (fy1 - (iy1 as f64 - 1.0)).max(0.0).min(1.0) as f32;
            let mut acc = vec![0.0f32; dst_w];
            let r0 = &tmp[iy0 * dst_w..(iy0 + 1) * dst_w];
            for dx in 0..dst_w {
                acc[dx] = r0[dx] * hl;
            }
            for y in (iy0 + 1)..(iy1 - 1) {
                let ry = &tmp[y * dst_w..(y + 1) * dst_w];
                for dx in 0..dst_w {
                    acc[dx] += ry[dx];
                }
            }
            let rl = &tmp[(iy1 - 1) * dst_w..iy1 * dst_w];
            for dx in 0..dst_w {
                orow[dx] = ((acc[dx] + rl[dx] * hr) * inv_sy).round().clamp(0.0, 255.0) as u8;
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
    let mut tmp = vec![0.0f32; src.h * dst_w * 3];
    for r in 0..src.h {
        let srow = &src.data[r * src.w * 3..(r + 1) * src.w * 3];
        let trow = &mut tmp[r * dst_w * 3..(r + 1) * dst_w * 3];
        for (dx, &(ix0, ix1, wl, wr)) in x_spans.iter().enumerate() {
            if ix1 == ix0 + 1 {
                let b = ix0 * 3;
                trow[dx * 3] = srow[b] as f32 * sx as f32;
                trow[dx * 3 + 1] = srow[b + 1] as f32 * sx as f32;
                trow[dx * 3 + 2] = srow[b + 2] as f32 * sx as f32;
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
                trow[dx * 3] = a0 + srow[bl] as f32 * wr;
                trow[dx * 3 + 1] = a1 + srow[bl + 1] as f32 * wr;
                trow[dx * 3 + 2] = a2 + srow[bl + 2] as f32 * wr;
            }
        }
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for dy in 0..dst_h {
        let fy0 = dy as f64 * sy;
        let fy1 = (dy + 1) as f64 * sy;
        let iy0 = (fy0.floor() as usize).min(src.h - 1);
        let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, src.h);
        let orow = &mut out[dy * dst_w * 3..(dy + 1) * dst_w * 3];
        if iy1 == iy0 + 1 {
            let trow = &tmp[iy0 * dst_w * 3..(iy0 + 1) * dst_w * 3];
            let k = (1.0 / sx) as f32;
            for i in 0..dst_w * 3 {
                orow[i] = (trow[i] * k).round().clamp(0.0, 255.0) as u8;
            }
        } else {
            let hl = (iy0 as f64 + 1.0 - fy0).min(fy1 - fy0) as f32;
            let hr = (fy1 - (iy1 as f64 - 1.0)).max(0.0).min(1.0) as f32;
            let mut acc = vec![0.0f32; dst_w * 3];
            let r0 = &tmp[iy0 * dst_w * 3..(iy0 + 1) * dst_w * 3];
            for i in 0..dst_w * 3 {
                acc[i] = r0[i] * hl;
            }
            for y in (iy0 + 1)..(iy1 - 1) {
                let ry = &tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
                for i in 0..dst_w * 3 {
                    acc[i] += ry[i];
                }
            }
            let rl = &tmp[(iy1 - 1) * dst_w * 3..iy1 * dst_w * 3];
            for i in 0..dst_w * 3 {
                orow[i] = ((acc[i] + rl[i] * hr) * inv_area).round().clamp(0.0, 255.0) as u8;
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

/// Exact port of ocr_pipe.ocr_to_gray(bgr, pol) operating on RGB image.
pub fn ocr_to_gray(rgb: &RgbImage, pol: &str) -> GrayImage {
    let y = rgb.to_gray();
    if pol != "color" {
        return y;
    }
    let sm = resize_area_rgb(rgb, (rgb.w / 8).max(16), (rgb.h / 8).max(16));
    let mut hit = 0usize;
    let total_sm = sm.w * sm.h;
    for px in sm.data.chunks_exact(3) {
        let mx = px[0].max(px[1]).max(px[2]) as i16;
        let mn = px[0].min(px[1]).min(px[2]) as i16;
        let lum = ((4899u32 * px[0] as u32 + 9617u32 * px[1] as u32 + 1868u32 * px[2] as u32 + 8192) >> 14) as i16;
        if mx - mn > 40 && lum < 205 {
            hit += 1;
        }
    }
    if (hit as f64) / (total_sm.max(1) as f64) < 0.003 {
        return y;
    }
    let half = resize_area_rgb(rgb, (rgb.w / 2).max(16), (rgb.h / 2).max(16));
    let bg_s = median_blur_rgb(&half, 15);
    let bg = resize_bilinear_rgb(&bg_s, rgb.w, rgb.h);
    let mut out = y.data.clone();
    let mut any_cond = false;
    for i in 0..out.len() {
        let yi = y.data[i] as i16;
        let br = bg.data[i * 3] as i16;
        let bg_ = bg.data[i * 3 + 1] as i16;
        let bb = bg.data[i * 3 + 2] as i16;
        let by = ((4899i32 * br as i32 + 9617i32 * bg_ as i32 + 1868i32 * bb as i32 + 8192) >> 14) as i16;
        let dy = (yi - by).abs();
        let drgb = (rgb.data[i * 3] as i16 - br)
            .abs()
            .max((rgb.data[i * 3 + 1] as i16 - bg_).abs())
            .max((rgb.data[i * 3 + 2] as i16 - bb).abs());
        if by < 205 && dy <= 28 && drgb >= 75 {
            any_cond = true;
            let extra = drgb - dy * 2 - 30;
            out[i] = if yi > by + 12 {
                (yi + extra).min(255) as u8
            } else {
                (yi - extra).max(0) as u8
            };
        }
    }
    if !any_cond {
        return y;
    }
    GrayImage { w: rgb.w, h: rgb.h, data: out }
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
    let mut pk = 0usize;
    let mut best_h = -1.0f32;
    for i in 0..32 {
        let s = (if i > 0 { 0.25 * hist[i - 1] } else { 0.0 })
            + 0.5 * hist[i]
            + (if i + 1 < 32 { 0.25 * hist[i + 1] } else { 0.0 });
        if s > best_h {
            best_h = s;
            pk = i;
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

/// Rotating-calipers minimum area bounding rectangle matching cv2.minAreaRect.
/// Returns `(cx, cy, w, h, angle_deg)`.
pub fn min_area_rect(pts: &[[f32; 2]]) -> (f32, f32, f32, f32, f32) {
    if pts.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
    if p.len() == 1 {
        return (p[0][0], p[0][1], 0.0, 0.0, 0.0);
    }
    if p.len() == 2 {
        let dx = p[1][0] - p[0][0];
        let dy = p[1][1] - p[0][1];
        return (
            0.5 * (p[0][0] + p[1][0]),
            0.5 * (p[0][1] + p[1][1]),
            dx.hypot(dy),
            0.0,
            dy.atan2(dx).to_degrees(),
        );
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
    let hull = [lower, upper].concat();
    if hull.len() < 3 {
        let min_x = p.iter().map(|q| q[0]).fold(f32::INFINITY, f32::min);
        let max_x = p.iter().map(|q| q[0]).fold(f32::NEG_INFINITY, f32::max);
        let min_y = p.iter().map(|q| q[1]).fold(f32::INFINITY, f32::min);
        let max_y = p.iter().map(|q| q[1]).fold(f32::NEG_INFINITY, f32::max);
        return (0.5 * (min_x + max_x), 0.5 * (min_y + max_y), max_x - min_x, max_y - min_y, 0.0);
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

/// cv2.adaptiveThreshold(g, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV, block_size, c)
pub fn adaptive_threshold_mean_inv(src: &GrayImage, block_size: usize, c_val: i32) -> Vec<u8> {
    let w = src.w;
    let h = src.h;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let r = (block_size / 2) as isize;
    // Horizontal box sum per row -> h_sum[y * w + x]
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
    // Sliding vertical window sum across rows (division-free comparison)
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
            // (val < ((s + cnt/2)/cnt) - c_val) <=> (val + c_val + 1) * cnt <= s + (cnt >> 1) when cnt > 0
            let lhs = (src_row[x] as i32 + c_val + 1) * cnt;
            if lhs <= s + (cnt >> 1) {
                out_row[x] = 255;
            }
        }
    }
    out
}

/// Fast row-major separable rectangular binary erosion (any nonzero -> 1). Output is 0/255.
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

#[allow(dead_code)]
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
                    // np.rot90(img, 1): out[src.w - 1 - x, y] = src[y, x]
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

#[cfg(feature = "table")]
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
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let t = y.saturating_sub(ry0);
        let b = (y + ry1 + 1).min(h);
        for x in 0..w {
            let mut mn = 255u8;
            for yy in t..b {
                mn = mn.min(tmp[yy * w + x]);
            }
            out[y * w + x] = mn;
        }
    }
    out
}

#[cfg(feature = "table")]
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
        for x in 0..w {
            let mut mx = 0u8;
            for yy in t..b {
                mx = mx.max(tmp[yy * w + x]);
            }
            out[y * w + x] = mx;
        }
    }
    out
}

#[cfg(feature = "table")]
pub fn morph_close_u8_rect(src: &[u8], w: usize, h: usize, kw: usize, kh: usize) -> Vec<u8> {
    let d = dilate_u8_rect(src, w, h, kw, kh);
    erode_u8_rect(&d, w, h, kw, kh)
}

#[cfg(feature = "table")]
pub fn gaussian_blur_u8_sigma2(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    // 1D separable Gaussian kernel for sigma=2.0 (radius 6, 13 taps)
    let sigma = 2.0f32;
    let rad = 6usize;
    let mut k = [0.0f32; 13];
    let mut sum = 0.0f32;
    for i in 0..13 {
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
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (i, &wgt) in k.iter().enumerate() {
                let sy = clamp_i(y as i32 + i as i32 - rad as i32, 0, h as i32 - 1);
                acc += tmp[sy * w + x] * wgt;
            }
            out[y * w + x] = acc.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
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

pub struct ActiveView {
    pub is_active: bool,
    pub work_g: GrayImage,
    pub rx0: usize,
    pub ry0: usize,
    pub rx1: usize,
    pub ry1: usize,
    pub rw: usize,
    pub rh: usize,
    pub sx: f32,
    pub sy: f32,
    pub ys_scale: f32,
    pub det_limit: usize,
    pub tf_long: usize,
}

impl ActiveView {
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
            let ox = self.rx0 as f32 + x * self.sx;
            let oy = self.ry0 as f32 + y * self.sy;
            out[i] = [(ox * 10.0).round() / 10.0, (oy * 10.0).round() / 10.0];
        }
        out
    }
}

pub fn prepare_active_view(g_full: &GrayImage, base_det_limit: usize, base_tf_long: usize) -> ActiveView {
    let h = g_full.h;
    let w = g_full.w;
    let ident = |g: GrayImage| ActiveView {
        is_active: false,
        work_g: g,
        rx0: 0,
        ry0: 0,
        rx1: w,
        ry1: h,
        rw: w,
        rh: h,
        sx: 1.0,
        sy: 1.0,
        ys_scale: 1.0,
        det_limit: base_det_limit,
        tf_long: base_tf_long,
    };
    if h < 64 || w < 64 {
        return ident(g_full.clone());
    }
    let f = (640.0f32 / h.max(w) as f32).min(1.0);
    let sw = ((w as f32 * f).round() as usize).max(1);
    let sh = ((h as f32 * f).round() as usize).max(1);
    let gs = resize_area_u8(g_full, sw, sh);
    let mut mn = 255u8;
    let mut mx = 0u8;
    for &v in &gs.data {
        if v < mn { mn = v; }
        if v > mx { mx = v; }
    }
    if mx.saturating_sub(mn) < 15 {
        return ident(g_full.clone());
    }
    let gb = blur_box_u8(&gs, 3, 3);
    let b = adaptive_threshold_mean_inv(&gb, 25, 15);
    let cl_h = morph_close_bin(&b, sw, sh, 7, 2);
    let cl_v = morph_close_bin(&b, sw, sh, 2, 7);
    let b_cl: Vec<u8> = cl_h.iter().zip(cl_v.iter()).map(|(&a, &c)| if a > 0 || c > 0 { 255 } else { 0 }).collect();
    let (n_cc, lab, st) = connected_components_8(&b_cl, sw, sh);
    let mut keep_cc = vec![false; n_cc];
    for i in 1..n_cc {
        let [_, _, cw, ch, area] = st[i];
        if area >= 16 && (cw >= 7 || ch >= 7) {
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
    if xs_k.len() < 25 {
        return ident(g_full.clone());
    }
    let qx0 = quantile_f32(&xs_k, 0.002);
    let qx1 = quantile_f32(&xs_k, 0.998);
    let qy0 = quantile_f32(&ys_k, 0.002);
    let qy1 = quantile_f32(&ys_k, 0.998);
    let pad = (0.025 * h.max(w) as f32).round() as i32;
    let rx0 = ((qx0 / f).trunc() as i32 - pad).max(0) as usize;
    let ry0 = ((qy0 / f).trunc() as i32 - pad).max(0) as usize;
    let rx1 = ((qx1 / f).trunc() as i32 + pad).clamp(0, w as i32) as usize;
    let ry1 = ((qy1 / f).trunc() as i32 + pad).clamp(0, h as i32) as usize;
    if rx1 <= rx0 || ry1 <= ry0 {
        return ident(g_full.clone());
    }
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;
    let ar = (rw * rh) as f32 / (w * h) as f32;
    if ar >= 0.50 || rw < 96 || rh < 64 {
        return ident(g_full.clone());
    }

    let mut work_g = g_full.crop_rect(rx0, ry0, rx1, ry1);
    let mut ys_scale = 1.0f32;
    let mut det_limit = base_det_limit;
    let mut tf_long = base_tf_long;
    let asp = rw as f32 / (rh as f32).max(1.0);
    if rw > rh && asp >= 2.35 && rw >= 600 {
        let b_roi = adaptive_threshold_mean_inv(&work_g, 25, 15);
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
        if chs.len() >= 15 && median_f32(&chs) <= 24.0 {
            ys_scale = (0.42 * asp).clamp(1.35, 1.75);
            let nh2 = ((rh as f32 * ys_scale).round() as usize).max(32);
            work_g = resize_bicubic_u8(&work_g, rw, nh2);
            let wh2 = work_g.h as f64;
            let ww2 = work_g.w as f64;
            let max_px_det = (base_det_limit as f64) * (base_det_limit as f64 * 0.72);
            det_limit = ((max_px_det * ww2 / wh2.max(1.0)).sqrt().round() as usize)
                .max(base_det_limit)
                .min(2240);
            let max_px_tf = (base_tf_long as f64) * (base_tf_long as f64 * 0.72);
            tf_long = ((max_px_tf * ww2 / wh2.max(1.0)).sqrt().round() as usize)
                .max(base_tf_long)
                .min(1920);
        }
    }
    let sx = rw as f32 / work_g.w as f32;
    let sy = rh as f32 / work_g.h as f32;
    ActiveView {
        is_active: true,
        work_g,
        rx0,
        ry0,
        rx1,
        ry1,
        rw,
        rh,
        sx,
        sy,
        ys_scale,
        det_limit,
        tf_long,
    }
}
