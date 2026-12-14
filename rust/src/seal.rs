use crate::imgproc::{
    connected_components_8, dilate_rect_bin, erode_rect_bin, gaussian_blur_rgb_sigma,
    morph_close_bin, quantile_f32, resize_area_rgb, resize_bicubic_rgb, rot90_rgb, RgbImage,
};
use crate::ort_api::Session;
use base64::Engine as _;
use image::{codecs::png::PngEncoder, ExtendedColorType, ImageEncoder};
use std::io::Cursor;
use std::sync::Arc;

#[derive(Clone, Debug, serde::Serialize)]
pub struct SealResult {
    pub box_px: [i32; 4],
    pub score: f32,
    pub level: i32,
    pub p_seal: f32,
    pub sure: bool,
    pub crop: String,
    pub clean: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct SealJson {
    #[serde(rename = "box")]
    pub box_px: [i32; 4],
    pub score: f32,
    pub level: i32,
    pub p_seal: f32,
    pub sure: bool,
    pub crop: String,
    pub clean: String,
}

impl From<SealResult> for SealJson {
    fn from(s: SealResult) -> Self {
        Self {
            box_px: s.box_px,
            score: s.score,
            level: s.level,
            p_seal: s.p_seal,
            sure: s.sure,
            crop: s.crop,
            clean: s.clean,
        }
    }
}

pub struct SealCheckerItem {
    pub sess: Arc<Session>,
    pub res: usize,
}

pub struct SealPlus {
    pub s1: Arc<Session>,
    pub s2: Arc<Session>,
    pub s3: Vec<SealCheckerItem>,
    pub long_side: i32,
    pub p_sure: f32,
    pub p_cand: f32,
    pub th: f32,
    pub th_lo: f32,
    pub models_desc: String,
}

fn encode_rgb_png_b64(w: usize, h: usize, data: &[u8]) -> String {
    let mut buf = Cursor::new(Vec::new());
    let enc = PngEncoder::new(&mut buf);
    let _ = enc.write_image(data, w as u32, h as u32, ExtendedColorType::Rgb8);
    let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
    format!("data:image/png;base64,{b64}")
}

#[inline]
fn seal_chroma_px(r: i32, g: i32, b: i32) -> (bool, bool, bool) {
    let red_strong = (r - g >= 20) && (r - b >= 15) && (r >= 70) && (3 * (r - g) >= 2 * (r - b));
    let red_faint = (r >= 140)
        && (r - g >= 13)
        && (r - b >= 11)
        && (g <= 228)
        && (b <= 228)
        && ((r - g) + (r - b) >= 26)
        && (3 * (r - g) >= 2 * (r - b));
    let red = red_strong || red_faint;
    let blu = (b - r >= 20) && (b - g >= 11) && (b >= 65);
    let pur = (r >= 65) && (b >= 65) && (r - g >= 18) && (b - g >= 18) && ((r - b).abs() <= 45);
    (red, blu, pur)
}

fn boost_faint_vermilion(crop_rgb: &RgbImage) -> Option<RgbImage> {
    let n = crop_rgb.w * crop_rgb.h;
    if n == 0 {
        return None;
    }
    let mut ver_rg = Vec::new();
    let mut strong_cnt = 0usize;
    for px in crop_rgb.data.chunks_exact(3) {
        let r = px[0] as f32;
        let g = px[1] as f32;
        let b = px[2] as f32;
        let rg = r - g;
        let rb = r - b;
        if r >= 135.0 && rg >= 11.0 && rb >= 9.0 && g >= 105.0 {
            ver_rg.push(rg);
        }
        if rg >= 58.0 && r >= 90.0 {
            strong_cnt += 1;
        }
    }
    if (ver_rg.len() as f32 / n as f32) < 0.015 || (strong_cnt as f32 / n as f32) >= 0.035 {
        return None;
    }
    let p85 = quantile_f32(&ver_rg, 0.85).max(12.0);
    let gain = (48.0 / p85).clamp(1.0, 2.35);
    if gain <= 1.08 {
        return None;
    }
    let mut out = crop_rgb.data.clone();
    for px in out.chunks_exact_mut(3) {
        let r = px[0] as f32;
        let g = px[1] as f32;
        let b = px[2] as f32;
        let rg = r - g;
        let rb = r - b;
        if r >= 135.0 && rg >= 11.0 && rb >= 9.0 && g >= 105.0 {
            px[1] = (r - rg * gain).round().clamp(0.0, 255.0) as u8;
            px[2] = (r - rb * gain).round().clamp(0.0, 255.0) as u8;
        }
    }
    Some(RgbImage {
        w: crop_rgb.w,
        h: crop_rgb.h,
        data: out,
    })
}

fn is_red_decoy_crop(crop_128: &RgbImage) -> bool {
    let mut red = vec![0u8; 128 * 128];
    let mut n_red = 0usize;
    let (mut x0, mut y0, mut x1, mut y1) = (128usize, 128usize, 0usize, 0usize);
    for y in 0..128 {
        for x in 0..128 {
            let idx = (y * 128 + x) * 3;
            let r = crop_128.data[idx] as i32;
            let g = crop_128.data[idx + 1] as i32;
            let b = crop_128.data[idx + 2] as i32;
            if r - g >= 24 && r - b >= 18 && r >= 75 {
                red[y * 128 + x] = 255;
                n_red += 1;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if n_red < 160 {
        return false;
    }
    let er = erode_rect_bin(&red, 128, 128, 11, 11);
    let n_er = er.iter().filter(|&&v| v > 0).count();
    if n_er >= (0.185 * n_red as f32) as usize && n_red >= (0.055 * 128.0 * 128.0) as usize {
        return true;
    }
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw >= 36 && bh >= 36 {
        let ix0 = x0 + (0.26 * bw as f32) as usize;
        let ix1 = x1.saturating_sub((0.26 * bw as f32) as usize);
        let iy0 = y0 + (0.26 * bh as f32) as usize;
        let iy1 = y1.saturating_sub((0.26 * bh as f32) as usize);
        if ix1 > ix0 && iy1 > iy0 {
            let mut inner_n = 0usize;
            for yy in iy0..iy1 {
                for xx in ix0..ix1 {
                    if red[yy * 128 + xx] > 0 {
                        inner_n += 1;
                    }
                }
            }
            if (inner_n as f32 / n_red.max(1) as f32) < 0.032 {
                return true;
            }
        }
    }
    false
}

fn edge_wariin_crop(crop_rgb: &RgbImage, box_px: [i32; 4], w_big: i32, h_big: i32) -> Option<RgbImage> {
    let bw = (box_px[2] - box_px[0]).max(1);
    let bh = (box_px[3] - box_px[1]).max(1);
    let touch_l = box_px[0] <= 4 && (bw as f32) < 0.85 * bh as f32;
    let touch_r = box_px[2] >= w_big - 4 && (bw as f32) < 0.85 * bh as f32;
    let touch_t = box_px[1] <= 4 && (bh as f32) < 0.85 * bw as f32;
    let touch_b = box_px[3] >= h_big - 4 && (bh as f32) < 0.85 * bw as f32;
    if !(touch_l || touch_r || touch_t || touch_b) {
        return None;
    }
    let wc = crop_rgb.w;
    let hc = crop_rgb.h;
    let mut out = crop_rgb.data.clone();
    if touch_l {
        for y in 0..hc {
            for x in 0..(wc / 2) {
                let s = (y * wc + (wc - 1 - x)) * 3;
                let d = (y * wc + x) * 3;
                out.copy_within(s..s + 3, d);
            }
        }
    } else if touch_r {
        let half = wc / 2;
        for y in 0..hc {
            for x in 0..half {
                let s = (y * wc + (half - 1 - x)) * 3;
                let d = (y * wc + (wc - half + x)) * 3;
                out.copy_within(s..s + 3, d);
            }
        }
    } else if touch_t {
        for y in 0..(hc / 2) {
            let s_row = (hc - 1 - y) * wc * 3;
            let d_row = y * wc * 3;
            out.copy_within(s_row..s_row + wc * 3, d_row);
        }
    } else if touch_b {
        let half = hc / 2;
        for y in 0..half {
            let s_row = (half - 1 - y) * wc * 3;
            let d_row = (hc - half + y) * wc * 3;
            out.copy_within(s_row..s_row + wc * 3, d_row);
        }
    }
    Some(RgbImage { w: wc, h: hc, data: out })
}

fn is_closed_square_kakuin(crop_128: &RgbImage) -> bool {
    let mut ch = vec![0u8; 128 * 128];
    let mut n_ch = 0usize;
    for i in 0..(128 * 128) {
        let r = crop_128.data[i * 3] as i32;
        let g = crop_128.data[i * 3 + 1] as i32;
        let b = crop_128.data[i * 3 + 2] as i32;
        let (rm, bm, pm) = seal_chroma_px(r, g, b);
        if rm || bm || pm {
            ch[i] = 255;
            n_ch += 1;
        }
    }
    if n_ch < 180 {
        return false;
    }
    let ch_d = dilate_rect_bin(&ch, 128, 128, 3, 3);
    let n_d = ch_d.iter().filter(|&&v| v > 0).count();
    if n_d < 60 {
        return false;
    }
    let mut h_runs = Vec::new();
    for y in 0..128 {
        let c = (0..128).filter(|&x| ch_d[y * 128 + x] > 0).count();
        if (c as f32 / 128.0) >= 0.34 {
            h_runs.push(y);
        }
    }
    let mut v_runs = Vec::new();
    for x in 0..128 {
        let c = (0..128).filter(|&y| ch_d[y * 128 + x] > 0).count();
        if (c as f32 / 128.0) >= 0.34 {
            v_runs.push(x);
        }
    }
    if h_runs.len() < 2 || v_runs.len() < 2 {
        return false;
    }
    let fy0 = h_runs[0];
    let fy1 = *h_runs.last().unwrap() + 1;
    let fx0 = v_runs[0];
    let fx1 = *v_runs.last().unwrap() + 1;
    let fw = fx1 - fx0;
    let fh = fy1 - fy0;
    if fw < 44 || fh < 44 || !(0.80..=1.25).contains(&(fw as f32 / fh as f32)) {
        return false;
    }
    let top_c = (fx0..fx1)
        .filter(|&x| (fy0..(fy0 + 6).min(128)).any(|y| ch_d[y * 128 + x] > 0))
        .count() as f32
        / fw as f32;
    let bot_c = (fx0..fx1)
        .filter(|&x| (fy1.saturating_sub(6)..fy1).any(|y| ch_d[y * 128 + x] > 0))
        .count() as f32
        / fw as f32;
    let lft_c = (fy0..fy1)
        .filter(|&y| (fx0..(fx0 + 6).min(128)).any(|x| ch_d[y * 128 + x] > 0))
        .count() as f32
        / fh as f32;
    let rgt_c = (fy0..fy1)
        .filter(|&y| (fx1.saturating_sub(6)..fx1).any(|x| ch_d[y * 128 + x] > 0))
        .count() as f32
        / fh as f32;
    if top_c.min(bot_c).min(lft_c).min(rgt_c) < 0.72 {
        return false;
    }
    let ix0 = fx0 + (0.20 * fw as f32) as usize;
    let ix1 = fx1.saturating_sub((0.20 * fw as f32) as usize);
    let iy0 = fy0 + (0.20 * fh as f32) as usize;
    let iy1 = fy1.saturating_sub((0.20 * fh as f32) as usize);
    if ix1 <= ix0 || iy1 <= iy0 {
        return false;
    }
    let mut inner_cnt = 0usize;
    for yy in iy0..iy1 {
        for xx in ix0..ix1 {
            if ch[yy * 128 + xx] > 0 {
                inner_cnt += 1;
            }
        }
    }
    let inner_d = inner_cnt as f32 / ((iy1 - iy0) * (ix1 - ix0)) as f32;
    (0.045..=0.58).contains(&inner_d)
}

fn split_1d_rec(m_loc: &[bool], p_loc: &[f32], sw: usize, sh: usize, depth: usize) -> Vec<Vec<bool>> {
    if depth >= 4 {
        return vec![m_loc.to_vec()];
    }
    let (prof, ax, n): (Vec<f32>, usize, usize) = if sw as f32 >= 1.60 * sh as f32 && sw >= 14 {
        let pr = (0..sw)
            .map(|x| {
                (0..sh)
                    .filter(|&y| m_loc[y * sw + x])
                    .map(|y| p_loc[y * sw + x])
                    .sum::<f32>()
            })
            .collect();
        (pr, 1, sw)
    } else if sh as f32 >= 1.60 * sw as f32 && sh >= 14 {
        let pr = (0..sh)
            .map(|y| {
                (0..sw)
                    .filter(|&x| m_loc[y * sw + x])
                    .map(|x| p_loc[y * sw + x])
                    .sum::<f32>()
            })
            .collect();
        (pr, 0, sh)
    } else {
        return vec![m_loc.to_vec()];
    };
    let k5 = [1.0f32 / 9.0, 2.0 / 9.0, 3.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0];
    let mut sm = vec![0.0f32; n];
    for i in 0..n {
        let mut acc = 0.0f32;
        for (d_idx, w_) in k5.iter().enumerate() {
            let j = i as isize + d_idx as isize - 2;
            if j >= 0 && (j as usize) < n {
                acc += prof[j as usize] * w_;
            }
        }
        sm[i] = acc;
    }
    let smax = sm.iter().copied().fold(0.0f32, f32::max);
    if smax <= 0.0 {
        return vec![m_loc.to_vec()];
    }
    let minor = sw.min(sh);
    let min_sep = ((0.68 * minor as f32) as usize).max(6);
    let pks: Vec<usize> = (0..n)
        .filter(|&i| {
            sm[i] >= 0.32 * smax
                && sm[i] >= sm[i.saturating_sub(1)]
                && sm[i] >= sm[(i + 1).min(n - 1)]
        })
        .collect();
    let mut best: Option<(f32, usize)> = None;
    for a in 0..pks.len() {
        for b in (a + 1)..pks.len() {
            let i1 = pks[a];
            let i2 = pks[b];
            if i2 - i1 < min_sep {
                continue;
            }
            let mut iv = i1;
            let mut vmin = sm[i1];
            for idx in i1..=i2 {
                if sm[idx] < vmin {
                    vmin = sm[idx];
                    iv = idx;
                }
            }
            let ratio = vmin / sm[i1].min(sm[i2]).max(1e-6);
            if ratio < 0.78 && best.map_or(true, |(br, _)| ratio < br) {
                best = Some((ratio, iv));
            }
        }
    }
    let Some((_, iv)) = best else {
        return vec![m_loc.to_vec()];
    };
    let mut m1 = m_loc.to_vec();
    let mut m2 = m_loc.to_vec();
    for y in 0..sh {
        for x in 0..sw {
            let v = if ax == 1 { x } else { y };
            if v >= iv {
                m1[y * sw + x] = false;
            } else {
                m2[y * sw + x] = false;
            }
        }
    }
    let mut out = Vec::new();
    for m_ in [m1, m2] {
        let (mut xa, mut ya, mut xb, mut yb) = (sw, sh, 0usize, 0usize);
        for y in 0..sh {
            for x in 0..sw {
                if m_[y * sw + x] {
                    xa = xa.min(x);
                    ya = ya.min(y);
                    xb = xb.max(x + 1);
                    yb = yb.max(y + 1);
                }
            }
        }
        if xb <= xa || yb <= ya {
            continue;
        }
        let sub_w = xb - xa;
        let sub_h = yb - ya;
        let mut sub_m = Vec::with_capacity(sub_w * sub_h);
        let mut sub_p = Vec::with_capacity(sub_w * sub_h);
        for y in ya..yb {
            for x in xa..xb {
                sub_m.push(m_[y * sw + x]);
                sub_p.push(p_loc[y * sw + x]);
            }
        }
        for sm_sub in split_1d_rec(&sub_m, &sub_p, sub_w, sub_h, depth + 1) {
            let mut full_m = vec![false; sw * sh];
            let mut any_on = false;
            for y in 0..sub_h {
                for x in 0..sub_w {
                    if sm_sub[y * sub_w + x] {
                        full_m[(ya + y) * sw + (xa + x)] = true;
                        any_on = true;
                    }
                }
            }
            if any_on {
                out.push(full_m);
            }
        }
    }
    if out.is_empty() {
        vec![m_loc.to_vec()]
    } else {
        out
    }
}

impl SealPlus {
    pub fn new(
        s1: Arc<Session>,
        s2: Arc<Session>,
        s3_sessions: Vec<Arc<Session>>,
        long_side: i32,
        p_sure: f32,
        p_cand: f32,
        models_desc: String,
    ) -> Self {
        let s3 = s3_sessions
            .into_iter()
            .map(|sess| {
                let res = sess
                    .input_shape(0)
                    .ok()
                    .and_then(|sh| sh.get(2).copied())
                    .filter(|&d| d > 0)
                    .unwrap_or(128) as usize;
                SealCheckerItem { sess, res }
            })
            .collect();
        let th_lo = std::env::var("SEAL_TH_LO")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0);
        Self {
            s1,
            s2,
            s3,
            long_side,
            p_sure,
            p_cand,
            th: 0.5,
            th_lo,
            models_desc,
        }
    }

    fn run_one_s3(checker: &SealCheckerItem, crops: &[&RgbImage]) -> Result<Vec<f32>, String> {
        let m = crops.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let r = checker.res;
        let pl = r * r;
        let inv255 = 1.0f32 / 255.0f32;
        let mut x3 = vec![0.0f32; m * 3 * pl];
        for (k, im) in crops.iter().enumerate() {
            let im_r = if im.w == r && im.h == r {
                (*im).clone()
            } else if im.h >= r {
                resize_area_rgb(im, r, r)
            } else {
                resize_bicubic_rgb(im, r, r)
            };
            for y in 0..r {
                for col in 0..r {
                    let s = (y * r + col) * 3;
                    let d = k * 3 * pl + y * r + col;
                    x3[d] = im_r.data[s] as f32 * inv255;
                    x3[d + pl] = im_r.data[s + 1] as f32 * inv255;
                    x3[d + 2 * pl] = im_r.data[s + 2] as f32 * inv255;
                }
            }
        }
        let pout = checker.sess.run_f32(&x3, &[m as i64, 3, r as i64, r as i64])?;
        Ok(pout[0].data[..m].to_vec())
    }

    fn score_s3_crops(
        &self,
        crops: &[RgbImage],
        chroma_flags: Option<&[bool]>,
        min_targets: Option<&[f32]>,
    ) -> Result<Vec<f32>, String> {
        let n = crops.len();
        if n == 0 || self.s3.is_empty() {
            return Ok(vec![0.0; n]);
        }
        let m_tot = self.s3.len();
        let m_f = m_tot as f32;
        let all_refs: Vec<&RgbImage> = crops.iter().collect();
        let p0 = Self::run_one_s3(&self.s3[0], &all_refs)?;
        if m_tot == 1 {
            return Ok(p0.into_iter().map(|v| (v * 1000.0).round() / 1000.0).collect());
        }
        let mut p_acc = p0.clone();
        let mut alive = Vec::with_capacity(n);
        for i in 0..n {
            let v0 = p0[i];
            let _ = chroma_flags;
            if v0 < 0.015 || v0 >= 0.965 {
                p_acc[i] = v0 * m_f;
                continue;
            }
            if let Some(mt) = min_targets {
                if p_acc[i] + ((m_tot - 1) as f32) <= m_f * mt[i] {
                    continue;
                }
            }
            alive.push(i);
        }
        for (step_idx, checker) in self.s3[1..].iter().enumerate() {
            if alive.is_empty() {
                break;
            }
            let step = step_idx + 2;
            let sub_refs: Vec<&RgbImage> = alive.iter().map(|&i| &crops[i]).collect();
            let pj = Self::run_one_s3(checker, &sub_refs)?;
            for (&idx_a, val) in alive.iter().zip(pj) {
                p_acc[idx_a] += val;
            }
            if let Some(mt) = min_targets {
                if step < m_tot {
                    let rem = (m_tot - step) as f32;
                    alive.retain(|&i| p_acc[i] + rem > m_f * mt[i]);
                }
            }
        }
        Ok(p_acc.into_iter().map(|v| ((v / m_f) * 1000.0).round() / 1000.0).collect())
    }

    pub fn detect(&self, rgb: &RgbImage) -> Result<Vec<SealResult>, String> {
        let h_big = rgb.h;
        let w_big = rgb.w;
        let asp = h_big.max(w_big) as f32 / (h_big.min(w_big).max(1) as f32);
        let eff_long = if asp >= 2.2 {
            ((self.long_side as f32 * (asp * 0.78).sqrt()).round() as usize).min(3600)
        } else if h_big.max(w_big) < 900 {
            (self.long_side as usize).max((h_big.max(w_big) as f32 * 1.5).round() as usize)
        } else {
            self.long_side.max(1) as usize
        };
        let f = eff_long as f32 / (h_big.max(w_big).max(1) as f32);
        let sw = ((w_big as f32 * f).round() as usize).max(16);
        let sh = ((h_big as f32 * f).round() as usize).max(16);
        let small = if f <= 1.0 {
            resize_area_rgb(rgb, sw, sh)
        } else {
            resize_bicubic_rgb(rgb, sw, sh)
        };
        let sm_gray = small.to_gray();
        let mid_cnt = sm_gray.data.iter().filter(|&&v| v > 24 && v < 231).count();
        let is_bilevel = (mid_cnt as f32 / (sw * sh).max(1) as f32) <= 0.015;
        let s1_in = if is_bilevel {
            gaussian_blur_rgb_sigma(&small, 0.85)
        } else {
            small.clone()
        };

        let hp = (sh + 31) / 32 * 32;
        let wp = (sw + 31) / 32 * 32;
        let mut x = vec![1.0f32; 3 * hp * wp];
        let plane = hp * wp;
        let inv255 = 1.0f32 / 255.0f32;
        for y in 0..sh {
            for col in 0..sw {
                let s = (y * sw + col) * 3;
                let d = y * wp + col;
                x[d] = s1_in.data[s] as f32 * inv255;
                x[plane + d] = s1_in.data[s + 1] as f32 * inv255;
                x[2 * plane + d] = s1_in.data[s + 2] as f32 * inv255;
            }
        }
        let out_s1 = &self.s1.run_f32(&x, &[1, 3, hp as i64, wp as i64])?[0];
        let full_mh = out_s1.shape[2] as usize;
        let full_mw = out_s1.shape[3] as usize;
        let mh = ((sh + 3) / 4).min(full_mh);
        let mw = ((sw + 3) / 4).min(full_mw);
        let mut p = vec![0.0f32; mh * mw];
        let mut p_global_max = 0.0f32;
        for r in 0..mh {
            let row_sl = &out_s1.data[r * full_mw..r * full_mw + mw];
            for &v in row_sl {
                if v > p_global_max {
                    p_global_max = v;
                }
            }
            p[r * mw..(r + 1) * mw].copy_from_slice(row_sl);
        }
        if p_global_max < 0.055 {
            return Ok(Vec::new());
        }

        let mut cand: Vec<(usize, usize, usize, usize, Vec<bool>, f32)> = Vec::new();
        let mut used_hi = vec![false; mw * mh];

        // Pass 1: p > self.th (multi-core Voronoi split + recursive 1D valley split)
        let mask1: Vec<u8> = p.iter().map(|&v| u8::from(v > self.th) * 255).collect();
        let (n1, lab1, st1) = connected_components_8(&mask1, mw, mh);
        for k in 1..n1 {
            let [lx0_i, ly0_i, lbw_i, lbh_i, larea] = st1[k];
            if larea < 8 || lbw_i < 3 || lbh_i < 3 {
                continue;
            }
            let (lx0, ly0, lbw, lbh) = (lx0_i as usize, ly0_i as usize, lbw_i as usize, lbh_i as usize);
            let mut comp = vec![false; lbw * lbh];
            let mut p_sub = vec![0.0f32; lbw * lbh];
            let mut core_mask = vec![0u8; lbw * lbh];
            for y in 0..lbh {
                for x in 0..lbw {
                    let g_idx = (ly0 + y) * mw + (lx0 + x);
                    let l_idx = y * lbw + x;
                    if lab1[g_idx] == k as i32 {
                        comp[l_idx] = true;
                        let pv = p[g_idx];
                        p_sub[l_idx] = pv;
                        if pv > 0.62 {
                            core_mask[l_idx] = 255;
                        }
                    }
                }
            }

            let (nc, clab, cst) = connected_components_8(&core_mask, lbw, lbh);
            struct CoreInfo {
                cx: f32,
                cy: f32,
                psum: f32,
                pts: Vec<(usize, usize)>,
            }
            let mut core_pts: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nc];
            let mut core_sums = vec![0.0f32; nc];
            for y in 0..lbh {
                for x in 0..lbw {
                    let cid = clab[y * lbw + x] as usize;
                    if cid > 0 {
                        core_pts[cid].push((y, x));
                        core_sums[cid] += p_sub[y * lbw + x];
                    }
                }
            }
            let mut cores: Vec<CoreInfo> = (1..nc)
                .filter(|&cid| cst[cid][4] >= 6)
                .map(|cid| {
                    let pts = std::mem::take(&mut core_pts[cid]);
                    let len_f = pts.len().max(1) as f32;
                    let sx: usize = pts.iter().map(|&(_, x)| x).sum();
                    let sy: usize = pts.iter().map(|&(y, _)| y).sum();
                    CoreInfo {
                        cx: sx as f32 / len_f,
                        cy: sy as f32 / len_f,
                        psum: core_sums[cid],
                        pts,
                    }
                })
                .collect();
            cores.sort_by(|a, b| b.psum.total_cmp(&a.psum));
            let mut sel_cores: Vec<CoreInfo> = Vec::new();
            for c_info in cores {
                if sel_cores
                    .iter()
                    .all(|o| (c_info.cx - o.cx).powi(2) + (c_info.cy - o.cy).powi(2) >= 25.0)
                {
                    sel_cores.push(c_info);
                }
            }
            let pieces: Vec<Vec<bool>> = if sel_cores.len() >= 2 {
                let mut owner = vec![usize::MAX; lbw * lbh];
                let mut best_d = vec![i32::MAX; lbw * lbh];
                let mut orig = vec![(0i32, 0i32); lbw * lbh];
                let mut q_bfs = std::collections::VecDeque::new();
                for (c_idx, c_info) in sel_cores.iter().enumerate() {
                    for &(py, px) in &c_info.pts {
                        let idx = py * lbw + px;
                        owner[idx] = c_idx;
                        best_d[idx] = 0;
                        orig[idx] = (py as i32, px as i32);
                        q_bfs.push_back((py, px));
                    }
                }
                const DIRS: [(isize, isize); 8] = [
                    (-1, 0), (1, 0), (0, -1), (0, 1),
                    (-1, -1), (-1, 1), (1, -1), (1, 1),
                ];
                while let Some((cy, cx)) = q_bfs.pop_front() {
                    let cur_i = cy * lbw + cx;
                    let (oy, ox) = orig[cur_i];
                    let co = owner[cur_i];
                    for &(dy, dx) in &DIRS {
                        let ny = cy as isize + dy;
                        let nx = cx as isize + dx;
                        if ny < 0 || ny >= lbh as isize || nx < 0 || nx >= lbw as isize {
                            continue;
                        }
                        let nyu = ny as usize;
                        let nxu = nx as usize;
                        let ni = nyu * lbw + nxu;
                        let d2 = (ny as i32 - oy).pow(2) + (nx as i32 - ox).pow(2);
                        if d2 < best_d[ni] {
                            best_d[ni] = d2;
                            owner[ni] = co;
                            orig[ni] = (oy, ox);
                            q_bfs.push_back((nyu, nxu));
                        }
                    }
                }
                let mut pcs = vec![vec![false; lbw * lbh]; sel_cores.len()];
                for i in 0..lbw * lbh {
                    if comp[i] && owner[i] < sel_cores.len() {
                        pcs[owner[i]][i] = true;
                    }
                }
                pcs.into_iter().filter(|pm| pm.iter().any(|&v| v)).collect()
            } else {
                vec![comp]
            };

            for pm in pieces {
                let (mut rx0, mut ry0, mut rx1, mut ry1) = (lbw, lbh, 0usize, 0usize);
                for y in 0..lbh {
                    for x in 0..lbw {
                        if pm[y * lbw + x] {
                            rx0 = rx0.min(x);
                            ry0 = ry0.min(y);
                            rx1 = rx1.max(x + 1);
                            ry1 = ry1.max(y + 1);
                        }
                    }
                }
                if rx1 <= rx0 || ry1 <= ry0 {
                    continue;
                }
                let rbw = rx1 - rx0;
                let rbh = ry1 - ry0;
                let mut pm_r = Vec::with_capacity(rbw * rbh);
                let mut p_r = Vec::with_capacity(rbw * rbh);
                for y in ry0..ry1 {
                    for x in rx0..rx1 {
                        let idx = y * lbw + x;
                        pm_r.push(pm[idx]);
                        p_r.push(p_sub[idx]);
                    }
                }
                for sm_ in split_1d_rec(&pm_r, &p_r, rbw, rbh, 0) {
                    let (mut sxa, mut sya, mut sxb, mut syb) = (rbw, rbh, 0usize, 0usize);
                    for y in 0..rbh {
                        for x in 0..rbw {
                            if sm_[y * rbw + x] {
                                sxa = sxa.min(x);
                                sya = sya.min(y);
                                sxb = sxb.max(x + 1);
                                syb = syb.max(y + 1);
                            }
                        }
                    }
                    if sxb <= sxa || syb <= sya {
                        continue;
                    }
                    let gx0 = lx0 + rx0 + sxa;
                    let gy0 = ly0 + ry0 + sya;
                    let gbw = sxb - sxa;
                    let gbh = syb - sya;
                    let mut sub_t = Vec::with_capacity(gbw * gbh);
                    let mut area_t = 0usize;
                    let mut psum_t = 0.0f32;
                    for y in sya..syb {
                        for x in sxa..sxb {
                            let on = sm_[y * rbw + x];
                            sub_t.push(on);
                            if on {
                                area_t += 1;
                                psum_t += p[(gy0 + y - sya) * mw + (gx0 + x - sxa)];
                            }
                        }
                    }
                    if area_t < 6 || gbw < 2 || gbh < 2 {
                        continue;
                    }
                    for y in 0..gbh {
                        for x in 0..gbw {
                            if sub_t[y * gbw + x] {
                                used_hi[(gy0 + y) * mw + (gx0 + x)] = true;
                            }
                        }
                    }
                    cand.push((gx0, gy0, gbw, gbh, sub_t, psum_t / area_t as f32));
                }
            }
        }

        // Pass 2: Hysteresis rescue (p > 0.16, peak >= 0.34) with split_1d
        let th_grow = if self.th_lo > 0.0 { self.th_lo.min(0.16) } else { 0.16 };
        let mask2: Vec<u8> = p.iter().map(|&v| u8::from(v > th_grow) * 255).collect();
        let (n2, lab2, st2) = connected_components_8(&mask2, mw, mh);
        let mut hit_hi = vec![false; n2];
        for i in 0..mw * mh {
            if used_hi[i] {
                let l2 = lab2[i] as usize;
                if l2 > 0 {
                    hit_hi[l2] = true;
                }
            }
        }
        for k in 1..n2 {
            if hit_hi[k] {
                continue;
            }
            let [lx0_i, ly0_i, lbw_i, lbh_i, larea] = st2[k];
            let (lx0, ly0, lbw, lbh) = (lx0_i as usize, ly0_i as usize, lbw_i as usize, lbh_i as usize);
            let mut comp = vec![false; lbw * lbh];
            let mut p_sub = vec![0.0f32; lbw * lbh];
            let mut pmax = 0.0f32;
            for y in 0..lbh {
                for x in 0..lbw {
                    let g_idx = (ly0 + y) * mw + (lx0 + x);
                    let pv = p[g_idx];
                    p_sub[y * lbw + x] = pv;
                    if lab2[g_idx] == k as i32 {
                        comp[y * lbw + x] = true;
                        if pv > pmax {
                            pmax = pv;
                        }
                    }
                }
            }
            if pmax >= 0.34 {
                if larea < 6 || lbw < 2 || lbh < 2 {
                    continue;
                }
            } else if self.th_lo > 0.0 && pmax >= self.th_lo {
                if larea < 10 || lbw < 3 || lbh < 3 {
                    continue;
                }
            } else {
                continue;
            }
            for sm_ in split_1d_rec(&comp, &p_sub, lbw, lbh, 0) {
                let (mut sxa, mut sya, mut sxb, mut syb) = (lbw, lbh, 0usize, 0usize);
                for y in 0..lbh {
                    for x in 0..lbw {
                        if sm_[y * lbw + x] {
                            sxa = sxa.min(x);
                            sya = sya.min(y);
                            sxb = sxb.max(x + 1);
                            syb = syb.max(y + 1);
                        }
                    }
                }
                if sxb <= sxa || syb <= sya {
                    continue;
                }
                let gbw = sxb - sxa;
                let gbh = syb - sya;
                let mut sub_t = Vec::with_capacity(gbw * gbh);
                let mut area_t = 0usize;
                let mut psum_t = 0.0f32;
                for y in sya..syb {
                    for x in sxa..sxb {
                        let on = sm_[y * lbw + x];
                        sub_t.push(on);
                        if on {
                            area_t += 1;
                            psum_t += p[(ly0 + y) * mw + (lx0 + x)];
                        }
                    }
                }
                if area_t >= 5 && gbw >= 2 && gbh >= 2 {
                    for y in 0..gbh {
                        for x in 0..gbw {
                            if sub_t[y * gbw + x] {
                                used_hi[(ly0 + sya + y) * mw + (lx0 + sxa + x)] = true;
                            }
                        }
                    }
                    cand.push((lx0 + sxa, ly0 + sya, gbw, gbh, sub_t, psum_t / area_t as f32));
                }
            }
        }

        let is_color = small.data.chunks_exact(3).any(|c| {
            let mx = c[0].max(c[1]).max(c[2]) as i32;
            let mn = c[0].min(c[1]).min(c[2]) as i32;
            mx - mn >= 16
        });

        // Pass 3: Chromatic rescue for tiny 6mm correction seals, 4-in-1 seals, and faint square seals
        if is_color {
            let mut c_all = vec![0u8; sw * sh];
            let mut c_cnt = 0usize;
            for (i, px) in small.data.chunks_exact(3).enumerate() {
                let (rm, bm, pm) = seal_chroma_px(px[0] as i32, px[1] as i32, px[2] as i32);
                if rm || bm || pm {
                    c_all[i] = 255;
                    c_cnt += 1;
                }
            }
            if c_cnt >= 18 {
                let c_cl = morph_close_bin(&c_all, sw, sh, 7, 7);
                let (nc_c, _, st_c) = connected_components_8(&c_cl, sw, sh);
                let used_u8: Vec<u8> = used_hi.iter().map(|&v| u8::from(v) * 255).collect();
                let cov_s1 = dilate_rect_bin(&used_u8, mw, mh, 3, 3);
                let max_c_span = ((0.30 * sw.min(sh) as f32).round() as i32).max(80);
                for kc in 1..nc_c {
                    let [cx0, cy0, cbw, cbh, carea] = st_c[kc];
                    if cbw < 14 || cbh < 14 || cbw.max(cbh) > max_c_span || carea < 45 {
                        continue;
                    }
                    let asp_c = cbw.max(cbh) as f32 / (cbw.min(cbh).max(1) as f32);
                    if asp_c > 2.35 {
                        continue;
                    }
                    let mx0 = (cx0.max(0) as usize) / 4;
                    let my0 = (cy0.max(0) as usize) / 4;
                    let mx1 = (((cx0 + cbw) as usize + 3) / 4).min(mw);
                    let my1 = (((cy0 + cbh) as usize + 3) / 4).min(mh);
                    if mx1 <= mx0 || my1 <= my0 {
                        continue;
                    }
                    let m_area = (mx1 - mx0) * (my1 - my0);
                    let mut cov_cnt = 0usize;
                    let mut pmax_c = 0.0f32;
                    let mut psum_c = 0.0f32;
                    for yy in my0..my1 {
                        for xx in mx0..mx1 {
                            if cov_s1[yy * mw + xx] > 0 {
                                cov_cnt += 1;
                            }
                            let pv = p[yy * mw + xx];
                            pmax_c = pmax_c.max(pv);
                            psum_c += pv;
                        }
                    }
                    if (cov_cnt as f32 / m_area as f32) >= 0.35 {
                        continue;
                    }
                    if pmax_c >= 0.055 {
                        for yy in my0..my1 {
                            for xx in mx0..mx1 {
                                used_hi[yy * mw + xx] = true;
                            }
                        }
                        let sc_c = (psum_c / m_area as f32).max(0.15);
                        cand.push((mx0, my0, mx1 - mx0, my1 - my0, vec![true; m_area], sc_c));
                    }
                }
            }
        }

        if is_color && !cand.is_empty() {
            let eff_min = sw.min(sh).max((0.25 * sw.max(sh) as f32) as usize);
            let max_s1_span = ((0.26 * eff_min as f32 / 4.0).round() as usize).max(32);
            let mut refined = Vec::new();
            for (x0, y0, bw, bh, sub_t, sc) in cand {
                if bw.max(bh) <= max_s1_span {
                    refined.push((x0, y0, bw, bh, sub_t, sc));
                } else {
                    let sx0 = 4 * x0;
                    let sy0 = 4 * y0;
                    let sx1 = (4 * (x0 + bw)).min(sw);
                    let sy1 = (4 * (y0 + bh)).min(sh);
                    if sx1 <= sx0 || sy1 <= sy0 {
                        continue;
                    }
                    let cw_s = sx1 - sx0;
                    let ch_s = sy1 - sy0;
                    let mut c_ink = vec![0u8; cw_s * ch_s];
                    for y in 0..ch_s {
                        let dy = y * bh / ch_s;
                        for x in 0..cw_s {
                            let dx = x * bw / cw_s;
                            if !sub_t[dy * bw + dx] {
                                continue;
                            }
                            let s_idx = ((sy0 + y) * sw + (sx0 + x)) * 3;
                            let (rm, bm, pm) = seal_chroma_px(
                                small.data[s_idx] as i32,
                                small.data[s_idx + 1] as i32,
                                small.data[s_idx + 2] as i32,
                            );
                            if rm || bm || pm {
                                c_ink[y * cw_s + x] = 255;
                            }
                        }
                    }
                    let closed = morph_close_bin(&c_ink, cw_s, ch_s, 9, 9);
                    let (nci, _, sti) = connected_components_8(&closed, cw_s, ch_s);
                    for ki in 1..nci {
                        let [ix0, iy0, ibw, ibh, iarea] = sti[ki];
                        if iarea < 20 || ibw < 7 || ibh < 7 {
                            continue;
                        }
                        let mx0 = (sx0 + ix0 as usize) / 4;
                        let my0 = (sy0 + iy0 as usize) / 4;
                        let mx1 = ((sx0 + (ix0 + ibw) as usize + 3) / 4).min(mw);
                        let my1 = ((sy0 + (iy0 + ibh) as usize + 3) / 4).min(mh);
                        if mx1 >= mx0 + 2 && my1 >= my0 + 2 {
                            let mbw = mx1 - mx0;
                            let mbh = my1 - my0;
                            let mut sub_p = Vec::with_capacity(mbw * mbh);
                            for yy in my0..my1 {
                                for xx in mx0..mx1 {
                                    sub_p.push(p[yy * mw + xx]);
                                }
                            }
                            let base_m = vec![true; mbw * mbh];
                            for sm_p in split_1d_rec(&base_m, &sub_p, mbw, mbh, 0) {
                                let (mut xap, mut yap, mut xbp, mut ybp) = (mbw, mbh, 0usize, 0usize);
                                for yy in 0..mbh {
                                    for xx in 0..mbw {
                                        if sm_p[yy * mbw + xx] {
                                            xap = xap.min(xx);
                                            yap = yap.min(yy);
                                            xbp = xbp.max(xx + 1);
                                            ybp = ybp.max(yy + 1);
                                        }
                                    }
                                }
                                if xbp >= xap + 2
                                    && ybp >= yap + 2
                                    && (xbp - xap).max(ybp - yap) <= max_s1_span
                                {
                                    let sbw = xbp - xap;
                                    let sbh = ybp - yap;
                                    let mut sm_s = Vec::with_capacity(sbw * sbh);
                                    let mut psum_s = 0.0f32;
                                    for yy in yap..ybp {
                                        for xx in xap..xbp {
                                            sm_s.push(sm_p[yy * mbw + xx]);
                                            psum_s += sub_p[yy * mbw + xx];
                                        }
                                    }
                                    refined.push((
                                        mx0 + xap,
                                        my0 + yap,
                                        sbw,
                                        sbh,
                                        sm_s,
                                        psum_s / (sbw * sbh) as f32,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            cand = refined;
        }

        let owner_map: Option<Vec<i32>> = if is_color && cand.len() >= 2 {
            let mut om = vec![0i32; sw * sh];
            for (ci_idx, &(x0, y0, bw, bh, ref sub_t, _)) in cand.iter().enumerate() {
                let id_v = (ci_idx + 1) as i32;
                let sx0 = 4 * x0;
                let sy0 = 4 * y0;
                let sx1 = (4 * (x0 + bw)).min(sw);
                let sy1 = (4 * (y0 + bh)).min(sh);
                let cw_s = sx1.saturating_sub(sx0);
                let ch_s = sy1.saturating_sub(sy0);
                if cw_s > 0 && ch_s > 0 {
                    for y in sy0..sy1 {
                        let dy = (y - sy0) * bh / ch_s;
                        for x in sx0..sx1 {
                            let dx = (x - sx0) * bw / cw_s;
                            if sub_t[dy * bw + dx] {
                                om[y * sw + x] = id_v;
                            }
                        }
                    }
                }
            }
            Some(om)
        } else {
            None
        };

        struct CandItem {
            box_px: [i32; 4],
            score: f32,
            orig_side: usize,
            is_chroma: bool,
            kakuin: bool,
            crop_img: RgbImage,
            crop_128: RgbImage,
            p_seal: f32,
        }

        let max_side_px = (0.42 * w_big.min(h_big) as f32)
            .max((0.88 * w_big.min(h_big) as f32).min(0.24 * w_big.max(h_big) as f32)) as i32;
        let mut items = Vec::new();

        for (ci_idx, (x0, y0, bw, bh, sub_t, sc)) in cand.into_iter().enumerate() {
            let id_v = (ci_idx + 1) as i32;
            let mut sx0 = 4 * x0;
            let mut sy0 = 4 * y0;
            let mut sx1 = (4 * (x0 + bw)).min(sw);
            let mut sy1 = (4 * (y0 + bh)).min(sh);
            if is_color && sx1 > sx0 && sy1 > sy0 {
                let cw_s = sx1 - sx0;
                let ch_s = sy1 - sy0;
                let span0 = cw_s.max(ch_s);
                let pad = (0.85 * span0 as f32).round() as usize + 16;
                let wx0 = sx0.saturating_sub(pad);
                let wy0 = sy0.saturating_sub(pad);
                let wx1 = (sx1 + pad).min(sw);
                let wy1 = (sy1 + pad).min(sh);
                let ww = wx1 - wx0;
                let wh = wy1 - wy0;
                let mut red = vec![false; ww * wh];
                let mut blu = vec![false; ww * wh];
                let mut pur = vec![false; ww * wh];
                let mut seed_w = vec![false; ww * wh];
                let mut other_u8 = vec![0u8; ww * wh];
                let mut any_other = false;
                let mut seed_cnt = 0usize;
                for y in wy0..wy1 {
                    let ly = y - wy0;
                    for x in wx0..wx1 {
                        let lx = x - wx0;
                        let s_idx = (y * sw + x) * 3;
                        let (rm, bm, pm) = seal_chroma_px(
                            small.data[s_idx] as i32,
                            small.data[s_idx + 1] as i32,
                            small.data[s_idx + 2] as i32,
                        );
                        let w_idx = ly * ww + lx;
                        red[w_idx] = rm;
                        blu[w_idx] = bm;
                        pur[w_idx] = pm;
                        if let Some(ref om) = owner_map {
                            let ov = om[y * sw + x];
                            if ov == id_v {
                                seed_w[w_idx] = true;
                                seed_cnt += 1;
                            } else if ov > 0 {
                                other_u8[w_idx] = 255;
                                any_other = true;
                            }
                        }
                    }
                }
                if owner_map.is_none() {
                    for y in sy0..sy1 {
                        let dy = (y - sy0) * bh / ch_s;
                        let ly = y - wy0;
                        for x in sx0..sx1 {
                            let dx = (x - sx0) * bw / cw_s;
                            if sub_t[dy * bw + dx] {
                                seed_w[ly * ww + (x - wx0)] = true;
                                seed_cnt += 1;
                            }
                        }
                    }
                }
                let other_guard = if any_other {
                    Some(dilate_rect_bin(&other_u8, ww, wh, 5, 5))
                } else {
                    None
                };
                let n_red = (0..ww * wh).filter(|&i| red[i] && seed_w[i]).count();
                let n_blu = (0..ww * wh).filter(|&i| blu[i] && seed_w[i]).count();
                let n_pur = (0..ww * wh).filter(|&i| pur[i] && seed_w[i]).count();
                let src_ink = if n_red >= n_blu && n_red >= n_pur {
                    &red
                } else if n_blu >= n_pur {
                    &blu
                } else {
                    &pur
                };
                let n_hit = n_red.max(n_blu).max(n_pur);
                if n_hit >= 12 && n_hit >= ((0.04 * seed_cnt.max(1) as f32) as usize) {
                    let mut ink_u8: Vec<u8> = src_ink.iter().map(|&v| u8::from(v) * 255).collect();
                    if let Some(ref og) = other_guard {
                        for i in 0..ww * wh {
                            if og[i] > 0 {
                                ink_u8[i] = 0;
                            }
                        }
                    }
                    let mut bridged = morph_close_bin(&ink_u8, ww, wh, 7, 7);
                    if let Some(ref og) = other_guard {
                        for i in 0..ww * wh {
                            if og[i] > 0 {
                                bridged[i] = 0;
                            }
                        }
                    }
                    let (nb, lab_b, _) = connected_components_8(&bridged, ww, wh);
                    let mut hits_b = vec![false; nb];
                    let mut any_hit = false;
                    for i in 0..ww * wh {
                        if seed_w[i] && lab_b[i] > 0 {
                            hits_b[lab_b[i] as usize] = true;
                            any_hit = true;
                        }
                    }
                    if any_hit {
                        let (mut gx0, mut gy0, mut gx1, mut gy1) = (ww, wh, 0usize, 0usize);
                        for y in 0..wh {
                            for x in 0..ww {
                                let i = y * ww + x;
                                let l = lab_b[i] as usize;
                                if ink_u8[i] > 0 && l > 0 && hits_b[l] {
                                    gx0 = gx0.min(x);
                                    gy0 = gy0.min(y);
                                    gx1 = gx1.max(x + 1);
                                    gy1 = gy1.max(y + 1);
                                }
                            }
                        }
                        if gx1 > gx0 && gy1 > gy0 {
                            let gx0_s = wx0 + gx0;
                            let gy0_s = wy0 + gy0;
                            let gx1_s = wx0 + gx1;
                            let gy1_s = wy0 + gy1;
                            let gw_c = gx1_s - gx0_s;
                            let gh_c = gy1_s - gy0_s;
                            let tol = ((0.32 * gw_c.max(gh_c) as f32) as usize).max(12);
                            let cx_s = 0.5 * (sx0 + sx1) as f32;
                            let cy_s = 0.5 * (sy0 + sy1) as f32;
                            let lim = 1.45 * span0 as f32;
                            let b_x0 = gx0_s.max(((cx_s - lim).round() as isize).max(0) as usize);
                            let b_y0 = gy0_s.max(((cy_s - lim).round() as isize).max(0) as usize);
                            let b_x1 = gx1_s.min(((cx_s + lim).round() as usize).min(sw));
                            let b_y1 = gy1_s.min(((cy_s + lim).round() as usize).min(sh));
                            sx0 = if sx0 + tol < gx0_s { sx0.min(b_x0).max(gx0_s.saturating_sub(2)) } else { sx0.min(b_x0) };
                            sy0 = if sy0 + tol < gy0_s { sy0.min(b_y0).max(gy0_s.saturating_sub(2)) } else { sy0.min(b_y0) };
                            sx1 = if sx1 > gx1_s + tol { sx1.max(b_x1).min((gx1_s + 2).min(sw)) } else { sx1.max(b_x1) };
                            sy1 = if sy1 > gy1_s + tol { sy1.max(b_y1).min((gy1_s + 2).min(sh)) } else { sy1.max(b_y1) };
                        }
                    }
                }
            }

            let tbx0 = (((sx0 as f32 - 2.0) / f).round() as i32).max(0);
            let tby0 = (((sy0 as f32 - 2.0) / f).round() as i32).max(0);
            let tbx1 = (((sx1 as f32 + 2.0) / f).round() as i32).min(w_big as i32);
            let tby1 = (((sy1 as f32 + 2.0) / f).round() as i32).min(h_big as i32);
            let ms = 0.16 * (sx1.saturating_sub(sx0)).max(sy1.saturating_sub(sy0)) as f32 + 4.0;
            let fx0 = ((sx0 as f32 - ms) / f).round() as i32;
            let fy0 = ((sy0 as f32 - ms) / f).round() as i32;
            let fx1 = ((sx1 as f32 + ms) / f).round() as i32;
            let fy1 = ((sy1 as f32 + ms) / f).round() as i32;
            let side = (fx1 - fx0).max(fy1 - fy0);
            if side <= 6 || (is_color && side > max_side_px) {
                continue;
            }
            let cx = (fx0 + fx1) / 2;
            let cy = (fy0 + fy1) / 2;
            let bx0 = cx - side / 2;
            let by0 = cy - side / 2;
            let bx1 = bx0 + side;
            let by1 = by0 + side;
            let xa = bx0.max(0);
            let ya = by0.max(0);
            let xb = bx1.min(w_big as i32);
            let yb = by1.min(h_big as i32);
            if xa >= xb || ya >= yb || tbx0 >= tbx1 || tby0 >= tby1 {
                continue;
            }
            let su = side as usize;
            let mut canvas = vec![255u8; su * su * 3];
            for py in ya..yb {
                for px in xa..xb {
                    let src_idx = (py as usize * w_big + px as usize) * 3;
                    let dst_idx = ((py - by0) as usize * su + (px - bx0) as usize) * 3;
                    canvas[dst_idx..dst_idx + 3].copy_from_slice(&rgb.data[src_idx..src_idx + 3]);
                }
            }
            let crop_img = RgbImage { w: su, h: su, data: canvas };
            let crop_128 = if su >= 128 {
                resize_area_rgb(&crop_img, 128, 128)
            } else {
                resize_bicubic_rgb(&crop_img, 128, 128)
            };
            if is_red_decoy_crop(&crop_128) {
                continue;
            }
            let mut has_chr = false;
            if is_color && sy1 > sy0 && sx1 > sx0 {
                let mut chr_cnt = 0usize;
                for yy in sy0.min(sh)..sy1.min(sh) {
                    for xx in sx0.min(sw)..sx1.min(sw) {
                        let idx = (yy * sw + xx) * 3;
                        let (rm, bm, pm) = seal_chroma_px(
                            small.data[idx] as i32,
                            small.data[idx + 1] as i32,
                            small.data[idx + 2] as i32,
                        );
                        if rm || bm || pm {
                            chr_cnt += 1;
                        }
                    }
                }
                has_chr = chr_cnt >= 16;
            }
            items.push(CandItem {
                box_px: [tbx0, tby0, tbx1, tby1],
                score: (sc * 1000.0).round() / 1000.0,
                orig_side: su,
                is_chroma: has_chr,
                kakuin: false,
                crop_img,
                crop_128,
                p_seal: 0.0,
            });
        }
        if items.is_empty() || self.s3.is_empty() {
            return Ok(Vec::new());
        }

        let base_crops: Vec<RgbImage> = items.iter().map(|it| it.crop_img.clone()).collect();
        let p_init = self.score_s3_crops(&base_crops, None, None)?;
        for (it, pv) in items.iter_mut().zip(p_init) {
            it.p_seal = pv;
        }

        // Re-check faint vermilion, edge wariin, and small/low-DPI seals
        let mut recheck_idx = Vec::new();
        let mut recheck_crops = Vec::new();
        let max_wari_span = (0.18 * w_big.max(h_big) as f32) as i32;
        for (idx, it) in items.iter().enumerate() {
            if it.p_seal >= self.p_sure {
                continue;
            }
            let boosted_opt = boost_faint_vermilion(&it.crop_img);
            let wari_src = boosted_opt.as_ref().unwrap_or(&it.crop_img);
            if let Some(ref b_im) = boosted_opt {
                recheck_idx.push(idx);
                recheck_crops.push(b_im.clone());
            }
            let bx_w = it.box_px[2] - it.box_px[0];
            let bx_h = it.box_px[3] - it.box_px[1];
            if it.is_chroma && bx_w.max(bx_h) <= max_wari_span {
                if let Some(wari) = edge_wariin_crop(wari_src, it.box_px, w_big as i32, h_big as i32) {
                    recheck_idx.push(idx);
                    recheck_crops.push(wari);
                }
            }
            if it.orig_side <= 108 && (it.p_seal >= 0.08 || (it.is_chroma && it.p_seal >= 0.025)) {
                let bl = gaussian_blur_rgb_sigma(&it.crop_128, 1.6);
                let mut sharp = vec![0u8; 128 * 128 * 3];
                for i in 0..sharp.len() {
                    let v = 1.95 * it.crop_128.data[i] as f32 - 0.95 * bl.data[i] as f32;
                    sharp[i] = v.round().clamp(0.0, 255.0) as u8;
                }
                recheck_idx.push(idx);
                recheck_crops.push(RgbImage { w: 128, h: 128, data: sharp });
            }
        }
        if !recheck_crops.is_empty() {
            let min_t: Vec<f32> = recheck_idx
                .iter()
                .map(|&idx| self.p_cand.max(items[idx].p_seal))
                .collect();
            let p_alt = self.score_s3_crops(&recheck_crops, None, Some(&min_t))?;
            for (idx, pv) in recheck_idx.into_iter().zip(p_alt) {
                if pv > items[idx].p_seal {
                    items[idx].p_seal = pv;
                }
            }
        }

        let mut cands_ok = Vec::new();
        for mut it in items {
            it.kakuin = it.is_chroma && it.p_seal >= 0.18 && is_closed_square_kakuin(&it.crop_128);
            if it.p_seal >= self.p_cand
                || it.kakuin
                || (it.is_chroma && it.orig_side <= 68 && it.score >= 0.88)
            {
                cands_ok.push(it);
            }
        }
        if cands_ok.is_empty() {
            return Ok(Vec::new());
        }

        cands_ok.sort_by(|a, b| {
            (b.p_seal >= self.p_sure || b.kakuin)
                .cmp(&(a.p_seal >= self.p_sure || a.kakuin))
                .then_with(|| b.p_seal.total_cmp(&a.p_seal))
                .then_with(|| b.score.total_cmp(&a.score))
        });
        let mut kept: Vec<CandItem> = Vec::with_capacity(cands_ok.len());
        for o in cands_ok {
            let a = o.box_px;
            let aa = ((a[2] - a[0]).max(0) as f32 * (a[3] - a[1]).max(0) as f32).max(1.0);
            let mut drop = false;
            for k in &kept {
                let b = k.box_px;
                let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0) as f32;
                let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0) as f32;
                let inter = iw * ih;
                let ab = ((b[2] - b[0]).max(0) as f32 * (b[3] - b[1]).max(0) as f32).max(1.0);
                if inter / (aa + ab - inter) > 0.50 || (inter / aa > 0.78 && ab <= 3.2 * aa) {
                    drop = true;
                    break;
                }
            }
            if !drop {
                kept.push(o);
            }
        }

        let nk = kept.len();
        let pl128 = 128 * 128;
        let mut x2 = vec![0.0f32; nk * 3 * pl128];
        for (k, it) in kept.iter().enumerate() {
            for y in 0..128 {
                for col in 0..128 {
                    let s = (y * 128 + col) * 3;
                    let d = k * 3 * pl128 + y * 128 + col;
                    x2[d] = it.crop_128.data[s] as f32 * inv255;
                    x2[d + pl128] = it.crop_128.data[s + 1] as f32 * inv255;
                    x2[d + 2 * pl128] = it.crop_128.data[s + 2] as f32 * inv255;
                }
            }
        }
        let ink_out = &self.s2.run_f32(&x2, &[nk as i64, 3, 128, 128])?[0];
        let mut nms_kept = Vec::with_capacity(nk);
        for (k, mut it) in kept.into_iter().enumerate() {
            let a = &ink_out.data[k * pl128..(k + 1) * pl128];
            let strong = a.iter().filter(|&&v| v > 0.7).count() as f32 / pl128 as f32;
            let level = i32::from(strong >= 0.01) + i32::from(strong >= 0.015 && it.score >= 0.7);
            let mono_sure = it.score >= 0.80 && strong >= 0.020 && it.p_seal >= 0.68;
            let small_chroma_sure = it.is_chroma
                && ((it.score >= 0.58 && strong >= 0.042 && it.p_seal >= 0.55)
                    || (it.orig_side <= 68 && it.score >= 0.88 && strong >= 0.055));
            if it.kakuin && it.p_seal < 0.80 {
                it.p_seal = it.p_seal.max(0.82);
            } else if small_chroma_sure && it.p_seal < self.p_cand {
                it.p_seal = it.p_seal.max(0.55);
            }
            if it.p_seal < self.p_cand && !small_chroma_sure && !it.kakuin {
                continue;
            }
            let sure = it.p_seal >= self.p_sure || mono_sure || small_chroma_sure || it.kakuin;
            let mut clean_rgb = vec![255u8; pl128 * 3];
            for i in 0..pl128 {
                let g = (255.0 - a[i].clamp(0.0, 1.0) * 255.0) as u8;
                clean_rgb[i * 3] = 255;
                clean_rgb[i * 3 + 1] = g;
                clean_rgb[i * 3 + 2] = g;
            }
            nms_kept.push(SealResult {
                box_px: it.box_px,
                score: it.score,
                level,
                p_seal: (it.p_seal * 1000.0).round() / 1000.0,
                sure,
                crop: encode_rgb_png_b64(128, 128, &it.crop_128.data),
                clean: encode_rgb_png_b64(128, 128, &clean_rgb),
            });
        }
        Ok(nms_kept)
    }

    pub fn oriented(&self, rgb: &RgbImage, side: bool, up: bool) -> Result<Vec<SealResult>, String> {
        let h0 = rgb.h as i32;
        let w0 = rgb.w as i32;
        let k = usize::from(side) + if up { 2 } else { 0 };
        let rot_owned = if k > 0 { Some(rot90_rgb(rgb, k)) } else { None };
        let rot_ref = rot_owned.as_ref().unwrap_or(rgb);
        let mut out = self.detect(rot_ref)?;
        for o in &mut out {
            let mut b = o.box_px;
            for j in (1..=k).rev() {
                let wp = if (j - 1) % 2 == 0 { w0 } else { h0 };
                b = [wp - b[3], b[0], wp - b[1], b[2]];
            }
            o.box_px = b;
        }
        Ok(out)
    }
}
