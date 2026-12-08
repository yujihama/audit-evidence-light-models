use crate::imgproc::{
    connected_components_8, resize_area_rgb, rot90_rgb, RgbImage,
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

    pub fn detect(&self, rgb: &RgbImage) -> Result<Vec<SealResult>, String> {
        let h_big = rgb.h;
        let w_big = rgb.w;
        let f = self.long_side as f32 / (h_big.max(w_big).max(1) as f32);
        let sw = ((w_big as f32 * f) as usize).max(1);
        let sh = ((h_big as f32 * f) as usize).max(1);
        let small = resize_area_rgb(rgb, sw, sh);
        let hp = (sh + 31) / 32 * 32;
        let wp = (sw + 31) / 32 * 32;
        let mut x = vec![1.0f32; 3 * hp * wp];
        let plane = hp * wp;
        let inv255 = 1.0f32 / 255.0f32;
        for y in 0..sh {
            for col in 0..sw {
                let s = (y * sw + col) * 3;
                let d = y * wp + col;
                x[d] = small.data[s] as f32 * inv255;
                x[plane + d] = small.data[s + 1] as f32 * inv255;
                x[2 * plane + d] = small.data[s + 2] as f32 * inv255;
            }
        }
        let out_s1 = &self.s1.run_f32(&x, &[1, 3, hp as i64, wp as i64])?[0];
        let mh = out_s1.shape[2] as usize;
        let mw = out_s1.shape[3] as usize;
        let p = &out_s1.data;

        let mask1: Vec<u8> = p.iter().map(|&v| u8::from(v > self.th)).collect();
        let (n1, lab1, st1) = connected_components_8(&mask1, mw, mh);
        let mut cand: Vec<(Vec<usize>, [i32; 5])> = Vec::new();
        let mut groups1: Vec<Vec<usize>> = vec![Vec::new(); n1];
        for (idx, &l) in lab1.iter().enumerate() {
            if l > 0 {
                groups1[l as usize].push(idx);
            }
        }
        for k in 1..n1 {
            cand.push((std::mem::take(&mut groups1[k]), st1[k]));
        }

        if self.th_lo > 0.0 {
            let mask2: Vec<u8> = p.iter().map(|&v| u8::from(v > self.th_lo)).collect();
            let (n2, lab2, st2) = connected_components_8(&mask2, mw, mh);
            let mut hit = vec![false; n2];
            for (idx, &v) in p.iter().enumerate() {
                if v > self.th {
                    let l2 = lab2[idx] as usize;
                    if l2 > 0 {
                        hit[l2] = true;
                    }
                }
            }
            let mut groups2: Vec<Vec<usize>> = vec![Vec::new(); n2];
            for (idx, &l) in lab2.iter().enumerate() {
                if l > 0 && !hit[l as usize] {
                    groups2[l as usize].push(idx);
                }
            }
            for k in 1..n2 {
                if !hit[k] {
                    cand.push((std::mem::take(&mut groups2[k]), st2[k]));
                }
            }
        }

        struct CandItem {
            box_px: [i32; 4],
            score: f32,
            crop_128: RgbImage,
            p_seal: f32,
        }
        let mut items = Vec::new();
        for (pixels, st) in cand {
            let [x0, y0, bw, bh, area] = st;
            if area < 12 || bw < 4 || bh < 3 {
                continue;
            }
            let sc: f32 = pixels.iter().map(|&i| p[i]).sum::<f32>() / pixels.len().max(1) as f32;
            let m = 0.16 * bw.max(bh) as f32 + 1.0;
            let fx0 = ((x0 as f32 - m) * 4.0 / f) as i32;
            let fy0 = ((y0 as f32 - m) * 4.0 / f) as i32;
            let fx1 = (((x0 + bw) as f32 + m) * 4.0 / f) as i32;
            let fy1 = (((y0 + bh) as f32 + m) * 4.0 / f) as i32;
            let side = (fx1 - fx0).max(fy1 - fy0);
            if side <= 0 {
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
            if xa >= xb || ya >= yb {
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
            let crop_img = RgbImage {
                w: su,
                h: su,
                data: canvas,
            };
            let crop_128 = resize_area_rgb(&crop_img, 128, 128);
            items.push(CandItem {
                box_px: [xa, ya, xb, yb],
                score: (sc * 1000.0).round() / 1000.0,
                crop_128,
                p_seal: 0.0,
            });
        }
        if items.is_empty() || self.s3.is_empty() {
            return Ok(Vec::new());
        }

        let n_items = items.len();
        let mut p_acc = vec![0.0f32; n_items];
        for checker in &self.s3 {
            let r = checker.res;
            let pl = r * r;
            let mut x3 = vec![0.0f32; n_items * 3 * pl];
            for (k, it) in items.iter().enumerate() {
                let im_r = if r == 128 {
                    it.crop_128.clone()
                } else {
                    resize_area_rgb(&it.crop_128, r, r)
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
            let pout = &checker.sess.run_f32(&x3, &[n_items as i64, 3, r as i64, r as i64])?[0];
            for k in 0..n_items {
                p_acc[k] += pout.data[k];
            }
        }
        let n_s3 = self.s3.len() as f32;
        let mut kept = Vec::new();
        for (k, mut it) in items.into_iter().enumerate() {
            let ps = ((p_acc[k] / n_s3) * 1000.0).round() / 1000.0;
            if ps >= self.p_cand {
                it.p_seal = ps;
                kept.push(it);
            }
        }
        if kept.is_empty() {
            return Ok(Vec::new());
        }

        // Run s2 cleaner on kept candidates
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
        let mut out = Vec::with_capacity(nk);
        for (k, it) in kept.into_iter().enumerate() {
            let a = &ink_out.data[k * pl128..(k + 1) * pl128];
            let strong = a.iter().filter(|&&v| v > 0.7).count() as f32 / pl128 as f32;
            let level = i32::from(strong >= 0.01) + i32::from(strong >= 0.015 && it.score >= 0.7);
            let mut clean_rgb = vec![255u8; pl128 * 3];
            for i in 0..pl128 {
                let g = (255.0 - a[i].clamp(0.0, 1.0) * 255.0) as u8;
                clean_rgb[i * 3] = 255;   // R = 255 (red ink on white!)
                clean_rgb[i * 3 + 1] = g; // G = g
                clean_rgb[i * 3 + 2] = g; // B = g
            }
            out.push(SealResult {
                box_px: it.box_px,
                score: it.score,
                level,
                p_seal: it.p_seal,
                sure: it.p_seal >= self.p_sure,
                crop: encode_rgb_png_b64(128, 128, &it.crop_128.data),
                clean: encode_rgb_png_b64(128, 128, &clean_rgb),
            });
        }
        Ok(out)
    }

    pub fn oriented(&self, rgb: &RgbImage, side: bool, up: bool) -> Result<Vec<SealResult>, String> {
        let h0 = rgb.h as i32;
        let w0 = rgb.w as i32;
        let k = usize::from(side) + if up { 2 } else { 0 };
        let rot = if k > 0 { rot90_rgb(rgb, k) } else { rgb.clone() };
        let mut out = self.detect(&rot)?;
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
