use crate::det::Quad;
use crate::imgproc::{
    copy_make_border_const, copy_make_border_replicate, get_perspective_transform, median_u8,
    otsu_threshold, polar, resize_area_u8, rot90_u8, warp_perspective_bilinear_replicate, GrayImage,
};
use crate::npz::load_npz;
use crate::ort_api::Session;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

pub fn tidy(img: &GrayImage) -> GrayImage {
    let h = img.h;
    let w = img.w;
    if h < 10 || w < 10 {
        return img.clone();
    }
    let thr = otsu_threshold(&img.data).min(200);
    let b: Vec<bool> = img.data.iter().map(|&v| v < thr).collect();
    let n_true = b.iter().filter(|&&v| v).count();
    if n_true == 0 || n_true == b.len() {
        return img.clone();
    }
    let k = (0.3 * h as f32).floor().max(1.0) as usize;
    let mut rows = vec![false; h];
    for y in 0..h {
        if !(y >= k && y < h.saturating_sub(k)) {
            let row = &b[y * w..(y + 1) * w];
            let cnt = row.iter().filter(|&&v| v).count();
            if cnt as f32 > 0.75 * w as f32
                && (row[0] || row[1])
                && (row[w - 2] || row[w - 1])
            {
                rows[y] = true;
            }
        }
    }
    let mut cols = vec![false; w];
    if w >= (1.6 * h as f32) as usize {
        let k2 = (0.15 * w as f32).floor().max(1.0) as usize;
        for x in 0..w {
            if !(x >= k2 && x < w.saturating_sub(k2)) {
                let mut cnt = 0usize;
                for y in 0..h {
                    if b[y * w + x] {
                        cnt += 1;
                    }
                }
                if cnt as f32 > 0.92 * h as f32
                    && (b[x] || b[w + x])
                    && (b[(h - 2) * w + x] || b[(h - 1) * w + x])
                {
                    cols[x] = true;
                }
            }
        }
    }
    let any_r = rows.iter().any(|&v| v);
    let any_c = cols.iter().any(|&v| v);
    if !any_r && !any_c {
        return img.clone();
    }
    let bg_vals: Vec<u8> = img
        .data
        .iter()
        .zip(b.iter())
        .filter(|(_, &dark)| !dark)
        .map(|(&v, _)| v)
        .collect();
    let bg = median_u8(&bg_vals).round().clamp(0.0, 255.0) as u8;
    let mut data = img.data.clone();
    if any_r {
        let mut dil_r = vec![false; h];
        for y in 0..h {
            dil_r[y] = rows[y] || (y > 0 && rows[y - 1]) || (y + 1 < h && rows[y + 1]);
            if dil_r[y] {
                for x in 0..w {
                    data[y * w + x] = bg;
                }
            }
        }
    }
    if any_c {
        let mut dil_c = vec![false; w];
        for x in 0..w {
            dil_c[x] = cols[x] || (x > 0 && cols[x - 1]) || (x + 1 < w && cols[x + 1]);
            if dil_c[x] {
                for y in 0..h {
                    data[y * w + x] = bg;
                }
            }
        }
    }
    GrayImage { w, h, data }
}

fn finish_crop(img: &GrayImage) -> GrayImage {
    let a = tidy(img);
    let nw = ((a.w as f32 * 32.0 / a.h as f32).round() as usize).clamp(16, 1600);
    resize_area_u8(&a, nw, 32)
}

pub fn warp_quad(g: &GrayImage, q: &Quad, short_pad: bool) -> Option<(GrayImage, f32, f32)> {
    let dx0 = q[1][0] - q[0][0];
    let dy0 = q[1][1] - q[0][1];
    let dx1 = q[2][0] - q[3][0];
    let dy1 = q[2][1] - q[3][1];
    let dx2 = q[3][0] - q[0][0];
    let dy2 = q[3][1] - q[0][1];
    let dx3 = q[2][0] - q[1][0];
    let dy3 = q[2][1] - q[1][1];
    let w = dx0.hypot(dy0).max(dx1.hypot(dy1));
    let h = dx2.hypot(dy2).max(dx3.hypot(dy3));
    if h < 6.0 || w < 6.0 {
        return None;
    }
    let pad = 0.08 * if short_pad { w.min(h) } else { h };
    let ow = (w + 2.0 * pad) as i32;
    let oh = (h + 2.0 * pad) as i32;
    if ow < 1 || oh < 1 {
        return None;
    }
    let (ow, oh) = (ow as usize, oh as usize);
    if dy0.abs() < 0.05 && dy1.abs() < 0.05 && dx2.abs() < 0.05 && dx3.abs() < 0.05 && dx0 > 0.0 && dy2 > 0.0 {
        let sx = q[0][0] - pad;
        let sy = q[0][1] - pad;
        let ix = sx.round() as i32;
        let iy = sy.round() as i32;
        if (sx - ix as f32).abs() < 0.15
            && (sy - iy as f32).abs() < 0.15
            && (w - (ow as f32 - 2.0 * pad)).abs() < 0.5
        {
            let cx0 = ix.max(0).min(g.w as i32) as usize;
            let cy0 = iy.max(0).min(g.h as i32) as usize;
            let cx1 = (ix + ow as i32).max(0).min(g.w as i32) as usize;
            let cy1 = (iy + oh as i32).max(0).min(g.h as i32) as usize;
            if cx1 > cx0 && cy1 > cy0 {
                let sub = g.crop_rect(cx0, cy0, cx1, cy1);
                let top = (cy0 as i32 - iy) as usize;
                let bot = ((iy + oh as i32) - cy1 as i32) as usize;
                let left = (cx0 as i32 - ix) as usize;
                let right = ((ix + ow as i32) - cx1 as i32) as usize;
                if top > 0 || bot > 0 || left > 0 || right > 0 {
                    return Some((copy_make_border_replicate(&sub, top, bot, left, right), w, h));
                }
                return Some((sub, w, h));
            }
        }
    }

    let m = pad.ceil() as i32 + 2;
    let x0 = (q.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min).floor() as i32 - m).max(0);
    let y0 = (q.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor() as i32 - m).max(0);
    let x1 = (q.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32 + m + 1).min(g.w as i32);
    let y1 = (q.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32 + m + 1).min(g.h as i32);
    let dst = [
        [pad, pad],
        [w + pad, pad],
        [w + pad, h + pad],
        [pad, h + pad],
    ];
    if x1 > x0 && y1 > y0 {
        let sub = g.crop_rect(x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        let mut ql = *q;
        for pt in &mut ql {
            pt[0] -= x0 as f32;
            pt[1] -= y0 as f32;
        }
        if let Some(hm) = get_perspective_transform(ql, dst) {
            return Some((warp_perspective_bilinear_replicate(&sub, &hm, ow, oh), w, h));
        }
    }
    let hm = get_perspective_transform(*q, dst)?;
    Some((warp_perspective_bilinear_replicate(g, &hm, ow, oh), w, h))
}

pub fn is_tall(q: &Quad) -> bool {
    let w = (q[1][0] - q[0][0]).hypot(q[1][1] - q[0][1])
        .max((q[2][0] - q[3][0]).hypot(q[2][1] - q[3][1]));
    let h = (q[3][0] - q[0][0]).hypot(q[3][1] - q[0][1])
        .max((q[2][0] - q[1][0]).hypot(q[2][1] - q[1][1]));
    h > 1.6 * w && h > 48.0
}

pub fn crop(g: &GrayImage, q: &Quad, pol: &str, short_pad: bool) -> Option<GrayImage> {
    let (mut a, w, h) = warp_quad(g, q, short_pad)?;
    if h > 1.6 * w && h > 48.0 {
        // CV_ROTATE_90_COUNTERCLOCKWISE == np.rot90(a, 1)
        a = rot90_u8(&a, 1);
    }
    Some(finish_crop(&polar(&a, pol)))
}

pub fn restack(a: &GrayImage) -> Option<GrayImage> {
    let t = otsu_threshold(&a.data);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut row_ink = vec![0.0f32; a.h];
    for y in 0..a.h {
        let mut has_y = false;
        for x in 0..a.w {
            if a.data[y * a.w + x] < t {
                has_y = true;
            }
        }
        if has_y {
            ys.push(y);
        }
    }
    for x in 0..a.w {
        let mut has_x = false;
        for y in 0..a.h {
            if a.data[y * a.w + x] < t {
                has_x = true;
                break;
            }
        }
        if has_x {
            xs.push(x);
        }
    }
    if xs.len() < 3 || ys.len() < 3 {
        return None;
    }
    let x0 = xs[0];
    let x1 = *xs.last().unwrap() + 1;
    let top = ys[0];
    let bot = *ys.last().unwrap() + 1;
    let p = x1 - x0;
    if p < 4 || ((bot - top) as f32) < 1.6 * p as f32 {
        return None;
    }
    for y in 0..a.h {
        let mut cnt = 0usize;
        for x in x0..x1 {
            if a.data[y * a.w + x] < t {
                cnt += 1;
            }
        }
        row_ink[y] = cnt as f32;
    }
    let mut cuts = vec![top];
    let mut y = top;
    while (bot - y) as f32 > 1.4 * p as f32 {
        let lo = (y as f32 + 0.65 * p as f32) as usize;
        let hi = ((bot as i32 - 1) as f32).min(y as f32 + 1.3 * p as f32) as usize;
        if lo > hi {
            break;
        }
        let mut best_y = lo;
        let mut best_sc = f32::INFINITY;
        for c in lo..=hi {
            let sc = row_ink[c] * 4.0 + ((c as f32 - (y + p) as f32).abs() / p as f32);
            if sc < best_sc {
                best_sc = sc;
                best_y = c;
            }
        }
        y = best_y;
        cuts.push(y);
    }
    cuts.push(bot);
    let bg = median_u8(&a.data).round().clamp(0.0, 255.0) as u8;
    let sep_w = (p / 12).max(1);
    let mut cells: Vec<GrayImage> = Vec::new();
    for pair in cuts.windows(2) {
        let sub = a.crop_rect(x0, pair[0], x1, pair[1]);
        if sub.h < 2 {
            continue;
        }
        let c = if sub.h < p {
            let d = p - sub.h;
            copy_make_border_const(&sub, d / 2, d - d / 2, 0, 0, bg)
        } else if sub.h > p {
            resize_area_u8(&sub, p, p)
        } else {
            sub
        };
        cells.push(c);
    }
    if cells.is_empty() {
        return None;
    }
    let total_w = cells.len() * (p + sep_w);
    let mut concat = GrayImage::new(total_w, p, bg);
    let mut cur_x = 0usize;
    for cell in &cells {
        for r in 0..p {
            let dst = r * total_w + cur_x;
            let src = r * cell.w;
            concat.data[dst..dst + cell.w].copy_from_slice(&cell.data[src..src + cell.w]);
        }
        cur_x += p + sep_w;
    }
    Some(copy_make_border_const(&concat, 2, 2, 2, 2, bg))
}

pub fn crop_restack(g: &GrayImage, q: &Quad, pol: &str) -> Option<GrayImage> {
    if !is_tall(q) {
        return None;
    }
    let (a, _, _) = warp_quad(g, q, true)?;
    let st = restack(&polar(&a, pol))?;
    Some(finish_crop(&st))
}

pub fn fix_vertical(s: &str) -> String {
    let cs: Vec<char> = s.chars().collect();
    let is_kata = |c: char| ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー';
    let is_alnum = |c: char| c.is_ascii_alphanumeric();
    let mut out = Vec::with_capacity(cs.len());
    for i in 0..cs.len() {
        let c = cs[i];
        let prev_kata = i > 0 && is_kata(cs[i - 1]);
        let next = cs.get(i + 1).copied();
        if prev_kata && (c == 'I' || c == 'l' || c == '|') && !next.map_or(false, is_alnum) {
            out.push('ー');
        } else if prev_kata && c == '1' && next.map_or(true, is_kata) {
            out.push('ー');
        } else {
            out.push(c);
        }
    }
    out.into_iter().collect()
}

pub struct SparseHead {
    pub w_t: Vec<f32>, // [nc, emb] row-major as stored in npz["W"]
    pub b: Vec<f32>,   // [nc]
    pub tau: f32,
    pub nc: usize,
    #[allow(dead_code)]
    pub emb: usize,
}

#[derive(Clone)]
pub struct TopKItem {
    pub ids: Vec<usize>,
    pub logps: Vec<f32>,
    pub p1: f32,
}

#[allow(dead_code)]
pub struct LineOutput {
    pub text: String,
    pub conf: f32,
    pub raw_ids: Vec<usize>,
    pub raw_probs: Vec<f32>,
    pub margin: f32,
    pub topk: Option<Vec<TopKItem>>,
}

pub struct LineReader {
    pub sess: Arc<Session>,
    pub chars: Vec<char>,
    pub head: Option<SparseHead>,
}

impl LineReader {
    pub fn load(sess: Arc<Session>, onnx_path: &Path) -> Result<Self, String> {
        let dir = onnx_path.parent().ok_or("No parent dir for onnx")?;
        let chars_str = std::fs::read_to_string(dir.join("chars.txt"))
            .map_err(|e| format!("Failed reading chars.txt in {}: {e}", dir.display()))?;
        let chars: Vec<char> = chars_str.trim_end_matches('\n').chars().collect();
        let onames = sess.output_names();
        let head = if onames == ["emb", "zb"] {
            let head_name = sess.custom_meta("head").unwrap_or_else(|| "line_head.npz".into());
            let npz = load_npz(&dir.join(&head_name))?;
            let w_arr = npz.get("W").ok_or("Missing W in npz")?;
            let b_arr = npz.get("b").ok_or("Missing b in npz")?;
            let tau = sess
                .custom_meta("tau")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or_else(|| npz.get("tau").and_then(|t| t.data.first().copied()).unwrap_or(0.0));
            let nc = w_arr.shape[0];
            let emb = w_arr.shape[1];
            Some(SparseHead {
                w_t: w_arr.data.clone(),
                b: b_arr.data.clone(),
                tau,
                nc,
                emb,
            })
        } else {
            None
        };
        Ok(Self { sess, chars, head })
    }

    pub fn run(&self, crops: &[GrayImage], return_margin: bool, return_topk: usize) -> Result<Vec<LineOutput>, String> {
        let n_crops = crops.len();
        if n_crops == 0 {
            return Ok(Vec::new());
        }
        let widths: Vec<usize> = crops.iter().map(|c| c.w).collect();
        let mut order_: Vec<usize> = (0..n_crops).collect();
        order_.sort_by_key(|&i| widths[i]);
        let pad = if self.head.is_some() { 8usize } else { 0usize };
        const PIX_BUDGET: usize = 32768;
        const MAX_B: usize = 64;
        const MAX_WASTE: f64 = 0.16;

        let mut buckets: Vec<(Vec<usize>, usize)> = Vec::new();
        let mut idx = 0usize;
        while idx < n_crops {
            let s = idx;
            let mut sum_w = widths[order_[idx]];
            let mut w_cur = (sum_w + pad + 15) / 16 * 16;
            idx += 1;
            while idx < n_crops && (idx - s) < MAX_B {
                let wi = widths[order_[idx]];
                let nw = (wi + pad + 15) / 16 * 16;
                let cnt = idx - s + 1;
                if cnt * nw > PIX_BUDGET {
                    break;
                }
                if nw > w_cur && cnt >= 4 && ((cnt * nw - (sum_w + wi)) as f64) > MAX_WASTE * ((sum_w + wi) as f64) {
                    break;
                }
                sum_w += wi;
                w_cur = nw;
                idx += 1;
            }
            buckets.push((order_[s..idx].to_vec(), w_cur));
        }

        let mut results: Vec<Option<LineOutput>> = (0..n_crops).map(|_| None).collect();
        let inv255 = 1.0f32 / 255.0f32;

        for (ids, w) in buckets {
            let bs = ids.len();
            let mut x = vec![1.0f32; bs * 32 * w];
            for (k, &i) in ids.iter().enumerate() {
                let c = &crops[i];
                for r in 0..32 {
                    let dst = (k * 32 + r) * w;
                    let src = r * c.w;
                    for col in 0..c.w {
                        x[dst + col] = c.data[src + col] as f32 * inv255;
                    }
                }
            }
            let outs = self.sess.run_f32(&x, &[bs as i64, 1, 32, w as i64])?;
            let (lg_all, pm_all, mg_all, topk_cache, t_len) = if let Some(head) = &self.head {
                let f_out = &outs[0]; // [bs, E, T]
                let zb_out = &outs[1]; // [bs, T]
                let emb_dim = f_out.shape[1] as usize;
                let t_len = f_out.shape[2] as usize;
                let mut lg = vec![0usize; bs * t_len];
                let mut pm = vec![1.0f32; bs * t_len];
                let mut mg = if return_margin { vec![1e9f32; bs * t_len] } else { Vec::new() };

                let mut act_coords = Vec::new();
                for k in 0..bs {
                    let wi = widths[ids[k]];
                    let n_lim = ((wi * t_len + w - 1) / w + 1).min(t_len);
                    for t in 0..n_lim {
                        if zb_out.data[k * t_len + t] > head.tau {
                            act_coords.push((k, t));
                        }
                    }
                }

                let n_act = act_coords.len();
                let mut cache_opt: Option<(Vec<f32>, Vec<f32>, Vec<i32>)> = None;
                if n_act > 0 {
                    let mut f_act = vec![0.0f32; n_act * emb_dim];
                    for (r, &(k, t)) in act_coords.iter().enumerate() {
                        for c in 0..emb_dim {
                            f_act[r * emb_dim + c] = f_out.data[(k * emb_dim + c) * t_len + t];
                        }
                    }
                    let mut z = vec![0.0f32; n_act * head.nc];
                    // f_act [n_act, emb_dim] @ W^T [emb_dim, nc]
                    unsafe {
                        matrixmultiply::sgemm(
                            n_act,
                            emb_dim,
                            head.nc,
                            1.0,
                            f_act.as_ptr(),
                            emb_dim as isize,
                            1,
                            head.w_t.as_ptr(),
                            1,
                            emb_dim as isize,
                            0.0,
                            z.as_mut_ptr(),
                            head.nc as isize,
                            1,
                        );
                    }
                    let mut lse_vec = if return_topk > 0 { vec![0.0f32; n_act] } else { Vec::new() };
                    let mut act_map = if return_topk > 0 { vec![-1i32; bs * t_len] } else { Vec::new() };
                    for (r, &(k, t)) in act_coords.iter().enumerate() {
                        let row = &mut z[r * head.nc..(r + 1) * head.nc];
                        let mut mx1 = f32::NEG_INFINITY;
                        let mut mx2 = f32::NEG_INFINITY;
                        let mut argmax = 0usize;
                        for (c, v) in row.iter_mut().enumerate() {
                            *v += head.b[c];
                            if *v > mx1 {
                                mx2 = mx1;
                                mx1 = *v;
                                argmax = c;
                            } else if *v > mx2 {
                                mx2 = *v;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for &v in row.iter() {
                            let d = v - mx1;
                            if d > -20.0 {
                                sum_e += d.exp();
                            }
                        }
                        let idx_flat = k * t_len + t;
                        lg[idx_flat] = argmax;
                        pm[idx_flat] = 1.0f32 / sum_e;
                        if return_margin {
                            mg[idx_flat] = mx1 - mx2;
                        }
                        if return_topk > 0 {
                            lse_vec[r] = mx1 + sum_e.ln();
                            act_map[idx_flat] = r as i32;
                        }
                    }
                    if return_topk > 0 {
                        cache_opt = Some((z, lse_vec, act_map));
                    }
                }
                (lg, pm, mg, cache_opt, t_len)
            } else {
                // Full-logit model [bs, nc, T]
                let raw = &outs[0];
                let nc = raw.shape[1] as usize;
                let t_len = raw.shape[2] as usize;
                let mut lg = vec![0usize; bs * t_len];
                let mut pm = vec![1.0f32; bs * t_len];
                let mut mg = if return_margin { vec![1e9f32; bs * t_len] } else { Vec::new() };
                for k in 0..bs {
                    let wi = widths[ids[k]];
                    let n_lim = ((wi * t_len + w - 1) / w + 1).min(t_len);
                    for t in 0..n_lim {
                        let mut mx1 = f32::NEG_INFINITY;
                        let mut mx2 = f32::NEG_INFINITY;
                        let mut argmax = 0usize;
                        for c in 0..nc {
                            let v = raw.data[(k * nc + c) * t_len + t];
                            if v > mx1 {
                                mx2 = mx1;
                                mx1 = v;
                                argmax = c;
                            } else if v > mx2 {
                                mx2 = v;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for c in 0..nc {
                            let d = raw.data[(k * nc + c) * t_len + t] - mx1;
                            if d > -20.0 {
                                sum_e += d.exp();
                            }
                        }
                        lg[k * t_len + t] = argmax;
                        pm[k * t_len + t] = 1.0f32 / sum_e;
                        if return_margin {
                            mg[k * t_len + t] = mx1 - mx2;
                        }
                    }
                }
                (lg, pm, mg, None, t_len)
            };

            let raw_full = if self.head.is_none() { Some(&outs[0]) } else { None };
            for (k, &i) in ids.iter().enumerate() {
                let n = ((widths[i] * t_len + w - 1) / w + 1).min(t_len);
                let row = &lg_all[k * t_len..k * t_len + n];
                let p_row = &pm_all[k * t_len..k * t_len + n];
                let m_row = if return_margin { &mg_all[k * t_len..k * t_len + n] } else { &[][..] };

                let mut text = String::new();
                let mut pos = Vec::new();
                let mut prev = 0usize;
                let mut sum_p = 0.0f32;
                let mut cnt_nb = 0usize;
                let mut min_mg = f32::INFINITY;
                for t in 0..n {
                    let cid = row[t];
                    if cid > 0 {
                        sum_p += p_row[t];
                        cnt_nb += 1;
                        if return_margin && m_row[t] < min_mg {
                            min_mg = m_row[t];
                        }
                        if cid != prev {
                            if let Some(&ch) = self.chars.get(cid - 1) {
                                text.push(ch);
                                pos.push(t);
                            }
                        }
                    }
                    prev = cid;
                }
                let conf = if cnt_nb > 0 { sum_p / cnt_nb as f32 } else { 0.0 };
                let margin = if return_margin && cnt_nb > 0 { min_mg } else { 0.0 };

                let topk = if return_topk > 0 && !pos.is_empty() {
                    let mut t_bests = Vec::with_capacity(pos.len());
                    for &p0 in &pos {
                        let cid = row[p0];
                        let mut p1 = p0 + 1;
                        while p1 < n && row[p1] == cid {
                            p1 += 1;
                        }
                        let mut tb = p0;
                        let mut best_p = p_row[p0];
                        for t in (p0 + 1)..p1 {
                            if p_row[t] > best_p {
                                best_p = p_row[t];
                                tb = t;
                            }
                        }
                        t_bests.push((tb, best_p, cid));
                    }
                    let unc_i: Vec<usize> = t_bests
                        .iter()
                        .enumerate()
                        .filter(|(_, &(_, p1v, _))| p1v < 0.96)
                        .map(|(ri, _)| ri)
                        .collect();
                    if unc_i.is_empty() {
                        None
                    } else if let (Some(head), Some((z_cached, lse_cached, act_map))) = (&self.head, &topk_cache) {
                        let k_cap = return_topk.min(8);
                        let mut tk: Vec<TopKItem> = t_bests
                            .iter()
                            .map(|&(_, p1v, cid)| TopKItem {
                                ids: vec![cid],
                                logps: vec![0.0],
                                p1: p1v,
                            })
                            .collect();
                        for &ri in &unc_i {
                            let tb = t_bests[ri].0;
                            let r_idx = act_map[k * t_len + tb];
                            if r_idx < 0 {
                                continue;
                            }
                            let ru = r_idx as usize;
                            let v = &z_cached[ru * head.nc..(ru + 1) * head.nc];
                            let lse = lse_cached[ru];
                            let mut top_arr = [(0usize, f32::NEG_INFINITY); 8];
                            for c in 1..head.nc {
                                let val = v[c];
                                if val > top_arr[k_cap - 1].1 {
                                    let mut pos_ins = k_cap - 1;
                                    while pos_ins > 0 && val > top_arr[pos_ins - 1].1 {
                                        top_arr[pos_ins] = top_arr[pos_ins - 1];
                                        pos_ins -= 1;
                                    }
                                    top_arr[pos_ins] = (c, val);
                                }
                            }
                            tk[ri] = TopKItem {
                                ids: top_arr[..k_cap].iter().map(|&(c, _)| c).collect(),
                                logps: top_arr[..k_cap].iter().map(|&(_, val)| val - lse).collect(),
                                p1: t_bests[ri].1,
                            };
                        }
                        Some(tk)
                    } else if let Some(raw) = raw_full {
                        let nc = raw.shape[1] as usize;
                        let mut tk: Vec<TopKItem> = t_bests
                            .iter()
                            .map(|&(_, p1v, cid)| TopKItem {
                                ids: vec![cid],
                                logps: vec![0.0],
                                p1: p1v,
                            })
                            .collect();
                        for &ri in &unc_i {
                            let tb = t_bests[ri].0;
                            let mut mxv = f32::NEG_INFINITY;
                            let mut v = vec![0.0f32; nc];
                            for c in 0..nc {
                                let val = raw.data[(k * nc + c) * t_len + tb];
                                v[c] = val;
                                if val > mxv {
                                    mxv = val;
                                }
                            }
                            let sum_e: f32 = v.iter().map(|&val| (val - mxv).exp()).sum();
                            let lse = mxv + sum_e.ln();
                            let mut idx_s: Vec<(usize, f32)> = (1..nc).map(|c| (c, v[c])).collect();
                            idx_s.sort_by(|a, b| b.1.total_cmp(&a.1));
                            idx_s.truncate(return_topk);
                            tk[ri] = TopKItem {
                                ids: idx_s.iter().map(|&(c, _)| c).collect(),
                                logps: idx_s.iter().map(|&(_, val)| val - lse).collect(),
                                p1: t_bests[ri].1,
                            };
                        }
                        Some(tk)
                    } else {
                        None
                    }
                } else {
                    None
                };

                results[i] = Some(LineOutput {
                    text,
                    conf,
                    raw_ids: row.to_vec(),
                    raw_probs: p_row.to_vec(),
                    margin,
                    topk,
                });
            }
        }
        Ok(results.into_iter().map(|o| o.unwrap()).collect())
    }
}

pub struct LineChecker {
    pub sess: Arc<Session>,
}

impl LineChecker {
    pub fn check(&self, crops: &[GrayImage]) -> Result<(Vec<[f32; 3]>, Vec<[f32; 4]>), String> {
        let n = crops.len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut out = vec![[0.0f32; 3]; n];
        let mut ex = vec![[0.0f32, 1.0, 0.0, 0.0]; n];
        let widths: Vec<usize> = crops.iter().map(|c| c.w).collect();
        let mut order_: Vec<usize> = (0..n).collect();
        order_.sort_by_key(|&i| widths[i]);
        let inv255 = 1.0f32 / 255.0f32;
        let mut idx = 0usize;
        while idx < n {
            let s = idx;
            let mut sum_w = widths[order_[idx]];
            let mut w_cur = (sum_w + 15) / 16 * 16;
            idx += 1;
            while idx < n && (idx - s) < 64 {
                let wi = widths[order_[idx]];
                let nw = (wi + 15) / 16 * 16;
                let cnt = idx - s + 1;
                if cnt * nw > 16384 {
                    break;
                }
                if nw > w_cur && cnt >= 4 && ((cnt * nw - (sum_w + wi)) as f64) > 0.20 * ((sum_w + wi) as f64) {
                    break;
                }
                sum_w += wi;
                w_cur = nw;
                idx += 1;
            }
            let ids = &order_[s..idx];
            let bs = ids.len();
            let mut x = vec![1.0f32; bs * 32 * w_cur];
            for (k, &i) in ids.iter().enumerate() {
                let c = &crops[i];
                for r in 0..32 {
                    let dst = (k * 32 + r) * w_cur;
                    let src = r * c.w;
                    for col in 0..c.w {
                        x[dst + col] = c.data[src + col] as f32 * inv255;
                    }
                }
            }
            let lg = &self.sess.run_f32(&x, &[bs as i64, 1, 32, w_cur as i64])?[0];
            let ch = lg.shape[1] as usize;
            let t_len = lg.shape[2] as usize;
            for (k, &i) in ids.iter().enumerate() {
                let w_frames = ((widths[i] + 3) / 4).max(1).min(t_len);
                let mut z = vec![0.0f32; ch];
                for c in 0..ch {
                    let base = (k * ch + c) * t_len;
                    let sum: f32 = lg.data[base..base + w_frames].iter().sum();
                    z[c] = sum / w_frames as f32;
                }
                if ch == 3 {
                    let mx = z[0].max(z[1]).max(z[2]);
                    let e0 = (z[0] - mx).exp();
                    let e1 = (z[1] - mx).exp();
                    let e2 = (z[2] - mx).exp();
                    let se = e0 + e1 + e2;
                    out[i] = [e0 / se, e1 / se, e2 / se];
                } else {
                    let softmax = |sl: &[f32]| -> Vec<f32> {
                        let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let es: Vec<f32> = sl.iter().map(|&v| (v - mx).exp()).collect();
                        let s: f32 = es.iter().sum();
                        es.into_iter().map(|v| v / s).collect()
                    };
                    let kd = softmax(&z[0..3]);
                    let od = softmax(&z[3..5]);
                    let sc = softmax(&z[5..8]);
                    out[i] = [(1.0 - kd[2]) * od[0], (1.0 - kd[2]) * od[1], kd[2]];
                    ex[i] = [kd[1] / (1.0 - kd[2]).max(1e-6), sc[0], sc[1], sc[2]];
                }
            }
        }
        Ok((out, ex))
    }
}

pub struct CodeSpecialist {
    pub read: LineReader,
    pub char_set: HashSet<char>,
    pub conf_th: f32,
}

impl CodeSpecialist {
    pub fn load(sess: Arc<Session>, onnx_path: &Path, conf_th: f32) -> Result<Self, String> {
        let read = LineReader::load(sess, onnx_path)?;
        let char_set: HashSet<char> = read.chars.iter().copied().filter(|&c| c != '□').collect();
        Ok(Self {
            read,
            char_set,
            conf_th,
        })
    }

    pub fn eligible(&self, text: &str, min_conf: f32) -> bool {
        if text.is_empty() || text.chars().count() > 56 || min_conf >= self.conf_th {
            return false;
        }
        if !text.chars().all(|c| self.char_set.contains(&c)) {
            return false;
        }
        if text.chars().any(|c| c.is_ascii_alphabetic()) {
            return true;
        }
        text.chars().any(|c| c.is_ascii_digit()) && min_conf < 0.96
    }

    pub fn extract_subspans(
        &self,
        text: &str,
        raw_ids: &[usize],
        raw_probs: &[f32],
        crop_img: &GrayImage,
    ) -> Vec<(usize, usize, Vec<char>, Vec<f32>, GrayImage)> {
        let tchars: Vec<char> = text.chars().collect();
        let l_len = tchars.len();
        if l_len < 5 || raw_ids.is_empty() {
            return Vec::new();
        }
        let n = raw_ids.len();
        let mut chars_t: Vec<(usize, usize, f32)> = Vec::new();
        let mut t = 0usize;
        while t < n {
            let cid = raw_ids[t];
            if cid > 0 {
                let t0 = t;
                let mut pmin = raw_probs[t];
                t += 1;
                while t < n && raw_ids[t] == cid {
                    if raw_probs[t] < pmin {
                        pmin = raw_probs[t];
                    }
                    t += 1;
                }
                chars_t.push((t0, t, pmin));
            } else {
                t += 1;
            }
        }
        if chars_t.len() != l_len {
            return Vec::new();
        }
        let w = crop_img.w;
        let scale = w as f32 / n.max(1) as f32;
        let mut sorted_px: Vec<u8> = crop_img.data.clone();
        sorted_px.sort_unstable();
        let bg = sorted_px[((sorted_px.len() * 85) / 100).min(sorted_px.len().saturating_sub(1))];

        let mut spans = Vec::new();
        let mut i = 0usize;
        while i < l_len {
            if tchars[i] == ' ' || !self.char_set.contains(&tchars[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < l_len && tchars[j] != ' ' && self.char_set.contains(&tchars[j]) {
                j += 1;
            }
            let mut a = i;
            let mut b = j;
            while a < b && matches!(tchars[a], ':' | ',' | '.' | '/') {
                a += 1;
            }
            while b > a && matches!(tchars[b - 1], ':' | ',' | '.' | '/') {
                b -= 1;
            }
            if b - a >= 4 {
                let sub = &tchars[a..b];
                let has_alpha = sub.iter().any(|c| c.is_ascii_alphabetic());
                let has_dig_sep = sub.iter().any(|c| c.is_ascii_digit() || matches!(c, '-' | '.' | '_' | '/'));
                if has_alpha && has_dig_sep {
                    let probs: Vec<f32> = (a..b).map(|p| chars_t[p].2).collect();
                    let min_p = probs.iter().copied().fold(f32::INFINITY, f32::min);
                    if min_p < self.conf_th {
                        let fa = if a > 0 {
                            0.5 * (chars_t[a - 1].1 + chars_t[a].0) as f32
                        } else {
                            (chars_t[a].0 as f32 - 2.5).max(0.0)
                        };
                        let fb = if b < l_len {
                            0.5 * (chars_t[b - 1].1 + chars_t[b].0) as f32
                        } else {
                            (chars_t[b - 1].1 as f32 + 2.5).min(n as f32)
                        };
                        let px0 = ((fa * scale).floor() as isize - 1).max(0) as usize;
                        let px1 = (((fb * scale).ceil() as usize) + 1).min(w);
                        if px1 >= px0 + 12 {
                            let sub_im = crop_img.crop_rect(px0, 0, px1, crop_img.h);
                            let padded = crate::imgproc::copy_make_border_const(&sub_im, 0, 0, 8, 8, bg);
                            spans.push((a, b, sub.to_vec(), probs, padded));
                        }
                    }
                }
            }
            i = j;
        }
        spans
    }

    pub fn apply_subspan(
        sub: &[char],
        probs: &[f32],
        cand_txt: &str,
        cand_cf: f32,
        left_adj: bool,
        right_adj: bool,
    ) -> Vec<char> {
        let cchars: Vec<char> = cand_txt.chars().collect();
        if cchars.is_empty() || cchars.len() != sub.len() {
            return sub.to_vec();
        }
        let mean_orig: f32 = probs.iter().sum::<f32>() / probs.len().max(1) as f32;
        if cand_cf < mean_orig - 0.02 {
            return sub.to_vec();
        }
        let is_homo = |c: char| matches!(c, '0' | 'O' | 'o' | '1' | 'I' | 'l' | '|' | 'v' | 'y' | 'B' | '8' | 'S' | '5' | 'Z' | '2' | 'G' | '6');
        let mut out = sub.to_vec();
        let n = sub.len();
        for p in 0..n {
            let c_old = sub[p];
            let c_new = cchars[p];
            if c_old == c_new || probs[p] >= 0.90 {
                continue;
            }
            let _ = (left_adj, right_adj);
            if !(is_homo(c_old) && is_homo(c_new)) {
                continue;
            }
            out[p] = c_new;
        }
        out
    }
}

#[allow(dead_code)]
pub struct CTCRescorer {
    pub sess: Arc<Session>,
    pub chars: Vec<char>,
    pub rchars: Vec<char>,
    pub c2i: HashMap<char, usize>,
    pub mask_id: usize,
    pub alpha: f32,
    pub prob_th: f32,
    pub second_prob_th: f32,
}

impl CTCRescorer {
    pub fn load(sess: Arc<Session>, chars_path: &Path, rchars: Vec<char>, alpha: f32) -> Result<Self, String> {
        let s = std::fs::read_to_string(chars_path)
            .map_err(|e| format!("Failed reading {}: {e}", chars_path.display()))?;
        let chars: Vec<char> = s.trim_end_matches('\n').chars().collect();
        let mut c2i = HashMap::with_capacity(chars.len());
        for (i, &c) in chars.iter().enumerate() {
            c2i.insert(c, i + 1);
        }
        let mask_id = chars.len() + 1;
        Ok(Self {
            sess,
            chars,
            rchars,
            c2i,
            mask_id,
            alpha,
            prob_th: 0.96,
            second_prob_th: 0.015,
        })
    }

    pub fn rescore_lines(&self, texts: &[String], topks: &[Option<Vec<TopKItem>>]) -> Result<Vec<String>, String> {
        let mut cands: Vec<(usize, Vec<char>, Vec<(usize, &TopKItem)>)> = Vec::new();
        for (idx, (txt, tk_opt)) in texts.iter().zip(topks.iter()).enumerate() {
            let tk = match tk_opt {
                Some(t) => t,
                None => continue,
            };
            let tchars: Vec<char> = txt.chars().collect();
            let l = tchars.len();
            if !(3..=96).contains(&l) || tk.len() != l {
                continue;
            }
            if tchars.iter().any(|ch| !self.c2i.contains_key(ch)) {
                continue;
            }
            let mut unc = Vec::new();
            for (p, item) in tk.iter().enumerate() {
                if item.p1 >= self.prob_th || item.ids.len() < 2 {
                    continue;
                }
                if item.logps[1].exp() < self.second_prob_th {
                    continue;
                }
                let c0 = self.rchars.get(item.ids[0] - 1).copied().unwrap_or('\0');
                let c1 = self.rchars.get(item.ids[1] - 1).copied().unwrap_or('\0');
                let is_homo = |c: char| matches!(c, '0' | 'O' | 'o' | '1' | 'I' | 'l' | '|' | 'v' | 'y' | 'B' | '8' | 'S' | '5' | 'Z' | '2' | 'G' | '6');
                if (c0.is_ascii_digit() || c1.is_ascii_digit())
                    && !(is_homo(c0) && is_homo(c1) && !(c0.is_ascii_digit() && c1.is_ascii_digit()))
                {
                    continue;
                }
                if self.c2i.contains_key(&c0) && self.c2i.contains_key(&c1) {
                    unc.push((p, item));
                }
            }
            if (1..=6).contains(&unc.len()) {
                cands.push((idx, tchars, unc));
            }
        }
        if cands.is_empty() {
            return Ok(texts.to_vec());
        }
        cands.sort_by_key(|c| c.1.len());
        let mut out = texts.to_vec();
        let n_c = cands.len();
        let mut s = 0usize;
        while s < n_c {
            let min_l = cands[s].1.len();
            let mut sum_l = min_l;
            let mut e = s + 1;
            while e < n_c && (e - s) < 32 {
                let le = cands[e].1.len();
                let cnt = e - s + 1;
                if le - min_l > 16 || (cnt >= 4 && ((cnt * le - (sum_l + le)) as f64) > 0.25 * ((sum_l + le) as f64)) {
                    break;
                }
                sum_l += le;
                e += 1;
            }
            let batch = &cands[s..e];
            let bs = batch.len();
            let max_l = batch.last().unwrap().1.len().max(1);
            let mut inp = vec![0i64; bs * max_l];
            for (bi, (_, tchars, unc)) in batch.iter().enumerate() {
                for (p, ch) in tchars.iter().enumerate() {
                    inp[bi * max_l + p] = self.c2i[ch] as i64;
                }
                for &(p, _) in unc {
                    inp[bi * max_l + p] = self.mask_id as i64;
                }
            }
            let lg = &self.sess.run_i64(&inp, &[bs as i64, max_l as i64])?[0];
            let t_dim = lg.shape[1] as usize;
            let v_dim = lg.shape[2] as usize;
            for (bi, (idx, tchars, unc)) in batch.iter().enumerate() {
                let mut chars_out = tchars.clone();
                let mut changed = false;
                for &(p, item) in unc {
                    let base = (bi * t_dim + p) * v_dim;
                    let v = &lg.data[base..base + v_dim];
                    let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum_e = 0.0f32;
                    for &val in v {
                        let d = val - mx;
                        if d > -20.0 {
                            sum_e += d.exp();
                        }
                    }
                    let lse = mx + sum_e.ln();
                    let c0_ch = chars_out[p];
                    let lm_c0 = match self.c2i.get(&c0_ch) {
                        Some(&id) => id,
                        None => continue,
                    };
                    let v_c0 = v[lm_c0];
                    let c0_sc = item.logps[0] + self.alpha * (v_c0 - lse);
                    let mut best_sc = c0_sc;
                    let mut best_ch = c0_ch;
                    let mut best_v = v_c0;
                    for (&ci, &lp_ctc) in item.ids.iter().zip(item.logps.iter()) {
                        if let Some(&ch) = self.rchars.get(ci - 1) {
                            if let Some(&lm_id) = self.c2i.get(&ch) {
                                let vv = v[lm_id];
                                let sc = lp_ctc + self.alpha * (vv - lse);
                                if sc > best_sc {
                                    best_sc = sc;
                                    best_ch = ch;
                                    best_v = vv;
                                }
                            }
                        }
                    }
                    if best_ch != c0_ch && best_sc >= c0_sc + 0.03 && (best_v - v_c0) >= 2.5 {
                        chars_out[p] = best_ch;
                        changed = true;
                    }
                }
                if changed {
                    out[*idx] = chars_out.into_iter().collect();
                }
            }
            s = e;
        }
        Ok(out)
    }
}
