use crate::imgproc::{
    adaptive_threshold_mean_inv, blur_box_f32, connected_components_8, copy_make_border_const,
    dilate_rect_bin, gaussian_blur_u8_sigma2, morph_close_bin, morph_close_u8_rect,
    morph_open_bin, polar, quantile_f32, resize_area_u8, resize_bicubic_u8, resize_bilinear_u8,
    rot90_u8, GrayImage,
};
use crate::ort_api::Session;
use crate::reader::{tidy, CodeSpecialist, LineReader};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Clone, Debug, Serialize)]
pub struct TableCellJson {
    pub r0: usize,
    pub c0: usize,
    pub r1: usize,
    pub c1: usize,
    pub poly: [[f32; 2]; 4],
    pub text: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct TableJson {
    #[serde(rename = "box")]
    pub box_poly: [[f32; 2]; 4],
    pub n_rows: usize,
    pub n_cols: usize,
    pub cells: Vec<TableCellJson>,
    pub grid: Vec<Vec<String>>,
    pub ruled: bool,
    pub csv: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TableInfoJson {
    pub skew: f32,
    pub noisy: bool,
}

#[derive(Clone)]
pub struct RawCell {
    pub r0: usize,
    pub c0: usize,
    pub r1: usize,
    pub c1: usize,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub quad: Option<[[f32; 2]; 4]>,
}

#[derive(Clone)]
pub struct RawTable {
    pub box_rect: [f32; 4],
    pub quad: Option<[[f32; 2]; 4]>,
    pub rows: Vec<f32>,
    #[allow(dead_code)]
    pub cols: Vec<f32>,
    pub cells: Vec<RawCell>,
    pub n_rows: usize,
    pub n_cols: usize,
    pub ruled: bool,
}

pub struct TableFinder {
    pub sess: Arc<Session>,
    #[allow(dead_code)]
    pub long_side: i32,
    pub th_reg: f32,
    pub th_sep: f32,
    pub th_merge: f32,
    pub min_area: i32,
    pub min_mean: f32,
    pub q: Option<f32>,
    pub lines: bool,
    pub line_len: usize,
}

impl TableFinder {
    pub fn new(sess: Arc<Session>) -> Self {
        Self {
            sess,
            long_side: 1024,
            th_reg: 0.7,
            th_sep: 0.45,
            th_merge: 0.25,
            min_area: 400,
            min_mean: 0.75,
            q: Some(0.75),
            lines: true,
            line_len: 25,
        }
    }

    fn normalize(&self, sm: &GrayImage) -> GrayImage {
        let w = sm.w;
        let h = sm.h;
        let qw = (w / 4).max(1);
        let qh = (h / 4).max(1);
        let q = resize_area_u8(sm, qw, qh);
        let closed = morph_close_u8_rect(&q.data, qw, qh, 7, 7);
        let bg_s = GrayImage {
            w: qw,
            h: qh,
            data: gaussian_blur_u8_sigma2(&closed, qw, qh),
        };
        let bg = resize_bilinear_u8(&bg_s, w, h);
        let mut out: Vec<u8> = sm
            .data
            .iter()
            .zip(bg.data.iter())
            .map(|(&s, &b)| ((s as f32 * 255.0 / (b as f32).max(1.0)).clamp(0.0, 255.0)) as u8)
            .collect();

        let mut hist = [0usize; 256];
        let mut n = 0usize;
        for y in (0..h).step_by(4) {
            for x in (0..w).step_by(4) {
                hist[out[y * w + x] as usize] += 1;
                n += 1;
            }
        }
        if n > 0 {
            let t_lo = 0.01 * n as f64;
            let t_hi = 0.90 * n as f64;
            let mut acc = 0usize;
            let mut lo = 0i32;
            let mut hi = 255i32;
            let mut got_lo = false;
            for (v, &c) in hist.iter().enumerate() {
                acc += c;
                if !got_lo && (acc as f64) > t_lo {
                    lo = v as i32;
                    got_lo = true;
                }
                if (acc as f64) > t_hi {
                    hi = v as i32;
                    break;
                }
            }
            if hi - lo > 30 && (lo > 40 || hi < 215) {
                let scale = 255.0f32 / (hi - lo) as f32;
                let mut lut = [0u8; 256];
                for v in 0..256 {
                    lut[v] = ((v as f32 - lo as f32) * scale).clamp(0.0, 255.0) as u8;
                }
                for p in &mut out {
                    *p = lut[*p as usize];
                }
            }
        }
        GrayImage { w, h, data: out }
    }

    fn peaks(v: &[f32], th: f32, gap: usize) -> Vec<usize> {
        let n = v.len();
        if n == 0 {
            return Vec::new();
        }
        let mut sm = vec![0.0f32; n];
        for i in 0..n {
            let l = if i > 0 { v[i - 1] } else { 0.0 };
            let r = if i + 1 < n { v[i + 1] } else { 0.0 };
            sm[i] = (l + v[i] + r) / 3.0;
        }
        let mut idx: Vec<usize> = (0..n)
            .filter(|&i| {
                sm[i] >= th
                    && sm[i] >= sm[i.saturating_sub(1)]
                    && sm[i] >= sm[(i + 1).min(n - 1)]
            })
            .collect();
        idx.sort_by(|&a, &b| sm[b].total_cmp(&sm[a]));
        let mut out: Vec<usize> = Vec::new();
        for i in idx {
            if out.iter().all(|&j| i.abs_diff(j) >= gap) {
                out.push(i);
            }
        }
        out.sort_unstable();
        out
    }

    fn soft_lines(b: &[u8], w: usize, h: usize, l_len: usize) -> (Vec<bool>, Vec<bool>) {
        let bf: Vec<f32> = b.iter().map(|&v| if v > 0 { 1.0 } else { 0.0 }).collect();
        let mut res = [Vec::new(), Vec::new()];
        for ax in 0..2 {
            let (kw, kh) = if ax == 0 { (l_len, 1) } else { (1, l_len) };
            let fr = blur_box_f32(&bf, w, h, kw, kh);
            let mut core = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    if fr[i] < 0.7 {
                        continue;
                    }
                    let mut s_neg = 0.0f32;
                    let mut s_pos = 0.0f32;
                    for d in [2usize, 3, 4] {
                        if ax == 0 {
                            s_neg += fr[((y + h - d) % h) * w + x];
                            s_pos += fr[((y + d) % h) * w + x];
                        } else {
                            s_neg += fr[y * w + (x + w - d) % w];
                            s_pos += fr[y * w + (x + d) % w];
                        }
                    }
                    if s_neg / 3.0 < 0.35 && s_pos / 3.0 < 0.35 {
                        core[i] = 255;
                    }
                }
            }
            let ext = dilate_rect_bin(&core, w, h, kw, kh);
            let (nkw, nkh) = if ax == 0 { (5, 1) } else { (1, 5) };
            let near = blur_box_f32(&bf, w, h, nkw, nkh);
            let (tkw, tkh) = if ax == 0 { (1, 7) } else { (7, 1) };
            let thick = blur_box_f32(&bf, w, h, tkw, tkh);
            let m: Vec<u8> = (0..w * h)
                .map(|i| u8::from(ext[i] > 0 && near[i] >= 0.6 && thick[i] < 0.7) * 255)
                .collect();
            let (ckw, ckh) = if ax == 0 { (3, 1) } else { (1, 3) };
            let closed = morph_close_bin(&m, w, h, ckw, ckh);
            let opened = morph_open_bin(&closed, w, h, kw, kh);
            res[ax] = opened.into_iter().map(|v| v > 0).collect();
        }
        (std::mem::take(&mut res[0]), std::mem::take(&mut res[1]))
    }

    #[allow(dead_code)]
    pub fn oriented(
        &self,
        g_gray: &GrayImage,
        side: bool,
        up: bool,
    ) -> Result<(Vec<RawTable>, GrayImage, TableInfoJson), String> {
        self.oriented_with_long(g_gray, side, up, self.long_side as usize)
    }

    pub fn oriented_with_long(
        &self,
        g_gray: &GrayImage,
        side: bool,
        up: bool,
        long_side: usize,
    ) -> Result<(Vec<RawTable>, GrayImage, TableInfoJson), String> {
        let k = usize::from(side) + if up { 2 } else { 0 };
        let g = if k > 0 { rot90_u8(g_gray, k) } else { g_gray.clone() };
        let (tables, info) = self.find_tables_with_long(&g, long_side)?;
        Ok((tables, g, info))
    }

    #[allow(dead_code)]
    pub fn find_tables(&self, g: &GrayImage) -> Result<(Vec<RawTable>, TableInfoJson), String> {
        self.find_tables_with_long(g, self.long_side as usize)
    }

    pub fn find_tables_with_long(&self, g: &GrayImage, long_side: usize) -> Result<(Vec<RawTable>, TableInfoJson), String> {
        let h = g.h;
        let w = g.w;
        let f = long_side as f32 / h.max(w).max(1) as f32;
        let sw = ((w as f32 * f) as usize).max(1);
        let sh = ((h as f32 * f) as usize).max(1);
        let small = resize_area_u8(g, sw, sh);
        let hp = (sh + 31) / 32 * 32;
        let wp = (sw + 31) / 32 * 32;
        let mut x = vec![1.0f32; hp * wp];
        let inv255 = 1.0f32 / 255.0f32;
        for y in 0..sh {
            for col in 0..sw {
                x[y * wp + col] = small.data[y * sw + col] as f32 * inv255;
            }
        }
        let pout = &self.sess.run_f32(&x, &[1, 1, hp as i64, wp as i64])?[0];
        let full_mh = pout.shape[2] as usize;
        let full_mw = pout.shape[3] as usize;
        let mh = (sh + 1) / 2;
        let mw = (sw + 1) / 2;
        let plane = full_mh * full_mw;

        let p_at = |c: usize, r: usize, col: usize| -> f32 {
            pout.data[c * plane + r * full_mw + col]
        };
        let mut pmax = 0.0f32;
        for r in 0..mh {
            for col in 0..mw {
                pmax = pmax.max(p_at(0, r, col));
            }
        }

        let nsm = if self.lines {
            self.normalize(&small)
        } else {
            small.clone()
        };
        let b = adaptive_threshold_mean_inv(&nsm, 25, 12);
        let nz_b = b.iter().filter(|&&v| v > 0).count();
        if pmax < self.th_reg && (nz_b < 4 * self.line_len) {
            return Ok((Vec::new(), TableInfoJson { skew: 0.0, noisy: false }));
        }

        // Speckle noise measure
        let mut speck_cnt = 0usize;
        let mut bin = vec![false; sw * sh];
        for y in 0..sh {
            for x_ in 0..sw {
                if b[y * sw + x_] == 0 {
                    continue;
                }
                let mut nb = 0u8;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let ny = y as i32 + dy;
                        let nx = x_ as i32 + dx;
                        if ny >= 0 && ny < sh as i32 && nx >= 0 && nx < sw as i32 {
                            if b[ny as usize * sw + nx as usize] > 0 {
                                nb += 1;
                            }
                        }
                    }
                }
                if nb <= 2 {
                    speck_cnt += 1;
                }
                bin[y * sw + x_] = nb >= 3;
            }
        }
        let noise = speck_cnt as f32 / (sw * sh).max(1) as f32;
        let noisy = noise > 0.03;
        let (hl, vl) = if noisy {
            for y in 0..sh {
                for x_ in 0..sw {
                    if bin[y * sw + x_] {
                        let mut nb = 0u8;
                        for dy in -1i32..=1 {
                            for dx in -1i32..=1 {
                                let ny = y as i32 + dy;
                                let nx = x_ as i32 + dx;
                                if ny >= 0 && ny < sh as i32 && nx >= 0 && nx < sw as i32 {
                                    if b[ny as usize * sw + nx as usize] > 0 {
                                        nb += 1;
                                    }
                                }
                            }
                        }
                        bin[y * sw + x_] = nb >= 4;
                    }
                }
            }
            Self::soft_lines(&b, sw, sh, self.line_len)
        } else {
            let bf: Vec<f32> = b.iter().map(|&v| if v > 0 { 1.0 } else { 0.0 }).collect();
            let blk = blur_box_f32(&bf, sw, sh, 9, 9);
            let b_clean: Vec<u8> = b
                .iter()
                .zip(blk.iter())
                .map(|(&v, &d)| if d >= 0.65 { 0 } else { v })
                .collect();
            let h_open = morph_open_bin(&b_clean, sw, sh, self.line_len, 1);
            let v_open = morph_open_bin(&b_clean, sw, sh, 1, self.line_len);
            (
                h_open.into_iter().map(|v| v > 0).collect(),
                v_open.into_iter().map(|v| v > 0).collect(),
            )
        };

        // Connected ruled components
        let mut line_union = vec![0u8; sw * sh];
        for i in 0..sw * sh {
            if hl[i] || vl[i] {
                line_union[i] = 255;
            }
        }
        let lm = dilate_rect_bin(&line_union, sw, sh, 3, 3);
        let (nc, lab_c, st_c) = connected_components_8(&lm, sw, sh);
        let mut comp_boxes: Vec<(usize, usize, usize, usize, i32)> = Vec::new();
        for i in 1..nc {
            let [cx, cy, cw, ch, _] = st_c[i];
            if cw < 2 * self.line_len as i32 || ch < self.line_len as i32 {
                continue;
            }
            let cx = cx as usize;
            let cy = cy as usize;
            let cw = cw as usize;
            let ch = ch as usize;
            let mut row_hits = vec![false; ch];
            let mut col_hits = vec![false; cw];
            for y in 0..ch {
                let mut rsum = 0usize;
                for x_ in 0..cw {
                    let idx = (cy + y) * sw + cx + x_;
                    if lab_c[idx] == i as i32 && hl[idx] {
                        rsum += 1;
                    }
                }
                row_hits[y] = rsum as f32 >= 0.5 * cw as f32;
            }
            for x_ in 0..cw {
                let mut csum = 0usize;
                for y in 0..ch {
                    let idx = (cy + y) * sw + cx + x_;
                    if lab_c[idx] == i as i32 && vl[idx] {
                        csum += 1;
                    }
                }
                col_hits[x_] = csum as f32 >= 0.5 * ch as f32;
            }
            let count_runs = |v: &[bool]| -> usize {
                let mut cnt = 0usize;
                let mut prev = false;
                for &b in v {
                    if b && !prev {
                        cnt += 1;
                    }
                    prev = b;
                }
                cnt
            };
            let nh = count_runs(&row_hits);
            let nv = count_runs(&col_hits);
            if nh < 2 || nv < 2 || nh + nv < 5 {
                continue;
            }
            let x0 = cx / 2;
            let y0 = cy / 2;
            let x1 = ((cx + cw + 1) / 2).min(mw);
            let y1 = ((cy + ch + 1) / 2).min(mh);
            comp_boxes.push((x0, y0, x1 - x0, y1 - y0, i as i32));
        }

        // Region map boxes
        let mut reg_boxes: Vec<(usize, usize, usize, usize, i32)> = Vec::new();
        if pmax >= self.th_reg {
            let mut rmask = vec![0u8; mw * mh];
            for r in 0..mh {
                for col in 0..mw {
                    rmask[r * mw + col] = u8::from(p_at(0, r, col) > self.th_reg) * 255;
                }
            }
            let reg_cl = morph_close_bin(&rmask, mw, mh, 3, 3);
            let (nr, rlab, rst) = connected_components_8(&reg_cl, mw, mh);
            for i in 1..nr {
                let [x0, y0, bw, bh, area] = rst[i];
                if area < self.min_area || bw < 8 || bh < 6 {
                    continue;
                }
                let mut sum_p = 0.0f64;
                let mut cnt_p = 0usize;
                for r in y0 as usize..(y0 + bh) as usize {
                    for col in x0 as usize..(x0 + bw) as usize {
                        if rlab[r * mw + col] == i as i32 {
                            sum_p += p_at(0, r, col) as f64;
                            cnt_p += 1;
                        }
                    }
                }
                if (sum_p / cnt_p.max(1) as f64) < self.min_mean as f64 {
                    continue;
                }
                let bx = (x0 as usize, y0 as usize, bw as usize, bh as usize);
                let cov: f32 = comp_boxes
                    .iter()
                    .map(|&(cx0, cy0, cbw, cbh, _)| {
                        let ix0 = bx.0.max(cx0);
                        let iy0 = bx.1.max(cy0);
                        let ix1 = (bx.0 + bx.2).min(cx0 + cbw);
                        let iy1 = (bx.1 + bx.3).min(cy0 + cbh);
                        if ix1 > ix0 && iy1 > iy0 {
                            ((ix1 - ix0) * (iy1 - iy0)) as f32
                        } else {
                            0.0
                        }
                    })
                    .sum::<f32>()
                    / (bx.2 * bx.3).max(1) as f32;
                if cov < 0.2 {
                    reg_boxes.push((bx.0, bx.1, bx.2, bx.3, 0));
                }
            }
        }

        let k_scale = 2.0 / f;
        let mut all_cands = comp_boxes;
        all_cands.extend(reg_boxes);
        let mut out = Vec::new();
        for (x0, y0, bw, bh, cid) in all_cands {
            if bw < 8 || bh < 6 {
                continue;
            }
            let m = 3usize;
            let x_a = x0.saturating_sub(m);
            let y_a = y0.saturating_sub(m);
            let x_b = (x0 + bw + m).min(mw);
            let y_b = (y0 + bh + m).min(mh);

            let mut rp = Vec::with_capacity(y_b - y_a);
            for r in y_a..y_b {
                let vals: Vec<f32> = (x0..(x0 + bw).min(mw)).map(|c| p_at(1, r, c)).collect();
                rp.push(match self.q {
                    Some(qv) => quantile_f32(&vals, qv),
                    None => vals.iter().sum::<f32>() / vals.len().max(1) as f32,
                });
            }
            let mut cp = Vec::with_capacity(x_b - x_a);
            for c in x_a..x_b {
                let vals: Vec<f32> = (y0..(y0 + bh).min(mh)).map(|r| p_at(2, r, c)).collect();
                cp.push(match self.q {
                    Some(qv) => quantile_f32(&vals, qv),
                    None => vals.iter().sum::<f32>() / vals.len().max(1) as f32,
                });
            }
            let mut ys: Vec<usize> = Self::peaks(&rp, self.th_sep, 3).into_iter().map(|v| y_a + v).collect();
            let mut xs: Vec<usize> = Self::peaks(&cp, self.th_sep, 3).into_iter().map(|v| x_a + v).collect();

            if self.lines {
                let x0_2 = (2 * x0).min(sw);
                let y0_2 = (2 * y0).min(sh);
                let x1_2 = (2 * (x0 + bw)).min(sw);
                let y1_2 = (2 * (y0 + bh)).min(sh);
                let force = cid > 0;

                // _by_lines parity for axis 1 (columns) and axis 0 (rows)
                for axis in [1usize, 0usize] {
                    let ps = if axis == 1 { &xs } else { &ys };
                    let raw: Vec<f32> = if axis == 1 {
                        if x1_2 <= x0_2 { Vec::new() } else {
                            let h_sub = (y1_2 - y0_2).max(1) as f32;
                            (x0_2..x1_2)
                                .map(|xx| {
                                    (y0_2..y1_2)
                                        .filter(|&yy| vl[yy * sw + xx] && (cid == 0 || lab_c[yy * sw + xx] == cid))
                                        .count() as f32 / h_sub
                                })
                                .collect()
                        }
                    } else if y1_2 <= y0_2 {
                        Vec::new()
                    } else {
                        let w_sub = (x1_2 - x0_2).max(1) as f32;
                        (y0_2..y1_2)
                            .map(|yy| {
                                (x0_2..x1_2)
                                    .filter(|&xx| hl[yy * sw + xx] && (cid == 0 || lab_c[yy * sw + xx] == cid))
                                    .count() as f32 / w_sub
                            })
                            .collect()
                    };
                    let n = raw.len();
                    if n >= 8 {
                        let mut cov = vec![0.0f32; n];
                        for i in 0..n {
                            let l = if i > 0 { raw[i - 1] } else { 0.0 };
                            let r = if i + 1 < n { raw[i + 1] } else { 0.0 };
                            cov[i] = raw[i].max(l).max(r);
                        }
                        let a0 = if axis == 1 { x0 } else { y0 };
                        let a1 = a0 + if axis == 1 { bw } else { bh };
                        let mut ln: Vec<f32> = Vec::new();
                        let mut i = 0usize;
                        while i < n {
                            if cov[i] >= 0.6 {
                                let mut j = i;
                                while j + 1 < n && cov[j + 1] >= 0.6 {
                                    j += 1;
                                }
                                ln.push((i + j) as f32 / 4.0 + a0 as f32);
                                i = j + 1;
                            } else {
                                i += 1;
                            }
                        }
                        let inner_cnt = ln.iter().filter(|&&v| v > a0 as f32 + 4.0 && v < a1 as f32 - 4.0).count();
                        let pin_cnt = ps.iter().filter(|&&p| p > a0 + 4 && p + 4 < a1).count();
                        if force || (inner_cnt >= 2 && (inner_cnt as f32) >= 0.6 * (pin_cnt as f32)) {
                            let mut keep: Vec<usize> = Vec::new();
                            for &p in ps {
                                let pf = p as f32;
                                let hit_ln = ln.iter().any(|&v| (pf - v).abs() <= 3.0);
                                let outer = !(p > a0 + 4 && p + 4 < a1);
                                let near_p = {
                                    let c2 = 2 * p.saturating_sub(a0);
                                    let s_i = c2.saturating_sub(6).min(n);
                                    let e_i = (c2 + 7).min(n);
                                    raw[s_i..e_i].iter().copied().fold(0.0f32, f32::max)
                                };
                                let full_p = if axis == 0 {
                                    let y_a = p.saturating_sub(1);
                                    let y_b = (p + 2).min(mh);
                                    let c_b = (x0 + bw).min(mw);
                                    if c_b > x0 && y_b > y_a {
                                        (x0..c_b)
                                            .map(|cc| (y_a..y_b).map(|rr| p_at(1, rr, cc)).fold(0.0f32, f32::max))
                                            .sum::<f32>() / (c_b - x0) as f32
                                    } else {
                                        0.0
                                    }
                                } else {
                                    0.0
                                };
                                if hit_ln || outer || near_p >= 0.2 || (axis == 0 && full_p >= 0.8) {
                                    keep.push(p);
                                }
                            }
                            for &v in &ln {
                                if v > a0 as f32 + 4.0 && v < a1 as f32 - 4.0 {
                                    if keep.iter().all(|&p| ((p as f32) - v).abs() > 3.0) {
                                        keep.push(v.round() as usize);
                                    }
                                }
                            }
                            keep.sort_unstable();
                            if axis == 1 {
                                xs = keep;
                            } else {
                                ys = keep;
                            }
                        }
                    }
                }
            }

            let eg = if cid > 0 { 10 } else { 4 };
            let er = if cid > 0 && noisy { 8 } else { 4 };
            if ys.is_empty() || ys[0] > y0 + er {
                ys.insert(0, y0);
            }
            if *ys.last().unwrap() + er < (y0 + bh).saturating_sub(1) {
                ys.push((y0 + bh).saturating_sub(1));
            }
            if xs.is_empty() || xs[0] > x0 + eg {
                xs.insert(0, x0);
            }
            if *xs.last().unwrap() + eg < (x0 + bw).saturating_sub(1) {
                xs.push((x0 + bw).saturating_sub(1));
            }

            // _partial parity for columns (axis == 1)
            if self.lines && ys.len() >= 2 && xs.len() >= 2 {
                let x0_2 = (2 * x0).min(sw);
                let y0_2 = (2 * y0).min(sh);
                let x1_2 = (2 * (x0 + bw)).min(sw);
                let y1_2 = (2 * (y0 + bh)).min(sh);
                let sub_h = y1_2.saturating_sub(y0_2);
                let sub_w = x1_2.saturating_sub(x0_2);
                if sub_h >= self.line_len && sub_w >= 8 {
                    let mut anc: Vec<f32> = ys.iter().map(|&q| 2.0 * (q as f32 - y0 as f32)).collect();
                    anc.sort_by(|a, b| a.total_cmp(b));
                    let mut min_d = f32::INFINITY;
                    for win in anc.windows(2) {
                        min_d = min_d.min(win[1] - win[0]);
                    }
                    let mut tol = if anc.len() > 1 { 6.0f32.min(0.3 * min_d) } else { 6.0f32 };
                    if noisy {
                        tol = tol.min(2.0);
                    }
                    let cnt: Vec<usize> = (0..sub_w)
                        .map(|dx| {
                            (0..sub_h)
                                .filter(|&dy| {
                                    let idx = (y0_2 + dy) * sw + (x0_2 + dx);
                                    vl[idx] && (cid == 0 || lab_c[idx] == cid)
                                })
                                .count()
                        })
                        .collect();
                    let mut add_cols: Vec<usize> = Vec::new();
                    let mut i = 0usize;
                    while i < sub_w {
                        if cnt[i] < self.line_len {
                            i += 1;
                            continue;
                        }
                        let mut j = i;
                        while j + 1 < sub_w && cnt[j + 1] >= self.line_len {
                            j += 1;
                        }
                        let pm = (i + j) as f32 / 4.0 + x0 as f32;
                        let sep_ok = xs.iter().chain(add_cols.iter()).all(|&p| (pm - p as f32).abs() > 3.0);
                        if sep_ok && pm > x0 as f32 + 3.0 && pm < x0 as f32 + sub_w as f32 / 2.0 - 3.0 {
                            let b_l = i.saturating_sub(1);
                            let b_r = (j + 2).min(sub_w);
                            let raw_band: Vec<u8> = (0..sub_h)
                                .map(|dy| {
                                    let hit = (b_l..b_r).any(|dx| {
                                        let idx = (y0_2 + dy) * sw + (x0_2 + dx);
                                        vl[idx] && (cid == 0 || lab_c[idx] == cid)
                                    });
                                    u8::from(hit) * 255
                                })
                                .collect();
                            let band = morph_close_bin(&raw_band, 1, sub_h, 1, 5);
                            let mut t = 0usize;
                            while t < sub_h {
                                if band[t] == 0 {
                                    t += 1;
                                    continue;
                                }
                                let mut u = t;
                                while u + 1 < sub_h && band[u + 1] > 0 {
                                    u += 1;
                                }
                                if u - t + 1 >= self.line_len {
                                    let d_t = anc.iter().map(|&a| (a - t as f32).abs()).fold(f32::INFINITY, f32::min);
                                    let d_u = anc.iter().map(|&a| (a - u as f32).abs()).fold(f32::INFINITY, f32::min);
                                    if d_t <= tol && d_u <= tol {
                                        let q = pm.round() as usize;
                                        let sc_ok = if noisy {
                                            let r0 = (y0 + t / 2).min(mh);
                                            let r1 = (y0 + u / 2 + 1).min(mh);
                                            let c0_p = q.saturating_sub(1);
                                            let c1_p = (q + 2).min(mw);
                                            if r1 > r0 && c1_p > c0_p {
                                                let s_p: f32 = (r0..r1)
                                                    .map(|rr| (c0_p..c1_p).map(|cc| p_at(2, rr, cc)).fold(0.0f32, f32::max))
                                                    .sum();
                                                (s_p / (r1 - r0) as f32) >= 0.7
                                            } else {
                                                false
                                            }
                                        } else {
                                            true
                                        };
                                        if sc_ok {
                                            add_cols.push(q);
                                            break;
                                        }
                                    }
                                }
                                t = u + 1;
                            }
                        }
                        i = j + 1;
                    }
                    if !add_cols.is_empty() {
                        xs.extend(add_cols);
                        xs.sort_unstable();
                    }
                }
            }
            if ys.len() < 2 || xs.len() < 2 || (ys.len() - 1) * (xs.len() - 1) < 2 {
                continue;
            }
            let nr = ys.len() - 1;
            let nc_g = xs.len() - 1;
            if cid == 0 {
                if nc_g < 2 {
                    continue;
                }
                let r_end = (y0 + bh).min(mh);
                let c_end = (x0 + bw).min(mw);
                let mut reg_sum = 0.0f32;
                let mut reg_cnt = 0usize;
                for rr in y0..r_end {
                    for cc in x0..c_end {
                        reg_sum += p_at(0, rr, cc);
                        reg_cnt += 1;
                    }
                }
                if reg_cnt == 0 || (reg_sum / reg_cnt as f32) < 0.82 {
                    continue;
                }
                if is_unruled_fp(x0, y0, bw, bh, &xs, &ys, &hl, &vl, &bin, sw, sh, noisy) {
                    continue;
                }
            }
            let mut par: Vec<usize> = (0..nr * nc_g).collect();
            fn fd(par: &mut [usize], mut a: usize) -> usize {
                while par[a] != a {
                    par[a] = par[par[a]];
                    a = par[a];
                }
                a
            }
            for r in 0..nr {
                let a0 = ys[r];
                let a1 = ys[r + 1];
                let s0 = (a0 as f32 + 0.25 * (a1 - a0) as f32) as usize;
                let s1 = ((a1 as f32 - 0.25 * (a1 - a0) as f32) as usize).max(s0 + 1);
                for c in 0..(nc_g - 1) {
                    let xv = xs[c + 1];
                    let has_v = (2 * s0..(2 * s1).min(sh))
                        .filter(|&yy| ((2 * xv).saturating_sub(3)..(2 * xv + 4).min(sw)).any(|xx| vl[yy * sw + xx] && (cid == 0 || lab_c[yy * sw + xx] == cid)))
                        .count() as f32
                        / (2 * s1 - 2 * s0).max(1) as f32
                        >= 0.5;
                    if !has_v {
                        let pmean: f32 = (s0..s1.min(mh))
                            .map(|rr| (xv.saturating_sub(1)..(xv + 2).min(mw)).map(|cc| p_at(2, rr, cc)).fold(0.0f32, f32::max))
                            .sum::<f32>()
                            / (s1 - s0).max(1) as f32;
                        if pmean < self.th_merge {
                            let ra = fd(&mut par, r * nc_g + c);
                            let rb = fd(&mut par, r * nc_g + c + 1);
                            par[ra] = rb;
                        }
                    }
                }
            }
            for c in 0..nc_g {
                let b0 = xs[c];
                let b1 = xs[c + 1];
                let s0 = (b0 as f32 + 0.25 * (b1 - b0) as f32) as usize;
                let s1 = ((b1 as f32 - 0.25 * (b1 - b0) as f32) as usize).max(s0 + 1);
                for r in 0..(nr - 1) {
                    let yv = ys[r + 1];
                    let has_h = (2 * s0..(2 * s1).min(sw))
                        .filter(|&xx| ((2 * yv).saturating_sub(3)..(2 * yv + 4).min(sh)).any(|yy| hl[yy * sw + xx] && (cid == 0 || lab_c[yy * sw + xx] == cid)))
                        .count() as f32
                        / (2 * s1 - 2 * s0).max(1) as f32
                        >= 0.5;
                    if !has_h {
                        let pmean: f32 = (s0..s1.min(mw))
                            .map(|cc| (yv.saturating_sub(1)..(yv + 2).min(mh)).map(|rr| p_at(1, rr, cc)).fold(0.0f32, f32::max))
                            .sum::<f32>()
                            / (s1 - s0).max(1) as f32;
                        if pmean < self.th_merge {
                            let ra = fd(&mut par, r * nc_g + c);
                            let rb = fd(&mut par, (r + 1) * nc_g + c);
                            par[ra] = rb;
                        }
                    }
                }
            }
            let mut grp: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
            for r in 0..nr {
                for c in 0..nc_g {
                    let root = fd(&mut par, r * nc_g + c);
                    grp.entry(root).or_default().push((r, c));
                }
            }
            let mut cells = Vec::new();
            for (_, v) in grp {
                let r0 = v.iter().map(|&(a, _)| a).min().unwrap();
                let r1 = v.iter().map(|&(a, _)| a).max().unwrap() + 1;
                let c0 = v.iter().map(|&(_, b)| b).min().unwrap();
                let c1 = v.iter().map(|&(_, b)| b).max().unwrap() + 1;
                cells.push(RawCell {
                    r0,
                    c0,
                    r1,
                    c1,
                    x0: xs[c0] as f32 * k_scale,
                    y0: ys[r0] as f32 * k_scale,
                    x1: xs[c1] as f32 * k_scale,
                    y1: ys[r1] as f32 * k_scale,
                    quad: None,
                });
            }
            cells.sort_by_key(|c| (c.r0, c.c0, c.r1, c.c1));
            out.push(RawTable {
                box_rect: [
                    x0 as f32 * k_scale,
                    y0 as f32 * k_scale,
                    (x0 + bw) as f32 * k_scale,
                    (y0 + bh) as f32 * k_scale,
                ],
                quad: None,
                rows: ys.iter().map(|&v| v as f32 * k_scale).collect(),
                cols: xs.iter().map(|&v| v as f32 * k_scale).collect(),
                cells,
                n_rows: nr,
                n_cols: nc_g,
                ruled: cid > 0,
            });
        }
        Ok((out, TableInfoJson { skew: 0.0, noisy }))
    }
}

pub fn rot_pts_flat(pts: &[[f32; 2]], k: usize, mut w: usize, mut h: usize) -> Vec<[f32; 2]> {
    let mut out = pts.to_vec();
    for _ in 0..(k % 4) {
        for p in &mut out {
            let x = p[0];
            let y = p[1];
            p[0] = y;
            p[1] = (w as f32 - 1.0) - x;
        }
        std::mem::swap(&mut w, &mut h);
    }
    out
}

fn order_cell_items(mut items: Vec<(f32, f32, f32, String)>) -> String {
    if items.len() <= 1 {
        return items.into_iter().map(|x| x.3).collect::<Vec<_>>().join(" ").trim().to_string();
    }
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rows: Vec<(f32, f32, Vec<(f32, String)>)> = Vec::new();
    for (yc, h, x0, txt) in items {
        if let Some(last) = rows.last_mut() {
            let tol = 6.0f32.max(0.45 * h.min(last.1));
            if (yc - last.0).abs() <= tol {
                let n = last.2.len() as f32;
                last.0 = (last.0 * n + yc) / (n + 1.0);
                last.1 = last.1.min(h);
                last.2.push((x0, txt));
                continue;
            }
        }
        rows.push((yc, h, vec![(x0, txt)]));
    }
    let mut parts = Vec::new();
    for (_, _, mut ritems) in rows {
        ritems.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, t) in ritems {
            if !t.is_empty() {
                parts.push(t);
            }
        }
    }
    parts.join(" ").trim().to_string()
}

pub fn to_csv(grid: &[Vec<String>]) -> String {
    let q = |s: &str| -> String {
        if s.contains(',') || s.contains('"') || s.contains('\n') {
            format!("\"{}\"", s.replace('"', "\"\""))
        } else {
            s.to_string()
        }
    };
    grid.iter()
        .map(|row| row.iter().map(|v| q(v)).collect::<Vec<_>>().join(","))
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_unruled_fp(
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    xs: &[usize],
    ys: &[usize],
    hl: &[bool],
    vl: &[bool],
    bin: &[bool],
    sw: usize,
    sh: usize,
    noisy: bool,
) -> bool {
    let x0_s = 2 * x0;
    let y0_s = 2 * y0;
    let x1_s = (2 * (x0 + bw)).min(sw);
    let y1_s = (2 * (y0 + bh)).min(sh);
    if x1_s <= x0_s || y1_s <= y0_s {
        return false;
    }
    let rows_s = y1_s - y0_s;
    let cols_s = x1_s - x0_s;

    let mut vsep = 0usize;
    if xs.len() > 2 {
        for &x in &xs[1..xs.len() - 1] {
            let cx = 2 * x;
            if cx >= x0_s && cx < x1_s {
                let xa = cx.saturating_sub(4).max(x0_s);
                let xb = (cx + 5).min(x1_s);
                let hit = (y0_s..y1_s)
                    .filter(|&yy| (xa..xb).any(|xx| vl[yy * sw + xx]))
                    .count();
                if hit as f32 / rows_s as f32 >= 0.25 {
                    vsep += 1;
                }
            }
        }
    }
    let vmax = (x0_s..x1_s)
        .map(|xx| {
            (y0_s..y1_s).filter(|&yy| vl[yy * sw + xx]).count() as f32 / rows_s as f32
        })
        .fold(0.0f32, f32::max);
    let hmax = (y0_s..y1_s)
        .map(|yy| {
            (x0_s..x1_s).filter(|&xx| hl[yy * sw + xx]).count() as f32 / cols_s as f32
        })
        .fold(0.0f32, f32::max);

    if !(vsep == 0 && (vmax < 0.50 || hmax < 0.20)) {
        return false;
    }
    if ys.len() < 3 {
        return true;
    }

    let mut col_cnt = vec![0usize; cols_s];
    let mut tb_sum = 0usize;
    for yy in y0_s..y1_s {
        let base = yy * sw;
        for (dx, xx) in (x0_s..x1_s).enumerate() {
            let idx = base + xx;
            if bin[idx] && !hl[idx] && !vl[idx] {
                col_cnt[dx] += 1;
                tb_sum += 1;
            }
        }
    }
    let tink = tb_sum as f32 / (rows_s * cols_s) as f32;
    let col_prof: Vec<f32> = col_cnt.iter().map(|&c| c as f32 / rows_s as f32).collect();
    if !noisy {
        if tink > 0.22 && hmax < 0.20 {
            return true;
        }
        let low_frac = col_prof.iter().filter(|&&v| v < 0.02).count() as f32 / cols_s as f32;
        if hmax < 0.20 && low_frac < 0.06 {
            return true;
        }
    }
    if tink < 0.25 && xs.len() > 2 {
        let mut sm_col = vec![0.0f32; cols_s];
        for i in 0..cols_s {
            let mut s = col_prof[i];
            if i > 0 {
                s += col_prof[i - 1];
            }
            if i + 1 < cols_s {
                s += col_prof[i + 1];
            }
            sm_col[i] = s / 3.0;
        }
        let mut gut_sum = 0.0f32;
        let mut gut_cnt = 0usize;
        let denom = tink.max(1e-4);
        for &x in &xs[1..xs.len() - 1] {
            let cx = 2 * x;
            if cx >= x0_s && cx < x1_s {
                let rel = cx - x0_s;
                let a = rel.saturating_sub(3);
                let b = (rel + 4).min(cols_s);
                let mn = sm_col[a..b].iter().copied().fold(1.0f32, f32::min);
                gut_sum += mn / denom;
                gut_cnt += 1;
            }
        }
        if gut_cnt > 0 && (gut_sum / gut_cnt as f32) > 0.20 {
            return true;
        }
    }
    false
}

fn erase_border_lines(work: &mut [u8], ink: &mut [bool], w: usize, h: usize, bg_val: u8) {
    let ink0 = ink.to_vec();
    let mut h_erase = vec![false; w * h];
    let hb = h.min(((0.22 * h as f32).round() as usize).max(5));
    let min_run_h = ((0.42 * w as f32) as usize).max(10);
    for y in (0..hb).chain((h.saturating_sub(hb).max(hb))..h) {
        let row = &ink0[y * w..(y + 1) * w];
        let is_top = y < hb;
        let rcnt = row.iter().filter(|&&v| v).count();
        let runs: Vec<(usize, usize)> = if rcnt as f32 / w.max(1) as f32 >= 0.50 {
            vec![(0, w)]
        } else {
            let mut v = Vec::new();
            let mut x = 0usize;
            while x < w {
                if !row[x] {
                    x += 1;
                    continue;
                }
                let mut xe = x + 1;
                while xe < w && row[xe] {
                    xe += 1;
                }
                if xe - x >= min_run_h {
                    v.push((x, xe));
                }
                x = xe;
            }
            v
        };
        for (x0, x1) in runs {
            for x in x0..x1 {
                if !row[x] {
                    continue;
                }
                let blocked = if is_top {
                    ((y + 2).min(h)..(y + 5).min(h)).any(|yy| ink0[yy * w + x])
                } else {
                    (y.saturating_sub(4)..y.saturating_sub(1)).any(|yy| ink0[yy * w + x])
                };
                if !blocked {
                    h_erase[y * w + x] = true;
                }
            }
        }
    }

    let mut v_erase = vec![false; w * h];
    let wb = w.min(((0.20 * w as f32).round() as usize).max(5));
    let min_run_v = ((0.50 * h as f32) as usize).max(8);
    for x in (0..wb).chain((w.saturating_sub(wb).max(wb))..w) {
        let is_left = x < wb;
        let ccnt = (0..h).filter(|&y| ink0[y * w + x]).count();
        let runs: Vec<(usize, usize)> = if ccnt as f32 / h.max(1) as f32 >= 0.52 {
            vec![(0, h)]
        } else {
            let mut v = Vec::new();
            let mut y = 0usize;
            while y < h {
                if !ink0[y * w + x] {
                    y += 1;
                    continue;
                }
                let mut ye = y + 1;
                while ye < h && ink0[ye * w + x] {
                    ye += 1;
                }
                if ye - y >= min_run_v {
                    v.push((y, ye));
                }
                y = ye;
            }
            v
        };
        for (y0, y1) in runs {
            for y in y0..y1 {
                if !ink0[y * w + x] {
                    continue;
                }
                let blocked = if is_left {
                    ((x + 2).min(w)..(x + 5).min(w)).any(|xx| ink0[y * w + xx])
                } else {
                    (x.saturating_sub(4)..x.saturating_sub(1)).any(|xx| ink0[y * w + xx])
                };
                if !blocked {
                    v_erase[y * w + x] = true;
                }
            }
        }
    }

    for i in 0..w * h {
        if h_erase[i] || v_erase[i] {
            work[i] = bg_val;
            ink[i] = false;
        }
    }
}

pub fn clean_cell_crop(
    gray: &GrayImage,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    pol: &str,
    ys_scale: f32,
) -> Vec<([[f32; 2]; 4], GrayImage)> {
    let ext = 2isize;
    let ix0 = (x0.round() as isize - ext).clamp(0, gray.w as isize) as usize;
    let iy0 = (y0.round() as isize - ext).clamp(0, gray.h as isize) as usize;
    let ix1 = (x1.round() as isize + ext).clamp(0, gray.w as isize) as usize;
    let iy1 = (y1.round() as isize + ext).clamp(0, gray.h as isize) as usize;
    if ix1 < ix0 + 8 || iy1 < iy0 + 8 {
        return Vec::new();
    }
    let sub_p = polar(&gray.crop_rect(ix0, iy0, ix1, iy1), pol);
    let w = sub_p.w;
    let h = sub_p.h;
    let sub_f: Vec<f32> = sub_p.data.iter().map(|&v| v as f32).collect();
    let bg = quantile_f32(&sub_f, 0.85);
    let mn = sub_f.iter().copied().fold(f32::INFINITY, f32::min);
    if bg - mn < 36.0 {
        return Vec::new();
    }
    let bg_val = bg.round().clamp(0.0, 255.0) as u8;
    let mut work = sub_p.data;
    let mut ink: Vec<bool> = work.iter().map(|&v| (v as f32) < bg - 30.0).collect();
    erase_border_lines(&mut work, &mut ink, w, h, bg_val);

    let ext_u = ext as usize;
    if h > 6 && w > 6 && ext_u > 0 {
        let mut any_inner = false;
        for y in ext_u..(h - ext_u) {
            for x in ext_u..(w - ext_u) {
                if ink[y * w + x] {
                    any_inner = true;
                    break;
                }
            }
            if any_inner {
                break;
            }
        }
        if !any_inner {
            return Vec::new();
        }
        let ink_u8: Vec<u8> = ink.iter().map(|&v| u8::from(v) * 255).collect();
        let (_, lab, _) = connected_components_8(&ink_u8, w, h);
        let mut touch_inner = HashSet::new();
        for y in ext_u..(h - ext_u) {
            for x in ext_u..(w - ext_u) {
                let l = lab[y * w + x];
                if l > 0 {
                    touch_inner.insert(l);
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                let is_outer = y < ext_u || y >= h - ext_u || x < ext_u || x >= w - ext_u;
                if is_outer {
                    let i = y * w + x;
                    let l = lab[i];
                    if l > 0 && !touch_inner.contains(&l) {
                        work[i] = bg_val;
                        ink[i] = false;
                    }
                }
            }
        }
    }

    let n_ink = ink.iter().filter(|&&v| v).count();
    if n_ink < 4 || n_ink > (0.55 * (w * h) as f32) as usize {
        return Vec::new();
    }

    let mut bands: Vec<(usize, usize)> = Vec::new();
    let ys_s = ys_scale.max(1.0);
    let split_h = (40.0 * ys_s).round() as usize;
    let min_gap = ((3.0 * ys_s).round() as usize).max(3);
    let min_band_h = ((4.0 * ys_s).round() as usize).max(4);
    if h >= split_h {
        let rp: Vec<usize> = (0..h)
            .map(|y| (0..w).filter(|&x| ink[y * w + x]).count())
            .collect();
        let mut y = 0usize;
        while y < h {
            while y < h && rp[y] <= 1 {
                y += 1;
            }
            if y >= h {
                break;
            }
            let mut ye = y;
            let mut gap = 0usize;
            let mut last_on = y;
            while ye < h {
                if rp[ye] > 1 {
                    last_on = ye;
                    gap = 0;
                } else {
                    gap += 1;
                    if gap >= min_gap {
                        break;
                    }
                }
                ye += 1;
            }
            let max_rp = rp[y..=last_on].iter().copied().max().unwrap_or(0);
            if last_on - y + 1 >= min_band_h && max_rp >= 3 {
                bands.push((y, last_on + 1));
            }
            y = ye;
        }
    }
    if bands.is_empty() {
        let mut ymin = usize::MAX;
        let mut ymax = 0usize;
        for y in 0..h {
            if (0..w).any(|x| ink[y * w + x]) {
                ymin = ymin.min(y);
                ymax = ymax.max(y);
            }
        }
        if ymin == usize::MAX {
            return Vec::new();
        }
        bands.push((ymin, ymax + 1));
    }

    let mut out = Vec::with_capacity(bands.len());
    for (by0, by1) in bands {
        let mut bx0 = usize::MAX;
        let mut bx1 = 0usize;
        for x in 0..w {
            if (by0..by1).any(|y| ink[y * w + x]) {
                bx0 = bx0.min(x);
                bx1 = bx1.max(x + 1);
            }
        }
        if bx0 == usize::MAX {
            continue;
        }
        let bh_i = by1 - by0;
        let bw_i = bx1 - bx0;
        if bh_i < 4 || bw_i < 2 {
            continue;
        }
        let py = ((0.14 * bh_i as f32).round() as usize).max(2);
        let px = ((0.28 * bh_i as f32).round() as usize).max(4);
        let sub_band = GrayImage {
            w: bw_i,
            h: bh_i,
            data: (by0..by1)
                .flat_map(|y| work[y * w + bx0..y * w + bx1].iter().copied())
                .collect(),
        };
        let padded = copy_make_border_const(&sub_band, py, py, px, px, bg_val);
        let cleaned = tidy(&padded);
        let nw = ((cleaned.w as f32 * 32.0 / cleaned.h.max(1) as f32).round() as usize)
            .clamp(16, 1600);
        let crop_u8 = if cleaned.h >= 32 {
            resize_area_u8(&cleaned, nw, 32)
        } else {
            resize_bicubic_u8(&cleaned, nw, 32)
        };
        let q = [
            [(ix0 + bx0) as f32 - px as f32, (iy0 + by0) as f32 - py as f32],
            [(ix0 + bx1) as f32 + px as f32, (iy0 + by0) as f32 - py as f32],
            [(ix0 + bx1) as f32 + px as f32, (iy0 + by1) as f32 + py as f32],
            [(ix0 + bx0) as f32 - px as f32, (iy0 + by1) as f32 + py as f32],
        ];
        out.push((q, crop_u8));
    }
    out
}

pub fn finish_tables(
    tables: &[RawTable],
    g_tab: &GrayImage,
    g_read: &GrayImage,
    orig_w: usize,
    orig_h: usize,
    lines_oriented: &[([[f32; 2]; 4], String, f32)],
    side: bool,
    up: bool,
    reader: Option<&LineReader>,
    pol: &str,
    code: Option<&CodeSpecialist>,
    ys_scale: f32,
) -> Result<(Vec<TableJson>, Vec<([[f32; 2]; 4], String, f32)>), String> {
    if tables.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let k = usize::from(side) + if up { 2 } else { 0 };
    let back_quad = |q: &[[f32; 2]; 4]| -> [[f32; 2]; 4] {
        let v = rot_pts_flat(q, (4 - k) % 4, g_tab.w, g_tab.h);
        [
            [(v[0][0] * 10.0).round() / 10.0, (v[0][1] * 10.0).round() / 10.0],
            [(v[1][0] * 10.0).round() / 10.0, (v[1][1] * 10.0).round() / 10.0],
            [(v[2][0] * 10.0).round() / 10.0, (v[2][1] * 10.0).round() / 10.0],
            [(v[3][0] * 10.0).round() / 10.0, (v[3][1] * 10.0).round() / 10.0],
        ]
    };
    let rect_poly = |r: [f32; 4]| [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]];

    let _ = (orig_w, orig_h);
    let mut grids: Vec<Vec<Vec<String>>> = tables
        .iter()
        .map(|t| vec![vec![String::new(); t.n_cols]; t.n_rows])
        .collect();
    #[derive(Clone, Default)]
    struct CellMeta {
        force: bool,
        touch: bool,
        orig_cf: f32,
    }
    let mut cell_meta: Vec<HashMap<(usize, usize), CellMeta>> =
        vec![HashMap::new(); tables.len()];

    if !lines_oriented.is_empty() {
        let lb: Vec<[f32; 4]> = lines_oriented
            .iter()
            .map(|(q, _, _)| {
                [
                    q.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min),
                    q.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min),
                    q.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max),
                    q.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max),
                ]
            })
            .collect();
        let la: Vec<f32> = lb
            .iter()
            .map(|b| ((b[2] - b[0]) * (b[3] - b[1])).max(1e-6))
            .collect();

        for (ti, t) in tables.iter().enumerate() {
            if t.cells.is_empty() {
                continue;
            }
            let tx0 = t.cells.iter().map(|c| c.x0).fold(f32::INFINITY, f32::min);
            let ty0 = t.cells.iter().map(|c| c.y0).fold(f32::INFINITY, f32::min);
            let tx1 = t.cells.iter().map(|c| c.x1).fold(f32::NEG_INFINITY, f32::max);
            let ty1 = t.cells.iter().map(|c| c.y1).fold(f32::NEG_INFINITY, f32::max);

            let mut buckets: HashMap<(usize, usize), Vec<(f32, f32, f32, String)>> = HashMap::new();
            let mut line_cnt: HashMap<(usize, usize), usize> = HashMap::new();
            let mut line_cf: HashMap<(usize, usize), f32> = HashMap::new();
            let mut line_touch: HashMap<(usize, usize), bool> = HashMap::new();

            for (li, lbb) in lb.iter().enumerate() {
                if lbb[2] <= tx0 || lbb[0] >= tx1 || lbb[3] <= ty0 || lbb[1] >= ty1 {
                    continue;
                }
                let lh = (lbb[3] - lbb[1]).max(1.0);
                let mut best_c = None;
                let mut best_a = 0.0f32;
                let mut ias = Vec::with_capacity(t.cells.len());
                let mut multi_rc: HashSet<(usize, usize)> = HashSet::new();
                for (ci, c) in t.cells.iter().enumerate() {
                    let iw = (lbb[2].min(c.x1) - lbb[0].max(c.x0)).max(0.0);
                    let ih = (lbb[3].min(c.y1) - lbb[1].max(c.y0)).max(0.0);
                    let ia = iw * ih;
                    ias.push(ia);
                    if ia > best_a {
                        best_a = ia;
                        best_c = Some(ci);
                    }
                    let cw = c.x1 - c.x0;
                    if iw >= (0.25 * cw).max(6.0) && ih >= 0.45 * lh {
                        multi_rc.insert((c.r0, c.c0));
                    }
                }
                if multi_rc.len() >= 2 {
                    for rc in multi_rc {
                        cell_meta[ti].entry(rc).or_default().force = true;
                    }
                    continue;
                }
                if best_a >= 0.20 * la[li] && best_a < 0.50 * la[li] {
                    for (ci, &ia) in ias.iter().enumerate() {
                        if ia >= 0.18 * la[li] {
                            let c = &t.cells[ci];
                            cell_meta[ti].entry((c.r0, c.c0)).or_default().force = true;
                        }
                    }
                    continue;
                }
                if let Some(ci) = best_c {
                    if best_a > 0.0 && best_a >= 0.5 * la[li] {
                        let c = &t.cells[ci];
                        let rc = (c.r0, c.c0);
                        let cf = lines_oriented[li].2;
                        buckets.entry(rc).or_default().push((
                            0.5 * (lbb[1] + lbb[3]),
                            lh,
                            lbb[0],
                            lines_oriented[li].1.clone(),
                        ));
                        *line_cnt.entry(rc).or_insert(0) += 1;
                        let cur_cf = line_cf.entry(rc).or_insert(1.0);
                        if cf < *cur_cf {
                            *cur_cf = cf;
                        }
                        let m_pad = (0.25 * lh).max(3.5);
                        let near_border = lbb[0] <= c.x0 + m_pad
                            || lbb[2] >= c.x1 - m_pad
                            || lbb[1] <= c.y0 + m_pad
                            || lbb[3] >= c.y1 - m_pad;
                        let strictly_inside = lbb[0] >= c.x0 + 1.5
                            && lbb[2] <= c.x1 - 1.5
                            && lbb[1] >= c.y0 + 1.5
                            && lbb[3] <= c.y1 - 1.5;
                        let touches = cf < 0.94 || (near_border && !(cf >= 0.985 && strictly_inside));
                        if touches {
                            line_touch.insert(rc, true);
                        }
                    }
                }
            }
            for (rc, items) in buckets {
                grids[ti][rc.0][rc.1] = order_cell_items(items);
                if line_cnt.get(&rc).copied().unwrap_or(0) == 1
                    && line_touch.get(&rc).copied().unwrap_or(false)
                {
                    let m = cell_meta[ti].entry(rc).or_default();
                    m.touch = true;
                    m.orig_cf = line_cf.get(&rc).copied().unwrap_or(1.0);
                }
            }
        }
    }

    let mut rec_extra = Vec::new();
    if let Some(rd) = reader {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Mode {
            Force,
            Empty,
            Touch,
        }
        struct CandBand {
            ti: usize,
            r0: usize,
            c0: usize,
            mode: Mode,
            orig_cf: f32,
            q: [[f32; 2]; 4],
            crop: GrayImage,
        }

        let mut cands: Vec<CandBand> = Vec::new();
        let mut seen = HashSet::new();
        for (ti, t) in tables.iter().enumerate() {
            for c in &t.cells {
                if !seen.insert((ti, c.r0, c.c0)) {
                    continue;
                }
                let cw = c.x1 - c.x0;
                let ch = c.y1 - c.y0;
                let meta = cell_meta[ti].get(&(c.r0, c.c0)).cloned().unwrap_or_default();
                let is_empty = grids[ti][c.r0][c.c0].is_empty();
                let ys_s = ys_scale.max(1.0);
                let mode = if meta.force {
                    if !(10.0..=420.0).contains(&cw) || !(10.0..=(140.0 * ys_s)).contains(&ch) {
                        continue;
                    }
                    Mode::Force
                } else if is_empty {
                    if !(10.0..=340.0).contains(&cw) || !(10.0..=(112.0 * ys_s)).contains(&ch) {
                        continue;
                    }
                    Mode::Empty
                } else if meta.touch {
                    if !(10.0..=300.0).contains(&cw) || !(10.0..=(112.0 * ys_s)).contains(&ch) {
                        continue;
                    }
                    Mode::Touch
                } else {
                    continue;
                };
                for (q_b, cr_b) in clean_cell_crop(g_read, c.x0, c.y0, c.x1, c.y1, pol, ys_scale) {
                    cands.push(CandBand {
                        ti,
                        r0: c.r0,
                        c0: c.c0,
                        mode,
                        orig_cf: meta.orig_cf,
                        q: q_b,
                        crop: cr_b,
                    });
                }
            }
        }
        if !cands.is_empty() {
            let crops: Vec<GrayImage> = cands.iter().map(|x| x.crop.clone()).collect();
            let res = rd.run(&crops, false, 0)?;
            let mut texts: Vec<String> = res.iter().map(|r| r.text.clone()).collect();
            let mut confs: Vec<f32> = res.iter().map(|r| r.conf).collect();
            if let Some(cspec) = code {
                let mut elig_idx = Vec::new();
                let mut elig_crops = Vec::new();
                for (i, r) in res.iter().enumerate() {
                    let mut min_c = r.conf;
                    for (&cid, &pr) in r.raw_ids.iter().zip(r.raw_probs.iter()) {
                        if cid > 0 && pr < min_c {
                            min_c = pr;
                        }
                    }
                    if cspec.eligible(&r.text, r.conf.min(min_c)) {
                        elig_idx.push(i);
                        elig_crops.push(crops[i].clone());
                    }
                }
                if !elig_crops.is_empty() {
                    let c_outs = cspec.read.run(&elig_crops, false, 0)?;
                    for (i, co) in elig_idx.into_iter().zip(c_outs) {
                        if !co.text.is_empty() && co.conf > confs[i] {
                            texts[i] = co.text;
                            confs[i] = co.conf;
                        }
                    }
                }
            }

            let mut grp: Vec<(usize, usize, usize, Mode, f32, Vec<([[f32; 2]; 4], String, f32)>)> =
                Vec::new();
            let mut grp_map: HashMap<(usize, usize, usize), usize> = HashMap::new();
            for ((cand, txt_raw), cf) in cands.into_iter().zip(texts).zip(confs) {
                let txt = txt_raw.trim().to_string();
                if txt.is_empty() {
                    continue;
                }
                let key = (cand.ti, cand.r0, cand.c0);
                if let Some(&idx) = grp_map.get(&key) {
                    grp[idx].5.push((cand.q, txt, cf));
                } else {
                    grp_map.insert(key, grp.len());
                    grp.push((
                        cand.ti,
                        cand.r0,
                        cand.c0,
                        cand.mode,
                        cand.orig_cf,
                        vec![(cand.q, txt, cf)],
                    ));
                }
            }

            for (ti, r0, c0, mode, orig_cf, bands) in grp {
                let joined = bands
                    .iter()
                    .map(|b| b.1.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
                    .trim()
                    .to_string();
                let min_cf = bands.iter().map(|b| b.2).fold(f32::INFINITY, f32::min);
                if joined.is_empty() {
                    continue;
                }
                let old_empty = grids[ti][r0][c0].is_empty();
                let accept = match mode {
                    Mode::Force => min_cf >= 0.52,
                    Mode::Empty => min_cf >= 0.52 && old_empty,
                    Mode::Touch => {
                        (min_cf >= orig_cf - 0.02) || (orig_cf < 0.94 && min_cf >= 0.65)
                    }
                };
                if accept {
                    grids[ti][r0][c0] = joined.clone();
                    if old_empty {
                        rec_extra.push((
                            back_quad(&bands[0].0),
                            joined,
                            (min_cf * 1000.0).round() / 1000.0,
                        ));
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(tables.len());
    for (t, grid) in tables.iter().zip(grids) {
        let cells = t
            .cells
            .iter()
            .map(|c| TableCellJson {
                r0: c.r0,
                c0: c.c0,
                r1: c.r1,
                c1: c.c1,
                poly: back_quad(&c.quad.unwrap_or_else(|| rect_poly([c.x0, c.y0, c.x1, c.y1]))),
                text: grid[c.r0][c.c0].clone(),
            })
            .collect();
        let csv = to_csv(&grid);
        out.push(TableJson {
            box_poly: back_quad(&t.quad.unwrap_or_else(|| rect_poly(t.box_rect))),
            n_rows: t.n_rows,
            n_cols: t.n_cols,
            cells,
            grid,
            ruled: t.ruled,
            csv,
        });
    }
    Ok((out, rec_extra))
}
