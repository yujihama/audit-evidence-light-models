use crate::imgproc::{
    adaptive_threshold_mean_inv, blur_box_f32, connected_components_8, dilate_rect_bin,
    gaussian_blur_u8_sigma2, morph_close_bin, morph_close_u8_rect, morph_open_bin, quantile_f32,
    resize_area_u8, resize_bilinear_u8, rot90_u8, GrayImage,
};
use crate::ort_api::Session;
use crate::reader::{crop, LineReader};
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
    pub cells: Vec<RawCell>,
    pub n_rows: usize,
    pub n_cols: usize,
    pub ruled: bool,
}

pub struct TableFinder {
    pub sess: Arc<Session>,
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
            let (nkw, nkh) = if ax == 0 { (1, 5) } else { (5, 1) };
            let near = blur_box_f32(&bf, w, h, nkw, nkh);
            let (tkw, tkh) = if ax == 0 { (7, 1) } else { (1, 7) };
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

    pub fn oriented(
        &self,
        g_gray: &GrayImage,
        side: bool,
        up: bool,
    ) -> Result<(Vec<RawTable>, GrayImage, TableInfoJson), String> {
        let k = usize::from(side) + if up { 2 } else { 0 };
        let g = if k > 0 { rot90_u8(g_gray, k) } else { g_gray.clone() };
        let (tables, info) = self.find_tables(&g)?;
        Ok((tables, g, info))
    }

    pub fn find_tables(&self, g: &GrayImage) -> Result<(Vec<RawTable>, TableInfoJson), String> {
        let h = g.h;
        let w = g.w;
        let f = self.long_side as f32 / h.max(w).max(1) as f32;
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
            let h_open = morph_open_bin(&b, sw, sh, self.line_len, 1);
            let v_open = morph_open_bin(&b, sw, sh, 1, self.line_len);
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

            let eg = if cid > 0 { 10 } else { 4 };
            let er = if cid > 0 && noisy { 8 } else { 4 };
            if ys.is_empty() || ys[0] - y0 > er {
                ys.insert(0, y0);
            }
            if y0 + bh - 1 - *ys.last().unwrap() > er {
                ys.push(y0 + bh - 1);
            }
            if xs.is_empty() || xs[0] - x0 > eg {
                xs.insert(0, x0);
            }
            if x0 + bw - 1 - *xs.last().unwrap() > eg {
                xs.push(x0 + bw - 1);
            }
            if ys.len() < 2 || xs.len() < 2 || (ys.len() - 1) * (xs.len() - 1) < 2 {
                continue;
            }
            let nr = ys.len() - 1;
            let nc_g = xs.len() - 1;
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

pub fn finish_tables(
    tables: &[RawTable],
    g_tab: &GrayImage,
    orig_w: usize,
    orig_h: usize,
    lines_oriented: &[([[f32; 2]; 4], String)],
    side: bool,
    up: bool,
    reader: Option<&LineReader>,
    pol: &str,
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

    if !lines_oriented.is_empty() {
        let lb: Vec<[f32; 4]> = lines_oriented
            .iter()
            .map(|(q, _)| {
                [
                    q.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min),
                    q.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min),
                    q.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max),
                    q.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max),
                ]
            })
            .collect();
        let la: Vec<f32> = lb.iter().map(|b| (b[2] - b[0]) * (b[3] - b[1])).collect();

        for (ti, t) in tables.iter().enumerate() {
            let mut buckets: HashMap<(usize, usize), Vec<(f32, f32, f32, String)>> = HashMap::new();
            for (li, lbb) in lb.iter().enumerate() {
                let mut best_c = None;
                let mut best_a = 0.0f32;
                for (ci, c) in t.cells.iter().enumerate() {
                    let iw = (lbb[2].min(c.x1) - lbb[0].max(c.x0)).max(0.0);
                    let ih = (lbb[3].min(c.y1) - lbb[1].max(c.y0)).max(0.0);
                    let ia = iw * ih;
                    if ia > best_a {
                        best_a = ia;
                        best_c = Some(ci);
                    }
                }
                if let Some(ci) = best_c {
                    if best_a >= 0.5 * la[li] {
                        let c = &t.cells[ci];
                        buckets.entry((c.r0, c.c0)).or_default().push((
                            0.5 * (lbb[1] + lbb[3]),
                            (lbb[3] - lbb[1]).max(1.0),
                            lbb[0],
                            lines_oriented[li].1.clone(),
                        ));
                    }
                }
            }
            for ((r, c), items) in buckets {
                grids[ti][r][c] = order_cell_items(items);
            }
        }
    }

    let mut rec_extra = Vec::new();
    if let Some(rd) = reader {
        let mut cands = Vec::new();
        let mut seen = HashSet::new();
        for (ti, t) in tables.iter().enumerate() {
            for c in &t.cells {
                if !seen.insert((ti, c.r0, c.c0)) || !grids[ti][c.r0][c.c0].is_empty() {
                    continue;
                }
                let cw = c.x1 - c.x0;
                let ch = c.y1 - c.y0;
                if !(10.0..=320.0).contains(&cw) || !(10.0..=96.0).contains(&ch) {
                    continue;
                }
                let mx = ((0.14 * cw.min(ch)) as usize).max(3);
                let my = ((0.16 * ch) as usize).max(3);
                let ix0 = (c.x0.round() as i32 + mx as i32).max(0) as usize;
                let iy0 = (c.y0.round() as i32 + my as i32).max(0) as usize;
                let ix1 = (c.x1.round() as i32 - mx as i32).min(g_tab.w as i32).max(0) as usize;
                let iy1 = (c.y1.round() as i32 - my as i32).min(g_tab.h as i32).max(0) as usize;
                if ix1 < ix0 + 4 || iy1 < iy0 + 4 {
                    continue;
                }
                let sub = g_tab.crop_rect(ix0, iy0, ix1, iy1);
                if sub.data.len() < 24 {
                    continue;
                }
                let sub_f: Vec<f32> = sub.data.iter().map(|&v| v as f32).collect();
                let bg = quantile_f32(&sub_f, 0.88);
                let mn = sub_f.iter().copied().fold(f32::INFINITY, f32::min);
                if bg - mn < 45.0 {
                    continue;
                }
                let mut xs = Vec::new();
                let mut ys = Vec::new();
                for y in 0..sub.h {
                    for x in 0..sub.w {
                        if (sub.data[y * sub.w + x] as f32) < bg - 38.0 {
                            xs.push(x);
                            ys.push(y);
                        }
                    }
                }
                if xs.len() < 4 || xs.len() > (0.38 * sub.data.len() as f32) as usize {
                    continue;
                }
                let bx0 = ix0 as f32 + *xs.iter().min().unwrap() as f32;
                let bx1 = ix0 as f32 + *xs.iter().max().unwrap() as f32 + 1.0;
                let by0 = iy0 as f32 + *ys.iter().min().unwrap() as f32;
                let by1 = iy0 as f32 + *ys.iter().max().unwrap() as f32 + 1.0;
                let hh = (by1 - by0).max(0.65 * ch);
                let cy = 0.5 * (by0 + by1);
                let px = 0.25 * hh;
                let q = [
                    [bx0 - px, cy - 0.6 * hh],
                    [bx1 + px, cy - 0.6 * hh],
                    [bx1 + px, cy + 0.6 * hh],
                    [bx0 - px, cy + 0.6 * hh],
                ];
                if let Some(im_c) = crop(g_tab, &q, pol, false) {
                    cands.push((ti, c.r0, c.c0, q, im_c));
                }
            }
        }
        if !cands.is_empty() {
            let crops: Vec<GrayImage> = cands.iter().map(|x| x.4.clone()).collect();
            let res = rd.run(&crops, false, 0)?;
            for ((ti, r0, c0, q, _), r) in cands.into_iter().zip(res) {
                let txt = r.text.trim().to_string();
                if !txt.is_empty() && r.conf >= 0.55 && grids[ti][r0][c0].is_empty() {
                    grids[ti][r0][c0] = txt.clone();
                    rec_extra.push((back_quad(&q), txt, (r.conf * 1000.0).round() / 1000.0));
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
