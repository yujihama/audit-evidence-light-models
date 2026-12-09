use crate::imgproc::{
    connected_components_8, morph_close_bin, resize_area_rgb, rot90_rgb, RgbImage,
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

        fn split_1d(m_loc: &[bool], p_loc: &[f32], sw: usize, sh: usize) -> Vec<Vec<bool>> {
            let (prof, ax, n): (Vec<f32>, usize, usize) = if sw as f32 >= 1.55 * sh as f32 && sw >= 16 {
                let pr = (0..sw)
                    .map(|x| {
                        (0..sh)
                            .filter(|&y| m_loc[y * sw + x])
                            .map(|y| p_loc[y * sw + x])
                            .sum::<f32>()
                    })
                    .collect();
                (pr, 1, sw)
            } else if sh as f32 >= 1.55 * sw as f32 && sh >= 16 {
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
            let pks: Vec<usize> = (0..n)
                .filter(|&i| {
                    sm[i] >= 0.35 * smax
                        && sm[i] >= sm[i.saturating_sub(1)]
                        && sm[i] >= sm[(i + 1).min(n - 1)]
                })
                .collect();
            let min_sep = ((0.35 * n as f32) as usize).max(6);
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
                    if ratio < 0.72 && best.map_or(true, |(br, _)| ratio < br) {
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
            let mut res = Vec::new();
            if m1.iter().any(|&v| v) {
                res.push(m1);
            }
            if m2.iter().any(|&v| v) {
                res.push(m2);
            }
            res
        }

        // Candidate: (gx0, gy0, gbw, gbh, sub_t_mask, score)
        let mut cand: Vec<(usize, usize, usize, usize, Vec<bool>, f32)> = Vec::new();
        let mut used_hi = vec![false; mw * mh];

        // Pass 1: p > self.th (multi-core Voronoi split + 1D valley split)
        let mask1: Vec<u8> = p.iter().map(|&v| u8::from(v > self.th) * 255).collect();
        let (n1, lab1, st1) = connected_components_8(&mask1, mw, mh);
        for k in 1..n1 {
            let [lx0_i, ly0_i, lbw_i, lbh_i, larea] = st1[k];
            if larea < 12 || lbw_i < 4 || lbh_i < 3 {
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
                        if pv > 0.68 {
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
                .filter(|&cid| cst[cid][4] >= 8)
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
                    .all(|o| (c_info.cx - o.cx).powi(2) + (c_info.cy - o.cy).powi(2) >= 36.0)
                {
                    sel_cores.push(c_info);
                }
            }
            let pieces: Vec<Vec<bool>> = if sel_cores.len() >= 2 {
                // Linear-time multi-source BFS Euclidean Voronoi propagation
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
                for sm_ in split_1d(&pm_r, &p_r, rbw, rbh) {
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
                    if area_t < 10 || gbw < 3 || gbh < 3 {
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

        // Pass 2: Hysteresis rescue on p > th_grow for unaccepted peaks >= 0.45 (or th_lo)
        let th_grow = if self.th_lo > 0.0 {
            self.th_lo.min(0.22)
        } else {
            0.22
        };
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
            let mut pmax = 0.0f32;
            let mut psum = 0.0f32;
            let mut cnt = 0usize;
            for y in 0..lbh {
                for x in 0..lbw {
                    let g_idx = (ly0 + y) * mw + (lx0 + x);
                    if lab2[g_idx] == k as i32 {
                        comp[y * lbw + x] = true;
                        let pv = p[g_idx];
                        if pv > pmax {
                            pmax = pv;
                        }
                        psum += pv;
                        cnt += 1;
                    }
                }
            }
            if pmax >= 0.45 {
                if larea < 9 || lbw < 3 || lbh < 3 {
                    continue;
                }
            } else if self.th_lo > 0.0 && pmax >= self.th_lo {
                if larea < 12 || lbw < 4 || lbh < 3 {
                    continue;
                }
            } else {
                continue;
            }
            cand.push((lx0, ly0, lbw, lbh, comp, psum / cnt.max(1) as f32));
        }

        struct CandItem {
            box_px: [i32; 4],
            score: f32,
            crop_img: RgbImage,
            crop_128: RgbImage,
            p_seal: f32,
        }
        let is_color = !cand.is_empty()
            && small
                .data
                .chunks_exact(3)
                .any(|c| (c[0] as i32 - c[2] as i32).abs() >= 18);
        if is_color && !cand.is_empty() {
            let max_s1_span = ((0.26 * sw.min(sh) as f32 / 4.0).round() as usize).max(32);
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
                            let r = small.data[s_idx] as i32;
                            let g = small.data[s_idx + 1] as i32;
                            let b = small.data[s_idx + 2] as i32;
                            let t_red = (r - g >= 26) && (r - b >= 20) && (r >= 70) && (3 * (r - g) >= 2 * (r - b));
                            let t_blu = (b - r >= 22) && (b - g >= 12) && (b >= 65);
                            if t_red || t_blu {
                                c_ink[y * cw_s + x] = 255;
                            }
                        }
                    }
                    let closed = morph_close_bin(&c_ink, cw_s, ch_s, 9, 9);
                    let (nci, _, sti) = connected_components_8(&closed, cw_s, ch_s);
                    for ki in 1..nci {
                        let [ix0, iy0, ibw, ibh, iarea] = sti[ki];
                        if iarea < 25 || ibw < 8 || ibh < 8 {
                            continue;
                        }
                        let mx0 = (sx0 + ix0 as usize) / 4;
                        let my0 = (sy0 + iy0 as usize) / 4;
                        let mx1 = ((sx0 + (ix0 + ibw) as usize + 3) / 4).min(mw);
                        let my1 = ((sy0 + (iy0 + ibh) as usize + 3) / 4).min(mh);
                        if mx1 >= mx0 + 3 && my1 >= my0 + 3 && (mx1 - mx0).max(my1 - my0) <= max_s1_span {
                            let mbw = mx1 - mx0;
                            let mbh = my1 - my0;
                            let mut psum_m = 0.0f32;
                            for yy in my0..my1 {
                                for xx in mx0..mx1 {
                                    psum_m += p[yy * mw + xx];
                                }
                            }
                            refined.push((mx0, my0, mbw, mbh, vec![true; mbw * mbh], psum_m / (mbw * mbh) as f32));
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
                let mut seed_w = vec![false; ww * wh];
                let mut other_u8 = vec![0u8; ww * wh];
                let mut any_other = false;
                let mut seed_cnt = 0usize;
                for y in wy0..wy1 {
                    let ly = y - wy0;
                    for x in wx0..wx1 {
                        let lx = x - wx0;
                        let s_idx = (y * sw + x) * 3;
                        let r = small.data[s_idx] as i32;
                        let g = small.data[s_idx + 1] as i32;
                        let b = small.data[s_idx + 2] as i32;
                        let w_idx = ly * ww + lx;
                        red[w_idx] = (r - g >= 22) && (r - b >= 16) && (r >= 70) && (3 * (r - g) >= 2 * (r - b));
                        blu[w_idx] = (b - r >= 22) && (b - g >= 12) && (b >= 65);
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
                    Some(crate::imgproc::dilate_rect_bin(&other_u8, ww, wh, 5, 5))
                } else {
                    None
                };
                let n_red = (0..ww * wh).filter(|&i| red[i] && seed_w[i]).count();
                let n_blu = (0..ww * wh).filter(|&i| blu[i] && seed_w[i]).count();
                let src_ink = if n_red >= n_blu { &red } else { &blu };
                let n_hit = n_red.max(n_blu);
                if n_hit >= 16 && n_hit >= ((0.05 * seed_cnt.max(1) as f32) as usize) {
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
                            let cx_s = 0.5 * (sx0 + sx1) as f32;
                            let cy_s = 0.5 * (sy0 + sy1) as f32;
                            let lim = 1.45 * span0 as f32;
                            sx0 = sx0.min(gx0_s.max(((cx_s - lim).round() as isize).max(0) as usize));
                            sy0 = sy0.min(gy0_s.max(((cy_s - lim).round() as isize).max(0) as usize));
                            sx1 = sx1.max(gx1_s.min(((cx_s + lim).round() as usize).min(sw)));
                            sy1 = sy1.max(gy1_s.min(((cy_s + lim).round() as usize).min(sh)));
                        }
                    }
                }
            }
            let ms = 0.16 * (sx1 - sx0).max(sy1 - sy0) as f32 + 4.0;
            let fx0 = ((sx0 as f32 - ms) / f).round() as i32;
            let fy0 = ((sy0 as f32 - ms) / f).round() as i32;
            let fx1 = ((sx1 as f32 + ms) / f).round() as i32;
            let fy1 = ((sy1 as f32 + ms) / f).round() as i32;
            let side = (fx1 - fx0).max(fy1 - fy0);
            if side <= 0 || (is_color && side > (0.42 * w_big.min(h_big) as f32) as i32) {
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
                crop_img,
                crop_128,
                p_seal: 0.0,
            });
        }
        if items.is_empty() || self.s3.is_empty() {
            return Ok(Vec::new());
        }

        let n_items = items.len();
        let mut p_acc = vec![0.0f32; n_items];
        let mut x128_shared: Option<Vec<f32>> = None;
        for checker in &self.s3 {
            let r = checker.res;
            let pl = r * r;
            let pout = if r == 128 {
                let x_ref = x128_shared.get_or_insert_with(|| {
                    let mut buf = vec![0.0f32; n_items * 3 * pl];
                    for (k, it) in items.iter().enumerate() {
                        for y in 0..128 {
                            for col in 0..128 {
                                let s = (y * 128 + col) * 3;
                                let d = k * 3 * pl + y * 128 + col;
                                buf[d] = it.crop_128.data[s] as f32 * inv255;
                                buf[d + pl] = it.crop_128.data[s + 1] as f32 * inv255;
                                buf[d + 2 * pl] = it.crop_128.data[s + 2] as f32 * inv255;
                            }
                        }
                    }
                    buf
                });
                checker.sess.run_f32(x_ref, &[n_items as i64, 3, 128, 128])?
            } else {
                let mut x3 = vec![0.0f32; n_items * 3 * pl];
                for (k, it) in items.iter().enumerate() {
                    let im_r = resize_area_rgb(&it.crop_img, r, r);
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
                checker.sess.run_f32(&x3, &[n_items as i64, 3, r as i64, r as i64])?
            };
            for k in 0..n_items {
                p_acc[k] += pout[0].data[k];
            }
        }
        let n_s3 = self.s3.len() as f32;
        let mut cands_ok = Vec::new();
        for (k, mut it) in items.into_iter().enumerate() {
            let ps = ((p_acc[k] / n_s3) * 1000.0).round() / 1000.0;
            if ps >= self.p_cand {
                it.p_seal = ps;
                cands_ok.push(it);
            }
        }
        if cands_ok.is_empty() {
            return Ok(Vec::new());
        }

        // Run NMS BEFORE s2 cleaner and PNG Base64 encoding
        cands_ok.sort_by(|a, b| {
            (b.p_seal >= self.p_sure)
                .cmp(&(a.p_seal >= self.p_sure))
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
                if inter / (aa + ab - inter) > 0.55 || (inter / aa > 0.80 && ab <= 3.2 * aa) {
                    drop = true;
                    break;
                }
            }
            if !drop {
                kept.push(o);
            }
        }

        // Run s2 cleaner & PNG encode ONLY on NMS survivors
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
        for (k, it) in kept.into_iter().enumerate() {
            let a = &ink_out.data[k * pl128..(k + 1) * pl128];
            let strong = a.iter().filter(|&&v| v > 0.7).count() as f32 / pl128 as f32;
            let level = i32::from(strong >= 0.01) + i32::from(strong >= 0.015 && it.score >= 0.7);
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
                p_seal: it.p_seal,
                sure: it.p_seal >= self.p_sure,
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
