use crate::imgproc::{
    connected_components_8, median_f32, median_u8, min_area_rect, quantile_f32, resize_area_u8,
    resize_bicubic_u8, resize_bilinear_u8, GrayImage,
};
use crate::ort_api::Session;
use std::collections::HashSet;
use std::sync::Arc;

pub type Quad = [[f32; 2]; 4];

pub fn order(pts: Quad) -> Quad {
    let mut p = pts;
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut l = [p[0], p[1]];
    l.sort_by(|a, b| a[1].total_cmp(&b[1]));
    let mut r = [p[2], p[3]];
    r.sort_by(|a, b| a[1].total_cmp(&b[1]));
    [l[0], r[0], r[1], l[1]]
}

#[inline]
pub fn quad_w_h(q: &Quad) -> (f32, f32) {
    let w = (q[1][0] - q[0][0]).hypot(q[1][1] - q[0][1]);
    let h = (q[3][0] - q[0][0]).hypot(q[3][1] - q[0][1]);
    (w, h)
}

#[inline]
pub fn quad_bbox(q: &Quad) -> [f32; 4] {
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for &[x, y] in q {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    [x0, y0, x1, y1]
}

#[inline]
pub fn quad_center(q: &Quad) -> [f32; 2] {
    [
        0.25 * (q[0][0] + q[1][0] + q[2][0] + q[3][0]),
        0.25 * (q[0][1] + q[1][1] + q[2][1] + q[3][1]),
    ]
}

pub fn boxes_from_map(
    prob: &[f32],
    hmap: &[f32],
    mw: usize,
    mh: usize,
    s: f32,
    th: f32,
    min_area: i32,
    pad_x: f32,
    pad_y: f32,
    raw: bool,
) -> (Vec<Quad>, Vec<f32>) {
    let m: Vec<u8> = prob.iter().map(|&p| u8::from(p > th)).collect();
    let (n, lab, stats) = connected_components_8(&m, mw, mh);
    if n <= 1 {
        return (Vec::new(), Vec::new());
    }
    let mut cnt = vec![0.0f64; n];
    let mut hs_acc = vec![0.0f64; n];
    let mut ps_acc = vec![0.0f64; n];
    for (idx, &l) in lab.iter().enumerate() {
        let lu = l as usize;
        cnt[lu] += 1.0;
        hs_acc[lu] += hmap[idx] as f64;
        ps_acc[lu] += prob[idx] as f64;
    }

    let mut out = Vec::new();
    let mut sc = Vec::new();
    for k in 1..n {
        if cnt[k] < min_area as f64 {
            continue;
        }
        let h_pred = (hs_acc[k] / cnt[k].max(1.0) * 32.0) as f32;
        let p_mean = (ps_acc[k] / cnt[k].max(1.0)) as f32;
        let x0 = stats[k][0] as usize;
        let y0 = stats[k][1] as usize;
        let bw = stats[k][2] as usize;
        let bh = stats[k][3] as usize;
        let mut pts = Vec::with_capacity(cnt[k] as usize);
        for dy in 0..bh {
            let row = (y0 + dy) * mw;
            for dx in 0..bw {
                if lab[row + x0 + dx] == k as i32 {
                    pts.push([(x0 + dx) as f32, (y0 + dy) as f32]);
                }
            }
        }
        let ((cx, cy), (mut a, mut b), ang) = if pts.len() >= 3 && bw.min(bh) > 1 {
            let (cx, cy, a, b, ang) = min_area_rect(&pts);
            ((cx, cy), (a, b), ang)
        } else {
            (
                (x0 as f32 + (bw as f32 - 1.0) * 0.5, y0 as f32 + (bh as f32 - 1.0) * 0.5),
                (bw as f32 - 1.0, bh as f32 - 1.0),
                0.0,
            )
        };
        a += 1.0;
        b += 1.0;
        let t = ang.to_radians();
        let mut u = [t.cos(), t.sin()];
        let mut v = [-u[1], u[0]];
        if b > a {
            std::mem::swap(&mut a, &mut b);
            let old_u = u;
            u = v;
            v = [-old_u[0], -old_u[1]];
        }
        a *= s;
        b *= s;
        let mut h_box = h_pred.clamp(1.6 * b, 2.8 * b);
        let mut l_box = if a + 0.5 * h_box >= 1.25 * h_box {
            a + 0.5 * h_box
        } else {
            a / 0.6
        };
        if !raw {
            l_box += 2.0 * pad_x * h_box;
            h_box *= 1.0 + 2.0 * pad_y;
        }
        let c = [(cx + 0.5) * s, (cy + 0.5) * s];
        let q = [
            [c[0] - l_box * 0.5 * u[0] - h_box * 0.5 * v[0], c[1] - l_box * 0.5 * u[1] - h_box * 0.5 * v[1]],
            [c[0] + l_box * 0.5 * u[0] - h_box * 0.5 * v[0], c[1] + l_box * 0.5 * u[1] - h_box * 0.5 * v[1]],
            [c[0] + l_box * 0.5 * u[0] + h_box * 0.5 * v[0], c[1] + l_box * 0.5 * u[1] + h_box * 0.5 * v[1]],
            [c[0] - l_box * 0.5 * u[0] + h_box * 0.5 * v[0], c[1] - l_box * 0.5 * u[1] + h_box * 0.5 * v[1]],
        ];
        out.push(order(q));
        sc.push(p_mean);
    }
    (out, sc)
}

pub struct LineDet {
    pub sess: Arc<Session>,
    pub limit: i32,
    pub th: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

impl LineDet {
    pub fn new(sess: Arc<Session>, limit: i32, th: f32) -> Self {
        let pad_x = std::env::var("PADX")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.2);
        let pad_y = std::env::var("PADY")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.08);
        Self {
            sess,
            limit,
            th,
            pad_x,
            pad_y,
        }
    }

    #[allow(dead_code)]
    pub fn detect(&self, g: &GrayImage, up: f32) -> Result<(Vec<Quad>, Vec<f32>), String> {
        self.detect_with_limit(g, up, self.limit.max(1) as usize)
    }

    pub fn detect_with_limit(&self, g: &GrayImage, up: f32, limit: usize) -> Result<(Vec<Quad>, Vec<f32>), String> {
        let h = g.h;
        let w = g.w;
        let base_b = (self.limit.max(1280)) as usize;
        let band_b = if (h.max(w) as f32) >= 1.65 * (h.min(w).max(1) as f32) {
            base_b
        } else {
            limit.max(base_b)
        };
        let r = up * (1.0f32).min(limit as f32 / (h.max(w).max(1) as f32));
        let nw = (((w as f32 * r) / 32.0).round() as usize * 32).max(32);
        let nh = (((h as f32 * r) / 32.0).round() as usize * 32).max(32);
        let a = if r < 1.0 {
            resize_area_u8(g, nw, nh)
        } else if r > 1.0 {
            resize_bicubic_u8(g, nw, nh)
        } else {
            resize_bilinear_u8(g, nw, nh)
        };
        let use_bands = (up > 1.0 && (nw * nh) as f64 > 1.15 * (limit as f64).powi(2))
            || ((nw * nh) as f64 > 1.45 * (band_b as f64).powi(2));
        let (mut q, sc) = if use_bands {
            if nh >= nw {
                self.bands_with_limit(&a, 256, band_b)?
            } else {
                self.bands_x_with_limit(&a, 256, band_b)?
            }
        } else {
            self.one(&a)?
        };
        let sx = w as f32 / nw as f32;
        let sy = h as f32 / nh as f32;
        for box_q in &mut q {
            for pt in box_q {
                pt[0] *= sx;
                pt[1] *= sy;
            }
        }
        Ok((q, sc))
    }

    #[allow(dead_code)]
    pub fn local(&self, g: &GrayImage, rects: &[[usize; 4]], up: f32) -> Result<Vec<Vec<Quad>>, String> {
        self.local_with_limit(g, rects, up, self.limit.max(1) as usize)
    }

    pub fn local_with_limit(&self, g: &GrayImage, rects: &[[usize; 4]], up: f32, limit: usize) -> Result<Vec<Vec<Quad>>, String> {
        let r_base = up * (1.0f32).min(limit as f32 / (g.h.max(g.w).max(1) as f32));
        let r = if up > 1.0 { up.min(1.35).max(r_base) } else { r_base };
        let mut out = Vec::with_capacity(rects.len());
        for &[x0, y0, x1, y1] in rects {
            let c = g.crop_rect(x0, y0, x1, y1);
            if c.h < 4 || c.w < 4 {
                out.push(Vec::new());
                continue;
            }
            let rc = r.min(2560.0 / (c.h.max(c.w) as f32));
            let nw = (((c.w as f32 * rc) / 32.0).round() as usize * 32).max(96);
            let nh = (((c.h as f32 * rc) / 32.0).round() as usize * 32).max(96);
            let a = if rc < 1.0 {
                resize_area_u8(&c, nw, nh)
            } else if rc > 1.0 {
                resize_bicubic_u8(&c, nw, nh)
            } else {
                resize_bilinear_u8(&c, nw, nh)
            };
            let (mut q, _) = if (nw * nh) as f64 > 1.15 * (limit as f64).powi(2) {
                if nh >= nw {
                    self.bands_with_limit(&a, 256, limit)?
                } else {
                    self.bands_x_with_limit(&a, 256, limit)?
                }
            } else {
                self.one(&a)?
            };
            let sx = c.w as f32 / nw as f32;
            let sy = c.h as f32 / nh as f32;
            for box_q in &mut q {
                for pt in box_q {
                    pt[0] = pt[0] * sx + x0 as f32;
                    pt[1] = pt[1] * sy + y0 as f32;
                }
            }
            out.push(q);
        }
        Ok(out)
    }

    fn one(&self, a: &GrayImage) -> Result<(Vec<Quad>, Vec<f32>), String> {
        let inp: Vec<f32> = a.data.iter().map(|&v| v as f32 / 255.0).collect();
        let outs = self.sess.run_f32(&inp, &[1, 1, a.h as i64, a.w as i64])?;
        let t = &outs[0];
        let mh = t.shape[2] as usize;
        let mw = t.shape[3] as usize;
        let plane = mh * mw;
        let prob = &t.data[..plane];
        let hmap = &t.data[plane..2 * plane];
        Ok(boxes_from_map(
            prob,
            hmap,
            mw,
            mh,
            2.0,
            self.th,
            3,
            self.pad_x,
            self.pad_y,
            false,
        ))
    }

    fn bands_with_limit(&self, a: &GrayImage, ov: usize, limit: usize) -> Result<(Vec<Quad>, Vec<f32>), String> {
        let nh = a.h;
        let nw = a.w;
        let mut n = 2usize;
        let mut bh;
        loop {
            bh = ((nh + (n - 1) * ov) as f64 / n as f64 / 32.0).ceil() as usize * 32;
            if (bh * nw) as f64 <= 1.15 * (limit as f64).powi(2) || bh <= 2 * ov {
                break;
            }
            n += 1;
        }
        if bh >= nh {
            return self.one(a);
        }
        let mut whole = Vec::new();
        let mut cut = Vec::new();
        for k in 0..n {
            let y0 = if n > 1 {
                ((k as f64 * (nh - bh) as f64 / (n - 1) as f64 / 32.0).round() as usize) * 32
            } else {
                0
            };
            let sub = a.crop_rect(0, y0, nw, y0 + bh);
            let (qs, scs) = self.one(&sub)?;
            for (mut q, c) in qs.into_iter().zip(scs) {
                for pt in &mut q {
                    pt[1] += y0 as f32;
                }
                let [_, qy0, _, qy1] = quad_bbox(&q);
                let mt = if k > 0 { qy0 - y0 as f32 } else { 1e9 };
                let mb = if k + 1 < n { (y0 + bh) as f32 - qy1 } else { 1e9 };
                let dist = mt.min(mb);
                if dist <= 20.0 {
                    cut.push((q, c, k, mb <= 20.0, mt <= 20.0, dist));
                } else {
                    whole.push((q, c, k, mb <= 20.0, mt <= 20.0, dist));
                }
            }
        }
        whole.sort_by(|a, b| b.5.total_cmp(&a.5));
        let hit = |q: &Quad, b: &[f32; 4]| {
            let [cx, cy] = quad_center(q);
            b[0] <= cx && cx <= b[2] && b[1] <= cy && cy <= b[3]
        };
        let mut kept: Vec<(Quad, [f32; 4], usize)> = Vec::new();
        let mut out = Vec::new();
        let mut s_out = Vec::new();
        for (q, c, k, _, _, _) in whole {
            let b = quad_bbox(&q);
            if kept.iter().any(|(q2, b2, k2)| *k2 != k && (hit(&q, b2) || hit(q2, &b))) {
                continue;
            }
            kept.push((q, b, k));
            out.push(q);
            s_out.push(c);
        }
        let cut_f: Vec<_> = cut
            .into_iter()
            .filter(|(q, _, _, _, _, _)| {
                let b = quad_bbox(q);
                !kept.iter().any(|(q2, b2, _)| hit(q, b2) || hit(q2, &b))
            })
            .collect();
        let mut used = vec![false; cut_f.len()];
        for i in 0..cut_f.len() {
            if used[i] {
                continue;
            }
            let (q, c, k, mut bot, _, _) = cut_f[i];
            let mut b = quad_bbox(&q);
            let mut k1 = k;
            for j in 0..cut_f.len() {
                if used[j] || j == i {
                    continue;
                }
                let (q2, _, k2, bot2, top2, _) = cut_f[j];
                if k2 != k1 + 1 || !(bot && top2) {
                    continue;
                }
                let b2 = quad_bbox(&q2);
                let ov_x = b[2].min(b2[2]) - b[0].max(b2[0]);
                let min_w = (b[2] - b[0]).min(b2[2] - b2[0]);
                if ov_x >= 0.5 * min_w {
                    b = [b[0].min(b2[0]), b[1].min(b2[1]), b[2].max(b2[2]), b[3].max(b2[3])];
                    used[j] = true;
                    k1 = k2;
                    bot = bot2;
                }
            }
            used[i] = true;
            if k1 == k && b[3] - b[1] < (ov as f32) - 16.0 {
                continue;
            }
            out.push([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]);
            s_out.push(c);
        }
        Ok((out, s_out))
    }

    fn bands_x_with_limit(&self, a: &GrayImage, ov: usize, limit: usize) -> Result<(Vec<Quad>, Vec<f32>), String> {
        let nh = a.h;
        let nw = a.w;
        let mut n = 2usize;
        let mut bw;
        loop {
            bw = ((nw + (n - 1) * ov) as f64 / n as f64 / 32.0).ceil() as usize * 32;
            if (bw * nh) as f64 <= 1.15 * (limit as f64).powi(2) || bw <= 2 * ov {
                break;
            }
            n += 1;
        }
        if bw >= nw {
            return self.one(a);
        }
        let mut whole = Vec::new();
        let mut cut = Vec::new();
        for k in 0..n {
            let x0 = if n > 1 {
                ((k as f64 * (nw - bw) as f64 / (n - 1) as f64 / 32.0).round() as usize) * 32
            } else {
                0
            };
            let sub = a.crop_rect(x0, 0, x0 + bw, nh);
            let (qs, scs) = self.one(&sub)?;
            for (mut q, c) in qs.into_iter().zip(scs) {
                for pt in &mut q {
                    pt[0] += x0 as f32;
                }
                let [qx0, _, qx1, _] = quad_bbox(&q);
                let ml = if k > 0 { qx0 - x0 as f32 } else { 1e9 };
                let mr = if k + 1 < n { (x0 + bw) as f32 - qx1 } else { 1e9 };
                let dist = ml.min(mr);
                if dist <= 24.0 {
                    cut.push((q, c, k, mr <= 24.0, ml <= 24.0, dist));
                } else {
                    whole.push((q, c, k, mr <= 24.0, ml <= 24.0, dist));
                }
            }
        }
        whole.sort_by(|a, b| b.5.total_cmp(&a.5));
        let hit = |q: &Quad, b: &[f32; 4]| {
            let [cx, cy] = quad_center(q);
            b[0] <= cx && cx <= b[2] && b[1] <= cy && cy <= b[3]
        };
        let mut kept: Vec<(Quad, [f32; 4], usize)> = Vec::new();
        let mut out = Vec::new();
        let mut s_out = Vec::new();
        for (q, c, k, _, _, _) in whole {
            let b = quad_bbox(&q);
            if kept.iter().any(|(q2, b2, k2)| *k2 != k && (hit(&q, b2) || hit(q2, &b))) {
                continue;
            }
            kept.push((q, b, k));
            out.push(q);
            s_out.push(c);
        }
        let cut_f: Vec<_> = cut
            .into_iter()
            .filter(|(q, _, _, _, _, _)| {
                let b = quad_bbox(q);
                !kept.iter().any(|(q2, b2, _)| hit(q, b2) || hit(q2, &b))
            })
            .collect();
        let mut used = vec![false; cut_f.len()];
        for i in 0..cut_f.len() {
            if used[i] {
                continue;
            }
            let (q, c, k, mut rgt, _, _) = cut_f[i];
            let mut b = quad_bbox(&q);
            let mut k1 = k;
            for j in 0..cut_f.len() {
                if used[j] || j == i {
                    continue;
                }
                let (q2, _, k2, rgt2, lft2, _) = cut_f[j];
                if k2 != k1 + 1 || !(rgt && lft2) {
                    continue;
                }
                let b2 = quad_bbox(&q2);
                let ov_y = b[3].min(b2[3]) - b[1].max(b2[1]);
                let min_h = (b[3] - b[1]).min(b2[3] - b2[1]);
                if ov_y >= 0.5 * min_h {
                    b = [b[0].min(b2[0]), b[1].min(b2[1]), b[2].max(b2[2]), b[3].max(b2[3])];
                    used[j] = true;
                    k1 = k2;
                    rgt = rgt2;
                }
            }
            used[i] = true;
            if k1 == k && b[2] - b[0] < (ov as f32) - 16.0 {
                continue;
            }
            out.push([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]);
            s_out.push(c);
        }
        Ok((out, s_out))
    }
}

/// 枠の中の、インクのある行の範囲の高さ(画素)。インクが無ければ 0。(Python: _ink_height)
fn ink_height(g: &GrayImage, q: &Quad) -> usize {
    let bb = quad_bbox(q);
    let x0 = (bb[0].floor() as i32).max(0) as usize;
    let y0 = (bb[1].floor() as i32).max(0) as usize;
    let x1 = (bb[2].ceil() as i32).clamp(0, g.w as i32) as usize;
    let y1 = (bb[3].ceil() as i32).clamp(0, g.h as i32) as usize;
    if y1 <= y0 || x1 <= x0 {
        return 0;
    }
    let cw = x1 - x0;
    let mut sub = Vec::with_capacity((y1 - y0) * cw);
    for y in y0..y1 {
        sub.extend_from_slice(&g.data[y * g.w + x0..y * g.w + x1]);
    }
    let med = median_u8(&sub).floor();
    let d: Vec<f32> = sub.iter().map(|&v| (v as f32 - med).abs()).collect();
    let thr = 24.0f32.max(0.45 * quantile_f32(&d, 0.98));
    let mut first = None;
    let mut last = 0usize;
    for r in 0..(y1 - y0) {
        if d[r * cw..(r + 1) * cw].iter().any(|&v| v > thr) {
            if first.is_none() {
                first = Some(r);
            }
            last = r;
        }
    }
    match first {
        Some(f) => last - f + 1,
        None => 0,
    }
}

pub fn find_stuck_cuts(g: &GrayImage, q: &Quad, min_band_h: usize) -> (bool, Vec<usize>) {
    let bb = quad_bbox(q);
    let x0 = (bb[0].floor() as i32).max(0) as usize;
    let y0 = (bb[1].floor() as i32).max(0) as usize;
    let x1 = (bb[2].ceil() as i32).clamp(0, g.w as i32) as usize;
    let y1 = (bb[3].ceil() as i32).clamp(0, g.h as i32) as usize;
    let ch = y1.saturating_sub(y0);
    let cw = x1.saturating_sub(x0);
    if ch < (2 * min_band_h).max(14) || cw < 12 {
        return (false, Vec::new());
    }
    let min_narrow_w = (2.6 * (min_band_h.max(12) as f32)).max(44.0);
    if (ch as f32) > 2.4 * (cw as f32) || ((cw as f32) < min_narrow_w && (ch as f32) > 1.6 * (cw as f32)) {
        return (false, Vec::new());
    }
    let mut sub = Vec::with_capacity(ch * cw);
    for y in y0..y1 {
        sub.extend_from_slice(&g.data[y * g.w + x0..y * g.w + x1]);
    }
    let med = median_u8(&sub).round();
    let d: Vec<f32> = sub.iter().map(|&v| (v as f32 - med).abs()).collect();
    let thr = 24.0f32.max(0.45 * quantile_f32(&d, 0.98));
    let mut row = vec![0.0f32; ch];
    let mut eff = vec![0.0f32; ch];
    for r in 0..ch {
        let sl = &d[r * cw..(r + 1) * cw];
        let cnt = sl.iter().filter(|&&v| v > thr).count();
        let rv = cnt as f32 / cw as f32;
        row[r] = rv;
        if cw >= 32 {
            let mut qmax = 0.0f32;
            for qi in 0..4 {
                let qa = qi * cw / 4;
                let qb = (qi + 1) * cw / 4;
                if qb > qa {
                    let qc = sl[qa..qb].iter().filter(|&&v| v > thr).count() as f32 / (qb - qa) as f32;
                    qmax = qmax.max(qc);
                }
            }
            eff[r] = rv.max(0.70 * qmax);
        } else {
            eff[r] = rv;
        }
    }
    let mut cuts = Vec::new();
    let mut y = min_band_h;
    while y + min_band_h <= ch {
        let is_valley = row[y] <= 0.025
            || (row[y] <= 0.058 && y > 0 && y + 1 < ch && {
                let t_pk = eff[y.saturating_sub(min_band_h)..y]
                    .iter()
                    .copied()
                    .fold(1e-6f32, f32::max);
                let b_pk = eff[y + 1..(y + 1 + min_band_h).min(ch)]
                    .iter()
                    .copied()
                    .fold(1e-6f32, f32::max);
                row[y] <= 0.32 * t_pk && row[y] <= 0.32 * b_pk
            });
        if !is_valley {
            y += 1;
            continue;
        }
        let mut e = y + 1;
        while e + min_band_h <= ch + 1 && (row[e] <= 0.025 || (row[e] <= 0.058 && row[e] <= 1.25 * row[y] + 0.01)) {
            e += 1;
        }
        let prev_c = cuts.last().copied().unwrap_or(0);
        let top_sl = &eff[prev_c..y];
        let bot_sl = &eff[e..(e + 2 * min_band_h + 4).min(ch)];
        if top_sl.len() >= min_band_h && bot_sl.len() >= min_band_h {
            let top_max = top_sl.iter().copied().fold(0.0f32, f32::max);
            let bot_max = bot_sl.iter().copied().fold(0.0f32, f32::max);
            let min_on = ((0.45 * min_band_h as f32) as usize).max(4);
            let top_on = top_sl.iter().filter(|&&v| v > 0.03).count();
            let bot_on = bot_sl.iter().filter(|&&v| v > 0.03).count();
            if top_max >= 0.09 && bot_max >= 0.09 && top_on >= min_on && bot_on >= min_on {
                let mut v_min = f32::INFINITY;
                let mut best_y = y;
                for yy in y..e {
                    if row[yy] < v_min {
                        v_min = row[yy];
                        best_y = yy;
                    }
                }
                let pk_min = top_max.min(bot_max);
                if (e - y >= 2)
                    || (v_min <= 0.022 && pk_min >= 0.14)
                    || (v_min <= 0.18 * pk_min && pk_min >= 0.18)
                {
                    cuts.push(best_y);
                    y = e + min_band_h - 1;
                    continue;
                }
            }
        }
        y = e;
    }
    (!cuts.is_empty(), cuts)
}

pub fn two_rows(g: &GrayImage, q: &Quad) -> bool {
    find_stuck_cuts(g, q, 6).0
}

#[allow(dead_code)]
pub fn split_stuck(det: &LineDet, g: &GrayImage, q1: &[Quad]) -> Result<Option<Vec<Quad>>, String> {
    split_stuck_with_limit(det, g, q1, det.limit.max(1) as usize)
}

pub fn split_stuck_with_limit(det: &LineDet, g: &GrayImage, q1: &[Quad], limit: usize) -> Result<Option<Vec<Quad>>, String> {
    if q1.is_empty() {
        return Ok(None);
    }
    let mut all_h = Vec::with_capacity(q1.len());
    let mut horiz_h = Vec::new();
    for q in q1 {
        let (w, h) = quad_w_h(q);
        all_h.push(h);
        if w >= 0.8 * h {
            horiz_h.push(h);
        }
    }
    let base_h = quantile_f32(if horiz_h.len() >= 4 { &horiz_h } else { &all_h }, 0.25);
    let min_stuck_h = if q1.len() >= 5 { (1.42 * base_h).max(26.0) } else { 26.0 };
    let min_band_h = if q1.len() >= 5 {
        ((0.38 * base_h).round() as usize).max(7)
    } else {
        7
    };

    let mut cand = Vec::new();
    for (i, q) in q1.iter().enumerate() {
        let (w, h) = quad_w_h(q);
        if h >= min_stuck_h && (w > 1.2 * h || w >= 32.0) {
            let (ok, cuts) = find_stuck_cuts(g, q, min_band_h);
            // 幅の狭い枠で、インクの高さがこのページの 1 行分しか無い = 1 字のセル(「高」「言」など)。2 段の行ではないので割らない(Python: split_stuck)
            if ok && w <= 1.25 * h && q1.len() >= 5 && (ink_height(g, q) as f32) < 1.15 * base_h {
                continue;
            }
            if ok {
                cand.push((i, h, cuts));
            }
        }
    }
    if cand.is_empty() {
        return Ok(None);
    }
    let mut rects = Vec::with_capacity(cand.len());
    let mut bounds = Vec::with_capacity(cand.len());
    for (i, hh, cuts) in cand {
        let q = &q1[i];
        let b = quad_bbox(q);
        let m = 16.0f32.max(0.5 * hh);
        let x0 = (b[0] - m).max(0.0) as usize;
        let y0 = (b[1] - m).max(0.0) as usize;
        let x1 = ((b[2] + m).ceil() as usize).min(g.w);
        let y1 = ((b[3] + m).ceil() as usize).min(g.h);
        rects.push([x0, y0, x1, y1]);
        bounds.push((i, b, cuts));
    }
    let local_res = det.local_with_limit(g, &rects, 2.0, limit.min(1600))?;
    let mut keep1 = vec![true; q1.len()];
    let mut added: Vec<Quad> = Vec::new();
    for ((i, b, cuts), q2) in bounds.into_iter().zip(local_res) {
        let mut did_cnn = false;
        if q2.len() >= 2 {
            let mut sub = Vec::new();
            let mut cy_sub = Vec::new();
            let mut hs_sub = Vec::new();
            let mut ws_sum = 0.0f32;
            let mut ws_max = 0.0f32;
            for qq in q2 {
                let [cx, cy] = quad_center(&qq);
                if cx >= b[0] && cx <= b[2] && cy >= b[1] && cy <= b[3] {
                    let bb = quad_bbox(&qq);
                    let w_s = bb[2] - bb[0];
                    hs_sub.push(bb[3] - bb[1]);
                    ws_sum += w_s;
                    ws_max = ws_max.max(w_s);
                    cy_sub.push(cy);
                    sub.push(qq);
                }
            }
            if sub.len() >= 2 {
                let hm = median_f32(&hs_sub);
                cy_sub.sort_by(|a, b| a.total_cmp(b));
                let rows = 1 + cy_sub.windows(2).filter(|w| w[1] - w[0] > 0.55 * hm).count();
                let bw_orig = (b[2] - b[0]).max(1.0);
                if rows >= 2
                    && (b[3] - b[1]) >= 1.28 * hm
                    && (ws_max / bw_orig >= 0.36 || (ws_sum / bw_orig / rows as f32) >= 0.45)
                {
                    keep1[i] = false;
                    added.extend(sub);
                    did_cnn = true;
                }
            }
        }
        if !did_cnn && !cuts.is_empty() {
            let mut ys_s = Vec::with_capacity(cuts.len() + 2);
            ys_s.push(b[1]);
            for c_y in cuts {
                ys_s.push(b[1] + c_y as f32);
            }
            ys_s.push(b[3]);
            let mut pieces = Vec::new();
            for w_y in ys_s.windows(2) {
                if w_y[1] - w_y[0] >= min_band_h as f32 {
                    pieces.push([
                        [b[0], w_y[0]],
                        [b[2], w_y[0]],
                        [b[2], w_y[1]],
                        [b[0], w_y[1]],
                    ]);
                }
            }
            if pieces.len() >= 2 {
                keep1[i] = false;
                added.extend(pieces);
            }
        }
    }
    if added.is_empty() {
        return Ok(None);
    }
    let mut base_q = Vec::new();
    let mut b_base = Vec::new();
    for (k, &keep) in keep1.iter().enumerate() {
        if keep {
            base_q.push(q1[k]);
            b_base.push(quad_bbox(&q1[k]));
        }
    }
    if !b_base.is_empty() {
        let mut dedup_new = Vec::new();
        for nq in added {
            let nb = quad_bbox(&nq);
            let na = ((nb[2] - nb[0]) * (nb[3] - nb[1])).max(1.0);
            let mut dup = false;
            for bb in &b_base {
                let iw = (nb[2].min(bb[2]) - nb[0].max(bb[0])).max(0.0);
                let ih = (nb[3].min(bb[3]) - nb[1].max(bb[1])).max(0.0);
                let inter = iw * ih;
                let ba = ((bb[2] - bb[0]) * (bb[3] - bb[1])).max(1.0);
                if inter / na.min(ba) >= 0.72 {
                    dup = true;
                    break;
                }
            }
            if !dup {
                dedup_new.push(nq);
            }
        }
        if dedup_new.is_empty() {
            return Ok(if base_q.len() < q1.len() { Some(base_q) } else { None });
        }
        base_q.extend(dedup_new);
    } else {
        base_q.extend(added);
    }
    Ok(Some(base_q))
}

fn strip_has_vline(g: &GrayImage, gx0: usize, gx1: usize, gy0: usize, gy1: usize, thr_cov: f32) -> bool {
    if gx1 <= gx0 || gy1 < gy0 + 8 {
        return false;
    }
    let sub = g.crop_rect(gx0, gy0, gx1, gy1);
    let sf: Vec<f32> = sub.data.iter().map(|&v| v as f32).collect();
    let bg_s = quantile_f32(&sf, 0.85);
    for x in 0..sub.w {
        let cnt = (0..sub.h).filter(|&y| (sub.data[y * sub.w + x] as f32) < bg_s - 26.0).count();
        if (cnt as f32 / sub.h as f32) >= thr_cov {
            return true;
        }
    }
    let ext_y = ((0.35 * (gy1 - gy0) as f32).round() as usize).max(4);
    let ey0 = gy0.saturating_sub(ext_y);
    let ey1 = (gy1 + ext_y).min(g.h);
    if ey1 >= ey0 + (gy1 - gy0) + 4 {
        let sub_e = g.crop_rect(gx0, ey0, gx1, ey1);
        let sfe: Vec<f32> = sub_e.data.iter().map(|&v| v as f32).collect();
        let bg_e = quantile_f32(&sfe, 0.85);
        for x in 0..sub_e.w {
            let cnt = (0..sub_e.h).filter(|&y| (sub_e.data[y * sub_e.w + x] as f32) < bg_e - 10.0).count();
            if (cnt as f32 / sub_e.h as f32) >= 0.76 {
                return true;
            }
        }
    }
    false
}

fn strip_has_hline(g: &GrayImage, sx0: usize, sx1: usize, sy0: usize, sy1: usize, thr_cov: f32, ext_x: usize) -> bool {
    if sy1 <= sy0 || sx1 < sx0 + 10 {
        return false;
    }
    let sub = g.crop_rect(sx0, sy0, sx1, sy1);
    let sf: Vec<f32> = sub.data.iter().map(|&v| v as f32).collect();
    let bg_s = quantile_f32(&sf, 0.85);
    for y in 0..sub.h {
        let cnt = (0..sub.w).filter(|&x| (sub.data[y * sub.w + x] as f32) < bg_s - 26.0).count();
        if (cnt as f32 / sub.w as f32) >= thr_cov {
            return true;
        }
    }
    if ext_x > 0 {
        let ex0 = sx0.saturating_sub(ext_x);
        let ex1 = (sx1 + ext_x).min(g.w);
        let ey0 = sy0.saturating_sub(4);
        let ey1 = (sy1 + 4).min(g.h);
        if ex1 >= ex0 + 16 && ey1 >= ey0 + (sy1 - sy0) + 4 {
            let blk = g.crop_rect(ex0, ey0, ex1, ey1);
            let mut bg_col = vec![0.0f32; blk.w];
            for x in 0..blk.w {
                let col_v: Vec<f32> = (0..blk.h).map(|y| blk.data[y * blk.w + x] as f32).collect();
                bg_col[x] = quantile_f32(&col_v, 0.82);
            }
            let sub_b = g.crop_rect(ex0, sy0, ex1, sy1);
            for y in 0..sub_b.h {
                let cnt = (0..sub_b.w)
                    .filter(|&x| (sub_b.data[y * sub_b.w + x] as f32) < bg_col[x] - 9.0)
                    .count();
                if (cnt as f32 / sub_b.w as f32) >= 0.76 {
                    return true;
                }
            }
        }
    }
    false
}

fn merge_quad_along_axis(q_host: &Quad, q_sub: &Quad) -> Quad {
    let dx = q_host[1][0] - q_host[0][0];
    let dy = q_host[1][1] - q_host[0][1];
    let l = (dx * dx + dy * dy).sqrt();
    let (ux, uy) = if l > 1e-3 { (dx / l, dy / l) } else { (1.0f32, 0.0f32) };
    let (vx, vy) = (-uy, ux);
    let mut u0 = f32::INFINITY;
    let mut u1 = f32::NEG_INFINITY;
    let mut v0 = f32::INFINITY;
    let mut v1 = f32::NEG_INFINITY;
    for p in q_host.iter().chain(q_sub.iter()) {
        let u = p[0] * ux + p[1] * uy;
        let v = p[0] * vx + p[1] * vy;
        u0 = u0.min(u);
        u1 = u1.max(u);
        v0 = v0.min(v);
        v1 = v1.max(v);
    }
    [
        [u0 * ux + v0 * vx, u0 * uy + v0 * vy],
        [u1 * ux + v0 * vx, u1 * uy + v0 * vy],
        [u1 * ux + v1 * vx, u1 * uy + v1 * vy],
        [u0 * ux + v1 * vx, u0 * uy + v1 * vy],
    ]
}

pub fn coalesce_inline_boxes(g: &GrayImage, q_in: &[Quad]) -> Vec<Quad> {
    if q_in.len() < 2 {
        return q_in.to_vec();
    }
    let mut q_work: Vec<Quad> = q_in.to_vec();
    let mut b: Vec<[f32; 4]> = q_work.iter().map(quad_bbox).collect();
    let any_sq = b.iter().any(|bb| {
        let bw = bb[2] - bb[0];
        let bh = bb[3] - bb[1];
        bh >= 10.0 && bw <= 72.0 && bw >= 0.55 * bh && bw <= 2.15 * bh
    });
    let hl_idxs: Vec<usize> = (0..b.len())
        .filter(|&i| {
            let bw = b[i][2] - b[i][0];
            let bh = b[i][3] - b[i][1];
            bh >= 10.0 && bw >= 2.0 * bh
        })
        .collect();
    if any_sq && !hl_idxs.is_empty() {
        let mut absorbed = vec![false; q_work.len()];
        for s in 0..q_work.len() {
            let [sx0, sy0, sx1, sy1] = b[s];
            let bw_s = sx1 - sx0;
            let sh = sy1 - sy0;
            if !(sh >= 10.0 && bw_s <= 72.0 && bw_s >= 0.55 * sh && bw_s <= 2.15 * sh) {
                continue;
            }
            let scy = 0.5 * (sy0 + sy1);
            let mut best_h: Option<usize> = None;
            let mut best_ag = f32::INFINITY;
            for &h in &hl_idxs {
                let [hx0, hy0, hx1, hy1] = b[h];
                let hh = hy1 - hy0;
                let hcy = 0.5 * (hy0 + hy1);
                let hr = sh / hh.max(1.0);
                if !(0.62..=1.55).contains(&hr) {
                    continue;
                }
                let mh = sh.min(hh);
                if (scy - hcy).abs() > 0.30 * mh {
                    continue;
                }
                let g_lead = hx0 - sx1;
                let g_trail = sx0 - hx1;
                let lead_ok = (-0.65 * mh..=0.58 * mh).contains(&g_lead);
                let trail_ok = (-0.65 * mh..=0.58 * mh).contains(&g_trail);
                let (gap, is_lead) = match (lead_ok, trail_ok) {
                    (true, true) => {
                        if g_lead.abs() <= g_trail.abs() { (g_lead, true) } else { (g_trail, false) }
                    }
                    (true, false) => (g_lead, true),
                    (false, true) => (g_trail, false),
                    (false, false) => continue,
                };
                if gap.abs() >= best_ag {
                    continue;
                }
                let (e0, e1) = if is_lead {
                    (sx1.min(hx0), sx1.max(hx0))
                } else {
                    (hx1.min(sx0), hx1.max(sx0))
                };
                let gx0 = (e0.floor() as i32 - 2).max(0) as usize;
                let gx1 = (e1.ceil() as i32 + 2).clamp(0, g.w as i32) as usize;
                let gy0 = (sy0.min(hy0).floor() as i32).max(0) as usize;
                let gy1 = (sy1.max(hy1).ceil() as i32).clamp(0, g.h as i32) as usize;
                if strip_has_vline(g, gx0, gx1, gy0, gy1, 0.78) {
                    continue;
                }
                if gap >= -2.0 {
                    let ax0 = (sx0.max(0.0) as usize).min(g.w);
                    let ay0 = (sy0.max(0.0) as usize).min(g.h);
                    let ax1 = (sx1.ceil().max(0.0) as usize).min(g.w);
                    let ay1 = (sy1.ceil().max(0.0) as usize).min(g.h);
                    let bx0 = (hx0.max(0.0) as usize).min(g.w);
                    let by0 = (hy0.max(0.0) as usize).min(g.h);
                    let bx1 = (hx1.ceil().max(0.0) as usize).min(g.w);
                    let by1 = (hy1.ceil().max(0.0) as usize).min(g.h);
                    if ax1 >= ax0 + 4 && ay1 >= ay0 + 4 && bx1 >= bx0 + 4 && by1 >= by0 + 4 {
                        let sa: Vec<f32> = g.crop_rect(ax0, ay0, ax1, ay1).data.iter().map(|&v| v as f32).collect();
                        let sb: Vec<f32> = g.crop_rect(bx0, by0, bx1, by1).data.iter().map(|&v| v as f32).collect();
                        if (quantile_f32(&sa, 0.78) - quantile_f32(&sb, 0.78)).abs() >= 10.0 {
                            continue;
                        }
                    }
                }
                best_ag = gap.abs();
                best_h = Some(h);
            }
            if let Some(h) = best_h {
                let mq = merge_quad_along_axis(&q_work[h], &q_work[s]);
                q_work[h] = mq;
                b[h] = quad_bbox(&mq);
                absorbed[s] = true;
            }
        }
        if absorbed.iter().any(|&a| a) {
            q_work = q_work
                .into_iter()
                .enumerate()
                .filter_map(|(i, qq)| if !absorbed[i] { Some(qq) } else { None })
                .collect();
            if q_work.len() < 2 {
                return q_work;
            }
            b = q_work.iter().map(quad_bbox).collect();
        }
    }
    let q: &[Quad] = &q_work;
    let mut is_horiz = vec![false; q.len()];
    let mut short_cnt = 0usize;
    for i in 0..q.len() {
        let bw = b[i][2] - b[i][0];
        let bh = b[i][3] - b[i][1];
        if bw >= 0.75 * bh && bh >= 8.0 {
            is_horiz[i] = true;
            if bw < 3.2 * bh {
                short_cnt += 1;
            }
        }
    }
    if q.len() < 90 && short_cnt < 18 {
        return q.to_vec();
    }
    let mut order_i: Vec<usize> = (0..q.len()).collect();
    order_i.sort_by(|&a, &c| b[a][0].total_cmp(&b[c][0]));
    let mut used = vec![false; q.len()];
    let mut out = Vec::with_capacity(q.len());
    for i in order_i {
        if used[i] {
            continue;
        }
        used[i] = true;
        if !is_horiz[i] {
            out.push(q[i]);
            continue;
        }
        let (mut cx0, mut cy0, mut cx1, mut cy1) = (b[i][0], b[i][1], b[i][2], b[i][3]);
        let mut ch = cy1 - cy0;
        let mut cands: Vec<usize> = (0..q.len())
            .filter(|&j| {
                if used[j] || !is_horiz[j] {
                    return false;
                }
                let jh = b[j][3] - b[j][1];
                let dy = (0.5 * (cy0 + cy1) - 0.5 * (b[j][1] + b[j][3])).abs();
                let hr = jh / ch.max(1.0);
                dy <= 0.32 * ch.min(jh) && (0.68..=1.45).contains(&hr)
            })
            .collect();
        cands.sort_by(|&a, &c| b[a][0].total_cmp(&b[c][0]));
        let mut merged = false;
        for j in cands {
            let [jx0, jy0, jx1, jy1] = b[j];
            let gap = jx0 - cx1;
            if gap < -0.65 * ch || gap > 0.85 * ch {
                if gap > 0.85 * ch {
                    break;
                }
                continue;
            }
            let max_span = if gap <= 0.25 * ch { 72.0 * ch } else { 48.0 * ch };
            if cx1.max(jx1) - cx0.min(jx0) > max_span {
                break;
            }
            let gx0 = (cx1.min(jx0).floor() as i32 - 2).max(0) as usize;
            let gx1 = (cx1.max(jx0).ceil() as i32 + 2).clamp(0, g.w as i32) as usize;
            let gy0 = (cy0.min(jy0).floor() as i32).max(0) as usize;
            let gy1 = (cy1.max(jy1).ceil() as i32).clamp(0, g.h as i32) as usize;
            if strip_has_vline(g, gx0, gx1, gy0, gy1, 0.78) {
                continue;
            }
            if gap >= -2.0 {
                let ax0 = (cx0.max(0.0) as usize).min(g.w);
                let ay0 = (cy0.max(0.0) as usize).min(g.h);
                let ax1 = (cx1.ceil().max(0.0) as usize).min(g.w);
                let ay1 = (cy1.ceil().max(0.0) as usize).min(g.h);
                let bx0 = (jx0.max(0.0) as usize).min(g.w);
                let by0 = (jy0.max(0.0) as usize).min(g.h);
                let bx1 = (jx1.ceil().max(0.0) as usize).min(g.w);
                let by1 = (jy1.ceil().max(0.0) as usize).min(g.h);
                if ax1 >= ax0 + 4 && ay1 >= ay0 + 4 && bx1 >= bx0 + 4 && by1 >= by0 + 4 {
                    let sa: Vec<f32> = g.crop_rect(ax0, ay0, ax1, ay1).data.iter().map(|&v| v as f32).collect();
                    let sb: Vec<f32> = g.crop_rect(bx0, by0, bx1, by1).data.iter().map(|&v| v as f32).collect();
                    if (quantile_f32(&sa, 0.78) - quantile_f32(&sb, 0.78)).abs() >= 10.0 {
                        continue;
                    }
                }
            }
            cx0 = cx0.min(jx0);
            cy0 = cy0.min(jy0);
            cx1 = cx1.max(jx1);
            cy1 = cy1.max(jy1);
            ch = cy1 - cy0;
            used[j] = true;
            merged = true;
        }
        if merged {
            out.push([[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1]]);
        } else {
            out.push(q[i]);
        }
    }
    out
}

pub fn merge_vertical_fragments(g: &GrayImage, q: &[Quad]) -> Vec<Quad> {
    if q.len() < 2 {
        return q.to_vec();
    }
    let b: Vec<[f32; 4]> = q.iter().map(quad_bbox).collect();
    let cys: Vec<f32> = b.iter().map(|bb| 0.5 * (bb[1] + bb[3])).collect();
    let is_hcell: Vec<bool> = b.iter().map(|bb| (bb[2] - bb[0]) >= 1.15 * (bb[3] - bb[1])).collect();
    let is_hline: Vec<bool> = b.iter().map(|bb| (bb[2] - bb[0]) >= 2.0 * (bb[3] - bb[1])).collect();
    let mut idxs: Vec<usize> = (0..q.len())
        .filter(|&i| {
            let bw = b[i][2] - b[i][0];
            let bh = b[i][3] - b[i][1];
            if !(bw <= 76.0 && bw <= 1.85 * bh) {
                return false;
            }
            let he = bh.max(8.0);
            let mut has_l = false;
            let mut has_r = false;
            let mut n_same = 0usize;
            for k in 0..q.len() {
                if k != i && is_hcell[k] && (cys[k] - cys[i]).abs() <= 0.45 * he {
                    n_same += 1;
                    if b[k][2] <= b[i][0] + 0.5 * he && b[i][0] - b[k][2] <= 8.5 * he {
                        has_l = true;
                    }
                    if b[k][0] >= b[i][2] - 0.5 * he && b[k][0] - b[i][2] <= 8.5 * he {
                        has_r = true;
                    }
                }
            }
            if n_same >= 2 && has_l && has_r {
                return false;
            }
            let adj_hl = (0..q.len()).any(|k| {
                k != i && is_hline[k] && (cys[k] - cys[i]).abs() <= 0.38 * he && {
                    let gl = b[i][0] - b[k][2];
                    let gr = b[k][0] - b[i][2];
                    (-0.65 * he..=0.75 * he).contains(&gl) || (-0.65 * he..=0.75 * he).contains(&gr)
                }
            });
            !adj_hl
        })
        .collect();
    if idxs.len() < 2 {
        return q.to_vec();
    }
    idxs.sort_by(|&a, &c| b[a][1].total_cmp(&b[c][1]));
    let mut used = HashSet::new();
    let mut keep_m = vec![true; q.len()];
    let mut added = Vec::new();
    for pos_a in 0..idxs.len() {
        let i = idxs[pos_a];
        if used.contains(&i) {
            continue;
        }
        let mut grp = vec![i];
        let (mut gx0, mut gy0, mut gx1, mut gy1) = (b[i][0], b[i][1], b[i][2], b[i][3]);
        let mut gw = gx1 - gx0;
        for &j in &idxs[(pos_a + 1)..] {
            if used.contains(&j) {
                continue;
            }
            let [jx0, jy0, jx1, jy1] = b[j];
            let jw = jx1 - jx0;
            let ov_x = gx1.min(jx1) - gx0.max(jx0);
            if ov_x < 0.65 * gw.min(jw) || gw.max(jw) > 1.65 * gw.min(jw) {
                continue;
            }
            let v_gap = jy0 - gy1;
            let gh_cur = gy1 - gy0;
            let jh_cur = jy1 - jy0;
            let max_v_gap = if gh_cur < 1.25 * gw && jh_cur < 1.25 * jw {
                0.55 * gw.max(jw)
            } else {
                1.35 * gw.max(jw)
            };
            if v_gap < -0.45 * gh_cur.min(jh_cur) || v_gap > max_v_gap {
                continue;
            }
            let sy0 = (gy1.min(jy0).floor() as i32 - 2).max(0) as usize;
            let sy1 = (gy1.max(jy0).ceil() as i32 + 2).clamp(0, g.h as i32) as usize;
            let sx0 = (gx0.min(jx0).floor() as i32 - 4).max(0) as usize;
            let sx1 = (gx1.max(jx1).ceil() as i32 + 4).clamp(0, g.w as i32) as usize;
            let ext_x = ((0.75 * gw.max(jw)).round() as usize).max(8);
            if strip_has_hline(g, sx0, sx1, sy0, sy1, 0.78, ext_x) {
                continue;
            }
            grp.push(j);
            gx0 = gx0.min(jx0);
            gy0 = gy0.min(jy0);
            gx1 = gx1.max(jx1);
            gy1 = gy1.max(jy1);
            gw = gx1 - gx0;
        }
        if grp.len() >= 2 && (gy1 - gy0) > 1.85 * (gx1 - gx0) && (gy1 - gy0) > 52.0 {
            for gi in grp {
                used.insert(gi);
                keep_m[gi] = false;
            }
            added.push([[gx0, gy0], [gx1, gy0], [gx1, gy1], [gx0, gy1]]);
        }
    }
    if added.is_empty() {
        return q.to_vec();
    }
    let mut out: Vec<Quad> = q
        .iter()
        .enumerate()
        .filter_map(|(i, &qq)| if keep_m[i] { Some(qq) } else { None })
        .collect();
    out.extend(added);
    out
}

pub fn detect_giant_and_spaced_headings(det: &LineDet, g: &GrayImage, q_in: &[Quad]) -> Result<Vec<Quad>, String> {
    let mut q = q_in.to_vec();
    if g.h.max(g.w) >= 1100 {
        let (qc, _) = det.detect_with_limit(g, 1.0, 416)?;
        if !qc.is_empty() {
            let b0: Vec<[f32; 4]> = q.iter().map(quad_bbox).collect();
            for gq in qc {
                let [gx0, gy0, gx1, gy1] = quad_bbox(&gq);
                let gw = gx1 - gx0;
                let gh = gy1 - gy0;
                if gh >= 58.0 && gw >= 1.5 * gh {
                    let ga = (gw * gh).max(1.0);
                    let cov: f32 = b0
                        .iter()
                        .map(|b| {
                            let iw = (gx1.min(b[2]) - gx0.max(b[0])).max(0.0);
                            let ih = (gy1.min(b[3]) - gy0.max(b[1])).max(0.0);
                            iw * ih
                        })
                        .sum::<f32>()
                        / ga;
                    if cov < 0.40 {
                        q.push(gq);
                    }
                }
            }
        }
    }

    if q.len() >= 3 {
        let b: Vec<[f32; 4]> = q.iter().map(quad_bbox).collect();
        let mut c_idxs: Vec<usize> = (0..q.len())
            .filter(|&i| {
                let bw = b[i][2] - b[i][0];
                let bh = b[i][3] - b[i][1];
                bh >= 22.0 && bw <= 1.65 * bh && bh <= 1.65 * bw
            })
            .collect();
        if c_idxs.len() >= 3 {
            c_idxs.sort_by(|&a, &c| b[a][0].total_cmp(&b[c][0]));
            let mut used = HashSet::new();
            let mut keep_m = vec![true; q.len()];
            let mut merged_q = Vec::new();
            for pos_a in 0..c_idxs.len() {
                let i = c_idxs[pos_a];
                if used.contains(&i) {
                    continue;
                }
                let mut grp = vec![i];
                let (mut gx0, mut gy0, mut gx1, mut gy1) = (b[i][0], b[i][1], b[i][2], b[i][3]);
                let gh = gy1 - gy0;
                for &j in &c_idxs[(pos_a + 1)..] {
                    if used.contains(&j) {
                        continue;
                    }
                    let [jx0, jy0, jx1, jy1] = b[j];
                    let jh = jy1 - jy0;
                    if (0.5 * (gy0 + gy1) - 0.5 * (jy0 + jy1)).abs() > 0.28 * gh.min(jh) {
                        continue;
                    }
                    if gh.max(jh) > 1.35 * gh.min(jh) {
                        continue;
                    }
                    let gap = jx0 - gx1;
                    if gap < -0.3 * gh || gap > 2.6 * gh {
                        continue;
                    }
                    let sx0 = (gx1.min(jx0).floor() as i32).max(0) as usize;
                    let sx1 = (gx1.max(jx0).ceil() as i32).clamp(0, g.w as i32) as usize;
                    let sy0 = (gy0.min(jy0).floor() as i32).max(0) as usize;
                    let sy1 = (gy1.max(jy1).ceil() as i32).clamp(0, g.h as i32) as usize;
                    if strip_has_vline(g, sx0, sx1, sy0, sy1, 0.72) {
                        continue;
                    }
                    grp.push(j);
                    gx0 = gx0.min(jx0);
                    gy0 = gy0.min(jy0);
                    gx1 = gx1.max(jx1);
                    gy1 = gy1.max(jy1);
                }
                if grp.len() >= 3 {
                    for gi in grp {
                        used.insert(gi);
                        keep_m[gi] = false;
                    }
                    merged_q.push([[gx0, gy0], [gx1, gy0], [gx1, gy1], [gx0, gy1]]);
                }
            }
            if !merged_q.is_empty() {
                let mut next_q: Vec<Quad> = q
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, qq)| if keep_m[i] { Some(qq) } else { None })
                    .collect();
                next_q.extend(merged_q);
                q = next_q;
            }
        }
    }
    Ok(q)
}

pub fn crop_has_real_contrast(g: &GrayImage, q: &Quad, min_contrast: f32) -> bool {
    let [bx0, by0, bx1, by1] = quad_bbox(q);
    let x0 = (bx0.floor() as i32).max(0) as usize;
    let y0 = (by0.floor() as i32).max(0) as usize;
    let x1 = (bx1.ceil() as i32).clamp(0, g.w as i32) as usize;
    let y1 = (by1.ceil() as i32).clamp(0, g.h as i32) as usize;
    if x1 < x0 + 4 || y1 < y0 + 4 {
        return false;
    }
    let mut hist = [0u32; 256];
    let mut vmin = 255u8;
    let mut vmax = 0u8;
    for y in y0..y1 {
        let row = &g.data[y * g.w + x0..y * g.w + x1];
        for &v in row {
            hist[v as usize] += 1;
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
    }
    if ((vmax - vmin) as f32) < min_contrast {
        return false;
    }
    let total = ((y1 - y0) * (x1 - x0)) as f32;
    let t04 = (0.04 * total).ceil() as u32;
    let t96 = (0.96 * total).ceil() as u32;
    let mut acc = 0u32;
    let mut p04 = 0usize;
    let mut p96 = 255usize;
    let mut got04 = false;
    for (i, &c) in hist.iter().enumerate() {
        acc += c;
        if !got04 && acc >= t04 {
            p04 = i;
            got04 = true;
        }
        if acc >= t96 {
            p96 = i;
            break;
        }
    }
    (p96.saturating_sub(p04) as f32) >= min_contrast
}

pub fn merge_scales(q1: &[Quad], q2: &[Quad]) -> Vec<Quad> {
    if q1.is_empty() {
        return q2.to_vec();
    }
    if q2.is_empty() {
        return q1.to_vec();
    }
    let b1: Vec<_> = q1.iter().map(quad_bbox).collect();
    let b2: Vec<_> = q2.iter().map(quad_bbox).collect();
    let c1: Vec<_> = q1.iter().map(quad_center).collect();
    let c2: Vec<_> = q2.iter().map(quad_center).collect();
    let mut keep1 = vec![true; q1.len()];
    let mut add = vec![false; q2.len()];

    for i in 0..q1.len() {
        let mut f = Vec::new();
        for j in 0..q2.len() {
            if c2[j][0] >= b1[i][0] && c2[j][0] <= b1[i][2] && c2[j][1] >= b1[i][1] && c2[j][1] <= b1[i][3] {
                f.push(j);
            }
        }
        if f.len() < 2 {
            continue;
        }
        let h2s: Vec<f32> = f.iter().map(|&j| b2[j][3] - b2[j][1]).collect();
        let hm = median_f32(&h2s);
        let mut cys: Vec<f32> = f.iter().map(|&j| c2[j][1]).collect();
        cys.sort_by(|a, b| a.total_cmp(b));
        let rows = 1 + cys.windows(2).filter(|w| w[1] - w[0] > 0.6 * hm).count();
        let wsum: f32 = f.iter().map(|&j| b2[j][2] - b2[j][0]).sum();
        if rows >= 2 && (b1[i][3] - b1[i][1]) >= 1.6 * hm && (wsum / (b1[i][2] - b1[i][0]).max(1.0) / rows as f32) >= 0.5 {
            keep1[i] = false;
            for j in f {
                add[j] = true;
            }
        }
    }
    for j in 0..q2.len() {
        let (w2, hh2) = quad_w_h(&q2[j]);
        if !(hh2 > 1.6 * w2 && hh2 > 48.0) {
            continue;
        }
        let mut ii = Vec::new();
        for i in 0..q1.len() {
            if c1[i][0] >= b2[j][0] && c1[i][0] <= b2[j][2] && c1[i][1] >= b2[j][1] && c1[i][1] <= b2[j][3] {
                ii.push(i);
            }
        }
        if ii.iter().any(|&i| quad_w_h(&q1[i]).0 > 2.0 * w2) {
            continue;
        }
        if ii.len() == 1 && quad_w_h(&q1[ii[0]]).1 >= 0.9 * hh2 {
            continue;
        }
        let any_in1 = (0..q1.len()).any(|i| c2[j][0] >= b1[i][0] && c2[j][0] <= b1[i][2] && c2[j][1] >= b1[i][1] && c2[j][1] <= b1[i][3]);
        if !ii.is_empty() || !any_in1 {
            for i in ii {
                keep1[i] = false;
            }
            add[j] = true;
        }
    }
    for j in 0..q2.len() {
        let in_any_1 = (0..q1.len()).any(|i| c2[j][0] >= b1[i][0] && c2[j][0] <= b1[i][2] && c2[j][1] >= b1[i][1] && c2[j][1] <= b1[i][3]);
        let has_any_1 = (0..q1.len()).any(|i| c1[i][0] >= b2[j][0] && c1[i][0] <= b2[j][2] && c1[i][1] >= b2[j][1] && c1[i][1] <= b2[j][3]);
        if !in_any_1 && !has_any_1 {
            add[j] = true;
        }
    }
    let mut out = Vec::new();
    for (i, &k) in keep1.iter().enumerate() {
        if k {
            out.push(q1[i]);
        }
    }
    for (j, &a) in add.iter().enumerate() {
        if a {
            out.push(q2[j]);
        }
    }
    out
}

pub fn need_second(g: &GrayImage, q: &[Quad]) -> Option<&'static str> {
    if q.is_empty() {
        return None;
    }
    for qq in q {
        let (w, h) = quad_w_h(qq);
        if h > 1.6 * w && h > 48.0 {
            return Some("vertical");
        }
    }
    for qq in q {
        let (w, h) = quad_w_h(qq);
        if h >= 24.0 && w > 1.2 * h && two_rows(g, qq) {
            return Some("stuck");
        }
    }
    None
}
