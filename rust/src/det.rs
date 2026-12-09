use crate::imgproc::{
    connected_components_8, median_f32, min_area_rect, quantile_f32, resize_area_u8,
    resize_bicubic_u8, resize_bilinear_u8, GrayImage,
};
use crate::ort_api::Session;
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
    #[allow(dead_code)]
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
        let r = up * (1.0f32).min(limit as f32 / (h.max(w) as f32));
        let nw = (((w as f32 * r) / 32.0).round() as usize * 32).max(32);
        let nh = (((h as f32 * r) / 32.0).round() as usize * 32).max(32);
        let a = if r < 1.0 {
            resize_area_u8(g, nw, nh)
        } else if r > 1.0 {
            resize_bicubic_u8(g, nw, nh)
        } else {
            resize_bilinear_u8(g, nw, nh)
        };
        let (mut q, sc) = if up > 1.0 && (nw * nh) as f64 > 1.15 * (limit as f64).powi(2) {
            self.bands_with_limit(&a, 256, limit)?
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
        let r = up * (1.0f32).min(limit as f32 / (g.h.max(g.w) as f32));
        let mut out = Vec::with_capacity(rects.len());
        for &[x0, y0, x1, y1] in rects {
            let c = g.crop_rect(x0, y0, x1, y1);
            let nw = (((c.w as f32 * r) / 32.0).round() as usize * 32).max(96);
            let nh = (((c.h as f32 * r) / 32.0).round() as usize * 32).max(96);
            let a = if r < 1.0 {
                resize_area_u8(&c, nw, nh)
            } else if r > 1.0 {
                resize_bicubic_u8(&c, nw, nh)
            } else {
                resize_bilinear_u8(&c, nw, nh)
            };
            let (mut q, _) = if (nw * nh) as f64 > 1.15 * (limit as f64).powi(2) {
                self.bands_with_limit(&a, 256, limit)?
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
                if dist <= 8.0 {
                    cut.push((q, c, k, mb <= 8.0, mt <= 8.0, dist));
                } else {
                    whole.push((q, c, k, mb <= 8.0, mt <= 8.0, dist));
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
}

pub fn two_rows(g: &GrayImage, q: &Quad) -> bool {
    let lo = 0.02f32;
    let hi = 0.08f32;
    let part = 0.14f32;
    let bb = quad_bbox(q);
    let x0 = (bb[0].floor() as i32).max(0) as usize;
    let y0 = (bb[1].floor() as i32).max(0) as usize;
    let x1 = (bb[2].ceil() as i32).min(g.w as i32).max(0) as usize;
    let y1 = (bb[3].ceil() as i32).min(g.h as i32).max(0) as usize;
    if y1 <= y0 + 11 || x1 <= x0 + 11 {
        return false;
    }
    let ch = y1 - y0;
    let cw = x1 - x0;
    let mut sub = Vec::with_capacity(ch * cw);
    for y in y0..y1 {
        sub.extend_from_slice(&g.data[y * g.w + x0..y * g.w + x1]);
    }
    let med = crate::imgproc::median_u8(&sub);
    let d: Vec<f32> = sub.iter().map(|&v| (v as f32 - med).abs()).collect();
    let p98 = quantile_f32(&d, 0.98);
    let thr = 25.0f32.max(0.5 * p98);
    let mut row = vec![0.0f32; ch];
    for r in 0..ch {
        let cnt = d[r * cw..(r + 1) * cw].iter().filter(|&&v| v > thr).count();
        row[r] = cnt as f32 / cw as f32;
    }
    let mut y = (0.2 * ch as f32) as usize;
    let ylim = (0.8 * ch as f32) as usize;
    while y < ylim {
        if row[y] > lo {
            y += 1;
            continue;
        }
        let mut e = y;
        while e < ch && row[e] <= lo {
            e += 1;
        }
        if e < ch && e - y >= 2 {
            let max_top = row[..y].iter().copied().fold(0.0f32, f32::max);
            let max_bot = row[e..].iter().copied().fold(0.0f32, f32::max);
            let n_top = row[..y].iter().filter(|&&v| v > lo).count();
            let n_bot = row[e..].iter().filter(|&&v| v > lo).count();
            if max_top >= hi && max_bot >= hi && n_top.min(n_bot) >= ((part * ch as f32) as usize).max(5) {
                return true;
            }
        }
        y = e;
    }
    false
}

#[allow(dead_code)]
pub fn split_stuck(det: &LineDet, g: &GrayImage, q1: &[Quad]) -> Result<Option<Vec<Quad>>, String> {
    split_stuck_with_limit(det, g, q1, det.limit.max(1) as usize)
}

pub fn split_stuck_with_limit(det: &LineDet, g: &GrayImage, q1: &[Quad], limit: usize) -> Result<Option<Vec<Quad>>, String> {
    if q1.is_empty() {
        return Ok(None);
    }
    let mut cand = Vec::new();
    for (i, q) in q1.iter().enumerate() {
        let (w, h) = quad_w_h(q);
        if h >= 24.0 && w > 1.5 * h && two_rows(g, q) {
            cand.push((i, h));
        }
    }
    if cand.is_empty() {
        return Ok(None);
    }
    let mut rects = Vec::with_capacity(cand.len());
    let mut bounds = Vec::with_capacity(cand.len());
    for (i, hh) in cand {
        let q = &q1[i];
        let b = quad_bbox(q);
        let m = 16.0f32.max(0.5 * hh);
        let x0 = (b[0] - m).max(0.0) as usize;
        let y0 = (b[1] - m).max(0.0) as usize;
        let x1 = ((b[2] + m).ceil() as usize).min(g.w);
        let y1 = ((b[3] + m).ceil() as usize).min(g.h);
        rects.push([x0, y0, x1, y1]);
        bounds.push((i, b));
    }
    let local_res = det.local_with_limit(g, &rects, 2.0, limit)?;
    let mut keep1 = vec![true; q1.len()];
    let mut added = Vec::new();
    for ((i, b), q2) in bounds.into_iter().zip(local_res) {
        if q2.len() < 2 {
            continue;
        }
        let mut sub = Vec::new();
        let mut cy_sub = Vec::new();
        let mut hs_sub = Vec::new();
        let mut ws_sum = 0.0f32;
        for qq in q2 {
            let [cx, cy] = quad_center(&qq);
            if cx >= b[0] && cx <= b[2] && cy >= b[1] && cy <= b[3] {
                let bb = quad_bbox(&qq);
                hs_sub.push(bb[3] - bb[1]);
                ws_sum += bb[2] - bb[0];
                cy_sub.push(cy);
                sub.push(qq);
            }
        }
        if sub.len() < 2 {
            continue;
        }
        let hm = median_f32(&hs_sub);
        cy_sub.sort_by(|a, b| a.total_cmp(b));
        let rows = 1 + cy_sub.windows(2).filter(|w| w[1] - w[0] > 0.6 * hm).count();
        if rows >= 2
            && (b[3] - b[1]) >= 1.55 * hm
            && (ws_sum / (b[2] - b[0]).max(1.0) / rows as f32) >= 0.45
        {
            keep1[i] = false;
            added.extend(sub);
        }
    }
    if added.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for (k, &keep) in keep1.iter().enumerate() {
        if keep {
            out.push(q1[k]);
        }
    }
    out.extend(added);
    Ok(Some(out))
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
        if h >= 24.0 && w > 1.5 * h && two_rows(g, qq) {
            return Some("stuck");
        }
    }
    None
}
