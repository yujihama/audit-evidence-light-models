use crate::det::Quad;
use crate::imgproc::{
    copy_make_border_const, copy_make_border_replicate, copy_make_border_replicate_rgb,
    get_perspective_transform, median_f32, median_u8, otsu_threshold, polar, project_color_crop_u8,
    quantile_f32, resize_area_u8, resize_bicubic_u8, rot90_rgb, rot90_u8,
    warp_perspective_bilinear_replicate, warp_perspective_bilinear_replicate_rgb, GrayImage, RgbImage,
};
use crate::npz::load_npz;
use crate::ort_api::Session;
use rayon::prelude::*;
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

fn finish_crop(img: &GrayImage, trim_v: bool) -> GrayImage {
    let mut a = tidy(img);
    if trim_v && a.h >= 18 {
        let mut first_y = None;
        let mut last_y = 0usize;
        let mut cnt_rows = 0usize;
        for y in 0..a.h {
            let dark = a.data[y * a.w..(y + 1) * a.w].iter().filter(|&&v| v < 200).count();
            if dark as f32 / a.w.max(1) as f32 >= 0.02 {
                if first_y.is_none() {
                    first_y = Some(y);
                }
                last_y = y;
                cnt_rows += 1;
            }
        }
        if let Some(fy) = first_y {
            if cnt_rows >= 6 {
                let ya = fy.saturating_sub(3);
                let yb = (last_y + 4).min(a.h);
                if yb >= ya + 12 && (yb - ya) + 3 < a.h {
                    a = a.crop_rect(0, ya, a.w, yb);
                }
            }
        }
    } else if a.h >= 36 && a.w as f32 >= 0.7 * a.h as f32 {
        let af: Vec<f32> = a.data.iter().map(|&v| v as f32).collect();
        let bg = quantile_f32(&af, 0.85);
        if bg >= 195.0 {
            let thr_ink = (bg - 42.0).min(200.0);
            let eb = ((0.28 * a.h as f32) as usize).max(2);
            let mut ys = Vec::new();
            for y in 0..a.h {
                let rcnt = a.data[y * a.w..(y + 1) * a.w]
                    .iter()
                    .filter(|&&v| (v as f32) < thr_ink)
                    .count();
                let rmean = rcnt as f32 / a.w.max(1) as f32;
                let mut ok = rcnt >= 2 && rmean >= 0.012;
                if y < eb || y >= a.h.saturating_sub(eb) {
                    ok = ok && rmean < 0.58;
                }
                if ok {
                    ys.push(y);
                }
            }
            if ys.len() >= 4 {
                let y_first = ys[0];
                let y_last = *ys.last().unwrap();
                let ih = y_last - y_first + 1;
                if ih >= 11 && ih <= (0.65 * a.h as f32) as usize {
                    let pv = ((0.16 * ih as f32).round() as usize).max(3);
                    let ya = y_first.saturating_sub(pv);
                    let yb = (y_last + 1 + pv).min(a.h);
                    let mut sub_a = a.crop_rect(0, ya, a.w, yb);
                    let sh_s = sub_a.h;
                    let bg_i = bg.round().clamp(0.0, 255.0) as u8;
                    for ry in [0usize, 1, 2, sh_s.saturating_sub(3), sh_s.saturating_sub(2), sh_s.saturating_sub(1)] {
                        if ry < sh_s {
                            let cnt_r = sub_a.data[ry * sub_a.w..(ry + 1) * sub_a.w]
                                .iter()
                                .filter(|&&v| (v as f32) < bg - 10.0)
                                .count();
                            if cnt_r as f32 / sub_a.w.max(1) as f32 >= 0.65 {
                                for x in 0..sub_a.w {
                                    sub_a.data[ry * sub_a.w + x] = bg_i;
                                }
                            }
                        }
                    }
                    a = sub_a;
                }
            }
        }
    }
    let nw = ((a.w as f32 * 32.0 / a.h.max(1) as f32).round() as usize).clamp(16, 4800);
    if a.h >= 32 {
        resize_area_u8(&a, nw, 32)
    } else {
        resize_bicubic_u8(&a, nw, 32)
    }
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

pub fn warp_quad_rgb(rgb: &RgbImage, q: &Quad, short_pad: bool) -> Option<(RgbImage, f32, f32)> {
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
            let cx0 = ix.max(0).min(rgb.w as i32) as usize;
            let cy0 = iy.max(0).min(rgb.h as i32) as usize;
            let cx1 = (ix + ow as i32).max(0).min(rgb.w as i32) as usize;
            let cy1 = (iy + oh as i32).max(0).min(rgb.h as i32) as usize;
            if cx1 > cx0 && cy1 > cy0 {
                let sub = rgb.crop_rect(cx0, cy0, cx1, cy1);
                let top = (cy0 as i32 - iy) as usize;
                let bot = ((iy + oh as i32) - cy1 as i32) as usize;
                let left = (cx0 as i32 - ix) as usize;
                let right = ((ix + ow as i32) - cx1 as i32) as usize;
                if top > 0 || bot > 0 || left > 0 || right > 0 {
                    return Some((copy_make_border_replicate_rgb(&sub, top, bot, left, right), w, h));
                }
                return Some((sub, w, h));
            }
        }
    }
    let m = pad.ceil() as i32 + 2;
    let x0 = (q.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min).floor() as i32 - m).max(0);
    let y0 = (q.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor() as i32 - m).max(0);
    let x1 = (q.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32 + m + 1).min(rgb.w as i32);
    let y1 = (q.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32 + m + 1).min(rgb.h as i32);
    let dst = [
        [pad, pad],
        [w + pad, pad],
        [w + pad, h + pad],
        [pad, h + pad],
    ];
    if x1 > x0 && y1 > y0 {
        let sub = rgb.crop_rect(x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        let mut ql = *q;
        for pt in &mut ql {
            pt[0] -= x0 as f32;
            pt[1] -= y0 as f32;
        }
        if let Some(hm) = get_perspective_transform(ql, dst) {
            return Some((warp_perspective_bilinear_replicate_rgb(&sub, &hm, ow, oh), w, h));
        }
    }
    let hm = get_perspective_transform(*q, dst)?;
    Some((warp_perspective_bilinear_replicate_rgb(rgb, &hm, ow, oh), w, h))
}

pub fn is_tall(q: &Quad) -> bool {
    let w = (q[1][0] - q[0][0]).hypot(q[1][1] - q[0][1])
        .max((q[2][0] - q[3][0]).hypot(q[2][1] - q[3][1]));
    let h = (q[3][0] - q[0][0]).hypot(q[3][1] - q[0][1])
        .max((q[2][0] - q[1][0]).hypot(q[2][1] - q[1][1]));
    h > 1.6 * w && h > 48.0
}

fn bbox_has_chroma(rgb: &RgbImage, q: &Quad) -> bool {
    let x0 = (q.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min).floor() as i32 - 4).max(0) as usize;
    let y0 = (q.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor() as i32 - 4).max(0) as usize;
    let x1 = (q.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32 + 4).clamp(0, rgb.w as i32) as usize;
    let y1 = (q.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32 + 4).clamp(0, rgb.h as i32) as usize;
    if x1 < x0 + 4 || y1 < y0 + 4 {
        return false;
    }
    let step = if (x1 - x0) >= 24 && (y1 - y0) >= 16 { 2usize } else { 1usize };
    let mut tot = 0usize;
    let mut hit = 0usize;
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let i = (y * rgb.w + x) * 3;
            let r = rgb.data[i];
            let g = rgb.data[i + 1];
            let b = rgb.data[i + 2];
            if r.max(g).max(b) - r.min(g).min(b) >= 26 {
                hit += 1;
            }
            tot += 1;
            x += step;
        }
        y += step;
    }
    hit >= 2usize.max((0.012 * tot as f32) as usize)
}

pub fn crop_with_rgb(g: &GrayImage, q: &Quad, pol: &str, short_pad: bool, rgb: Option<&RgbImage>) -> Option<GrayImage> {
    let tall = is_tall(q);
    let use_short = short_pad || tall;
    let (mut a, _, _) = warp_quad(g, q, use_short)?;
    if tall {
        a = rot90_u8(&a, 1);
    }
    if pol == "color" {
        if let Some(rgb_im) = rgb {
            if bbox_has_chroma(rgb_im, q) {
                if let Some((mut rw, _, _)) = warp_quad_rgb(rgb_im, q, use_short) {
                    if tall {
                        rw = rot90_rgb(&rw, 1);
                    }
                    let (proj_opt, trim_v, skip) = project_color_crop_u8(&rw, &a, pol);
                    if skip {
                        return None;
                    }
                    if let Some(proj) = proj_opt {
                        return Some(finish_crop(&proj, trim_v));
                    }
                }
            }
        }
    }
    let was_dark = median_u8(&a.data) < 165.0;
    Some(finish_crop(&polar(&a, pol), was_dark))
}

#[allow(dead_code)]
pub fn crop(g: &GrayImage, q: &Quad, pol: &str, short_pad: bool) -> Option<GrayImage> {
    crop_with_rgb(g, q, pol, short_pad, None)
}

pub fn restack(a: &GrayImage) -> Option<GrayImage> {
    let t = otsu_threshold(&a.data).min(210);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for y in 0..a.h {
        if (0..a.w).any(|x| a.data[y * a.w + x] < t) {
            ys.push(y);
        }
    }
    for x in 0..a.w {
        if (0..a.h).any(|y| a.data[y * a.w + x] < t) {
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
    if p < 4 || ((bot - top) as f32) < 1.5 * p as f32 {
        return None;
    }
    let mut prof = vec![0.0f32; a.h];
    let mut on_ys = Vec::new();
    for y in 0..a.h {
        let mut cnt = 0usize;
        for x in x0..x1 {
            if a.data[y * a.w + x] < t {
                cnt += 1;
            }
        }
        prof[y] = cnt as f32;
        if cnt > 0 {
            on_ys.push(y);
        }
    }
    if on_ys.is_empty() {
        return None;
    }
    let mut raw_runs: Vec<[usize; 2]> = Vec::new();
    let mut s_y = on_ys[0];
    let mut p_y = on_ys[0];
    for &yy in &on_ys[1..] {
        if yy > p_y + 1 {
            raw_runs.push([s_y, p_y + 1]);
            s_y = yy;
        }
        p_y = yy;
    }
    raw_runs.push([s_y, p_y + 1]);

    let pf = p as f32;
    let mut blocks: Vec<[usize; 2]> = vec![raw_runs[0]];
    for &[ny0, ny1] in &raw_runs[1..] {
        let last = blocks.last_mut().unwrap();
        let gap = (ny0 - last[1]) as f32;
        let comb_h = (ny1 - last[0]) as f32;
        if (gap <= 0.56 * pf && comb_h <= 0.90 * pf) || (gap <= 0.28 * pf && comb_h <= 1.12 * pf) {
            last[1] = ny1;
        } else {
            blocks.push([ny0, ny1]);
        }
    }

    let single_cs: Vec<f32> = blocks
        .iter()
        .filter_map(|&[b0, b1]| {
            let bh = (b1 - b0) as f32;
            if bh >= 0.35 * pf && bh <= 1.25 * pf {
                Some(0.5 * (b0 + b1) as f32)
            } else {
                None
            }
        })
        .collect();
    let diffs: Vec<f32> = single_cs
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| d >= 0.70 * pf && d <= 2.35 * pf)
        .collect();
    let pitch = if diffs.len() >= 2 { median_f32(&diffs) } else { pf };
    let split_ref = pitch.min(1.35 * pf).max(pf);

    let mut final_spans: Vec<(usize, usize)> = Vec::new();
    for [b0, b1] in blocks {
        if (b1 - b0) as f32 <= 1.38 * pf {
            final_spans.push((b0, b1));
        } else {
            let mut y = b0;
            while (b1 - y) as f32 > 1.38 * pf {
                let lo = (y as f32 + 0.65 * pf).round() as usize;
                let hi = (y as f32 + 1.32 * split_ref).round() as usize;
                let hi = hi.min(b1.saturating_sub(2));
                if lo > hi {
                    break;
                }
                let mut best_y = lo;
                let mut best_sc = f32::INFINITY;
                for c in lo..=hi {
                    let sc = prof[c] * 4.0 + ((c as f32 - (y + p) as f32).abs() / pf);
                    if sc < best_sc {
                        best_sc = sc;
                        best_y = c;
                    }
                }
                final_spans.push((y, best_y));
                y = best_y;
            }
            if b1 > y {
                final_spans.push((y, b1));
            }
        }
    }

    let bg = median_u8(&a.data).round().clamp(0.0, 255.0) as u8;
    let sep_w = (p / 10).max(2);
    let mut cells: Vec<GrayImage> = Vec::new();
    for (s0, s1) in final_spans {
        let mut ry0 = None;
        let mut ry1 = 0usize;
        for yy in s0..s1 {
            if prof[yy] > 0.0 {
                if ry0.is_none() {
                    ry0 = Some(yy);
                }
                ry1 = yy + 1;
            }
        }
        let Some(ya) = ry0 else {
            continue;
        };
        if ry1 < ya + 2 {
            continue;
        }
        let mut c = a.crop_rect(x0, ya, x1, ry1);
        if c.h > p || c.w > p {
            let sc = (pf / c.h.max(1) as f32).min(pf / c.w.max(1) as f32);
            let nh_c = ((c.h as f32 * sc).round() as usize).clamp(2, p);
            let nw_c = ((c.w as f32 * sc).round() as usize).clamp(2, p);
            c = resize_area_u8(&c, nw_c, nh_c);
        }
        let pt = (p - c.h) / 2;
        let pb = p - c.h - pt;
        let pl = (p - c.w) / 2;
        let pr = p - c.w - pl;
        if pt > 0 || pb > 0 || pl > 0 || pr > 0 {
            c = copy_make_border_const(&c, pt, pb, pl, pr, bg);
        }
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

pub fn crop_restack_with_rgb(g: &GrayImage, q: &Quad, pol: &str, rgb: Option<&RgbImage>) -> Option<GrayImage> {
    if !is_tall(q) {
        return None;
    }
    let (a, _, _) = warp_quad(g, q, true)?;
    if pol == "color" {
        if let Some(rgb_im) = rgb {
            if let Some((rw, _, _)) = warp_quad_rgb(rgb_im, q, true) {
                let (proj_opt, _, skip) = project_color_crop_u8(&rw, &a, pol);
                if skip {
                    return None;
                }
                if let Some(proj) = proj_opt {
                    let st = restack(&proj)?;
                    return Some(finish_crop(&st, false));
                }
            }
        }
    }
    let st = restack(&polar(&a, pol))?;
    Some(finish_crop(&st, false))
}

#[allow(dead_code)]
pub fn crop_restack(g: &GrayImage, q: &Quad, pol: &str) -> Option<GrayImage> {
    crop_restack_with_rgb(g, q, pol, None)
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

fn pb_push_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn pb_field_varint(num: u32, val: u64) -> Vec<u8> {
    let mut out = Vec::new();
    pb_push_varint(&mut out, ((num as u64) << 3) | 0);
    pb_push_varint(&mut out, val);
    out
}

fn pb_field_bytes(num: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 10);
    pb_push_varint(&mut out, ((num as u64) << 3) | 2);
    pb_push_varint(&mut out, payload.len() as u64);
    out.extend_from_slice(payload);
    out
}

fn make_gemm_onnx_bytes(w_kn: &[f32], b_n: &[f32], k_dim: usize, n_dim: usize) -> Vec<u8> {
    let mk_tensor = |name: &[u8], dims: &[usize], data: &[f32]| -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            t.extend_from_slice(&pb_field_varint(1, d as u64));
        }
        t.extend_from_slice(&pb_field_varint(2, 1)); // FLOAT
        t.extend_from_slice(&pb_field_bytes(8, name));
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &f in data {
            raw.extend_from_slice(&f.to_le_bytes());
        }
        t.extend_from_slice(&pb_field_bytes(9, &raw));
        t
    };
    let mk_vi = |name: &[u8], d0: &[u8], d1: usize| -> Vec<u8> {
        let dim0 = pb_field_bytes(1, &pb_field_bytes(2, d0));
        let dim1 = pb_field_bytes(1, &pb_field_varint(1, d1 as u64));
        let mut shape_b = dim0;
        shape_b.extend_from_slice(&dim1);
        let shape = pb_field_bytes(2, &shape_b);
        let mut tt = pb_field_varint(1, 1);
        tt.extend_from_slice(&shape);
        let tp = pb_field_bytes(1, &tt);
        let mut vi = pb_field_bytes(1, name);
        vi.extend_from_slice(&pb_field_bytes(2, &tp));
        vi
    };
    let mut node = Vec::new();
    node.extend_from_slice(&pb_field_bytes(1, b"x"));
    node.extend_from_slice(&pb_field_bytes(1, b"W"));
    node.extend_from_slice(&pb_field_bytes(1, b"b"));
    node.extend_from_slice(&pb_field_bytes(2, b"y"));
    node.extend_from_slice(&pb_field_bytes(4, b"Gemm"));

    let mut graph = Vec::new();
    graph.extend_from_slice(&pb_field_bytes(1, &node));
    graph.extend_from_slice(&pb_field_bytes(2, b"head_gemm"));
    graph.extend_from_slice(&pb_field_bytes(5, &mk_tensor(b"W", &[k_dim, n_dim], w_kn)));
    graph.extend_from_slice(&pb_field_bytes(5, &mk_tensor(b"b", &[n_dim], b_n)));
    graph.extend_from_slice(&pb_field_bytes(11, &mk_vi(b"x", b"M", k_dim)));
    graph.extend_from_slice(&pb_field_bytes(12, &mk_vi(b"y", b"M", n_dim)));

    let mut model = pb_field_varint(1, 8);
    model.extend_from_slice(&pb_field_bytes(7, &graph));
    model.extend_from_slice(&pb_field_bytes(8, &pb_field_varint(2, 13)));
    model
}

pub struct SparseHead {
    pub w_t: Vec<f32>,
    pub b: Vec<f32>,
    pub gemm_sess: Option<Arc<Session>>,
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
            let mut w_data = w_arr.data.clone();
            let mut b_data = b_arr.data.clone();
            let mut delta_path = dir.join("line_head_delta.json");
            if !delta_path.is_file() && dir.file_name().and_then(|n| n.to_str()) == Some("g4_clean") {
                if let Some(pdir) = dir.parent() {
                    delta_path = pdir.join("g4_clean_qat_int8").join("line_head_delta.json");
                }
            }
            if delta_path.is_file() {
                use base64::Engine as _;
                #[derive(serde::Deserialize)]
                struct HeadDelta {
                    #[serde(default)]
                    model: Option<String>,
                    dim: usize,
                    rows: Vec<usize>,
                    scales: Vec<f32>,
                    db: Vec<f32>,
                    #[serde(rename = "q_dW_b64")]
                    q_dw_b64: String,
                }
                let d_str = std::fs::read_to_string(&delta_path)
                    .map_err(|e| format!("Failed reading {}: {e}", delta_path.display()))?;
                let hd: HeadDelta = serde_json::from_str(&d_str)
                    .map_err(|e| format!("Invalid {}: {e}", delta_path.display()))?;
                let dir_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let model_ok = hd.model.as_deref().unwrap_or(dir_name) == dir_name;
                let raw_q = base64::engine::general_purpose::STANDARD
                    .decode(hd.q_dw_b64.trim())
                    .map_err(|e| format!("Invalid base64 in {}: {e}", delta_path.display()))?;
                if model_ok && hd.dim == emb && raw_q.len() == hd.rows.len() * emb && hd.scales.len() == hd.rows.len() && hd.db.len() == hd.rows.len() {
                    for (ri, &row_idx) in hd.rows.iter().enumerate() {
                        if row_idx < nc {
                            let sc = hd.scales[ri];
                            let base_w = row_idx * emb;
                            let base_q = ri * emb;
                            for c in 0..emb {
                                let qi = raw_q[base_q + c] as i8;
                                w_data[base_w + c] += (qi as f32) * sc;
                            }
                            b_data[row_idx] += hd.db[ri];
                        }
                    }
                }
            }
            let mut w_kn = vec![0.0f32; emb * nc];
            for r_c in 0..nc {
                for k_e in 0..emb {
                    w_kn[k_e * nc + r_c] = w_data[r_c * emb + k_e];
                }
            }
            let gemm_bytes = make_gemm_onnx_bytes(&w_kn, &b_data, emb, nc);
            let gemm_sess = Session::from_bytes(sess.runtime(), &gemm_bytes, 1, true).ok().map(Arc::new);
            Some(SparseHead {
                w_t: w_data,
                b: b_data,
                gemm_sess,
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

        let mut base_bks: Vec<(Vec<usize>, usize)> = Vec::new();
        let mut idx = 0usize;
        while idx < n_crops {
            let s = idx;
            let mut sum_w = widths[order_[idx]];
            let w0 = (sum_w + pad + 15) / 16 * 16;
            let mut w_cur = w0;
            idx += 1;
            while idx < n_crops && (idx - s) < MAX_B {
                let wi = widths[order_[idx]];
                let nw = (wi + pad + 15) / 16 * 16;
                let cnt = idx - s + 1;
                if cnt * nw > PIX_BUDGET {
                    break;
                }
                if nw > w_cur && ((cnt >= 4 && ((cnt * nw - (sum_w + wi)) as f64) > MAX_WASTE * ((sum_w + wi) as f64)) || nw - w0 >= 256) {
                    break;
                }
                sum_w += wi;
                w_cur = nw;
                idx += 1;
            }
            base_bks.push((order_[s..idx].to_vec(), w_cur));
        }

        let nw_eff = rayon::current_num_threads();
        let buckets: Vec<(Vec<usize>, usize)> = if nw_eff >= 2 && n_crops >= 2 {
            let tot_bw: usize = base_bks.iter().map(|(ids, w)| ids.len() * *w).sum();
            let target_bw = (tot_bw / (nw_eff * 2)).max(512);
            let mut split_bks = Vec::with_capacity(base_bks.len() + nw_eff);
            for (ids, w) in base_bks {
                let max_b = (target_bw / w.max(16)).max(1);
                if ids.len() > max_b {
                    let n_ch = (ids.len() + max_b - 1) / max_b;
                    for ci in 0..n_ch {
                        let a = ci * ids.len() / n_ch;
                        let b = (ci + 1) * ids.len() / n_ch;
                        if b > a {
                            split_bks.push((ids[a..b].to_vec(), w));
                        }
                    }
                } else {
                    split_bks.push((ids, w));
                }
            }
            split_bks.sort_by_key(|(ids, w)| std::cmp::Reverse(ids.len() * *w));
            split_bks
        } else {
            base_bks
        };

        let mut results: Vec<Option<LineOutput>> = (0..n_crops).map(|_| None).collect();
        let inv255 = 1.0f32 / 255.0f32;

        let run_bucket = |(ids, w): (Vec<usize>, usize)| -> Result<Vec<(usize, LineOutput)>, String> {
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
            let (lg_all, pm_all, mg_all, topk_cache, raw_full, t_len) = if let Some(head) = &self.head {
                let mut outs_it = outs.into_iter();
                let f_out = outs_it.next().ok_or("Missing emb output from LineReader")?;
                let zb_out = outs_it.next().ok_or("Missing zb output from LineReader")?;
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
                    let mut r_start = 0usize;
                    while r_start < n_act {
                        let k = act_coords[r_start].0;
                        let mut r_end = r_start + 1;
                        while r_end < n_act && act_coords[r_end].0 == k {
                            r_end += 1;
                        }
                        for c in 0..emb_dim {
                            let src = &f_out.data[(k * emb_dim + c) * t_len..(k * emb_dim + c + 1) * t_len];
                            for r in r_start..r_end {
                                f_act[r * emb_dim + c] = src[act_coords[r].1];
                            }
                        }
                        r_start = r_end;
                    }
                    drop(f_out);
                    drop(zb_out);
                    let (mut z, bias_added) = if let Some(gs) = &head.gemm_sess {
                        (gs.run_f32(&f_act, &[n_act as i64, emb_dim as i64])?.into_iter().next().unwrap().data, true)
                    } else {
                        let mut z_buf = vec![0.0f32; n_act * head.nc];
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
                                z_buf.as_mut_ptr(),
                                head.nc as isize,
                                1,
                            );
                        }
                        (z_buf, false)
                    };
                    let mut lse_vec = if return_topk > 0 { vec![0.0f32; n_act] } else { Vec::new() };
                    let mut act_map = if return_topk > 0 { vec![-1i32; bs * t_len] } else { Vec::new() };
                    for (r, &(k, t)) in act_coords.iter().enumerate() {
                        let row = &mut z[r * head.nc..(r + 1) * head.nc];
                        let mut mx1 = f32::NEG_INFINITY;
                        let mut mx2 = f32::NEG_INFINITY;
                        let mut argmax = 0usize;
                        for (c, v) in row.iter_mut().enumerate() {
                            if !bias_added {
                                *v += head.b[c];
                            }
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
                (lg, pm, mg, cache_opt, None, t_len)
            } else {
                let raw = outs.into_iter().next().ok_or("Missing output from LineReader")?;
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
                (lg, pm, mg, None, Some(raw), t_len)
            };

            let mut b_out = Vec::with_capacity(ids.len());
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
                    } else if let Some(ref raw) = raw_full {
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

                b_out.push((
                    i,
                    LineOutput {
                        text,
                        conf,
                        raw_ids: row.to_vec(),
                        raw_probs: p_row.to_vec(),
                        margin,
                        topk,
                    },
                ));
            }
            Ok(b_out)
        };

        let bucket_outs: Vec<Vec<(usize, LineOutput)>> = if buckets.len() >= 2 && rayon::current_num_threads() > 1 {
            buckets.into_par_iter().map(run_bucket).collect::<Result<Vec<_>, _>>()?
        } else {
            buckets.into_iter().map(run_bucket).collect::<Result<Vec<_>, _>>()?
        };
        for b_vec in bucket_outs {
            for (i, lo) in b_vec {
                results[i] = Some(lo);
            }
        }
        Ok(results.into_iter().map(|o| o.unwrap()).collect())
    }
}

pub struct LineChecker {
    pub sess: Arc<Session>,
}

impl LineChecker {
    pub fn filter(text: &str, cf: f32, p_text: f32, has_unk: bool, drop: f32, drop_conf: f32, strict_short: bool) -> bool {
        let t = text.trim();
        let n = t.chars().count();
        let p_bg = 1.0 - p_text;
        if p_bg >= drop && cf < drop_conf {
            return false;
        }
        if strict_short {
            if p_bg >= 0.62 && n <= 2 && cf < 0.85 {
                return false;
            }
            if n <= 2 && (has_unk || t.contains('□') || t.contains('■')) && cf < 0.50 && p_text < 0.72 {
                return false;
            }
            if n <= 2 && cf < 0.28 && p_text < 0.60 {
                return false;
            }
        }
        true
    }

    #[allow(dead_code)]
    pub fn check(&self, crops: &[GrayImage]) -> Result<(Vec<[f32; 3]>, Vec<[f32; 4]>), String> {
        let (p, ex, _) = self.check_with_icons(crops)?;
        Ok((p, ex))
    }

    pub fn check_with_icons(&self, crops: &[GrayImage]) -> Result<(Vec<[f32; 3]>, Vec<[f32; 4]>, Vec<Vec<f32>>), String> {
        let n = crops.len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let mut out = vec![[0.0f32; 3]; n];
        let mut ex = vec![[0.0f32, 1.0, 0.0, 0.0]; n];
        let mut icon_p: Vec<Vec<f32>> = vec![Vec::new(); n];
        let widths: Vec<usize> = crops.iter().map(|c| c.w).collect();
        let mut order_: Vec<usize> = (0..n).collect();
        order_.sort_by_key(|&i| widths[i]);
        let inv255 = 1.0f32 / 255.0f32;
        let mut buckets: Vec<(Vec<usize>, usize)> = Vec::new();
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
            buckets.push((order_[s..idx].to_vec(), w_cur));
        }
        let run_chk_bucket = |(ids, w_cur): (Vec<usize>, usize)| -> Result<Vec<(usize, [f32; 3], Option<[f32; 4]>, Vec<f32>)>, String> {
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
            let mut b_res = Vec::with_capacity(ids.len());
            for (k, &i) in ids.iter().enumerate() {
                let w_frames = ((widths[i] + 3) / 4).max(1).min(t_len);
                let mut z = vec![0.0f32; ch];
                for c in 0..ch {
                    let base = (k * ch + c) * t_len;
                    let sum: f32 = lg.data[base..base + w_frames].iter().sum();
                    z[c] = sum / w_frames as f32;
                }
                let ic_vec = if ch >= 9 {
                    let base8 = (k * ch + 8) * t_len;
                    lg.data[base8..base8 + w_frames]
                        .iter()
                        .map(|&v| 1.0f32 / (1.0f32 + (-v.clamp(-30.0, 30.0)).exp()))
                        .collect()
                } else {
                    Vec::new()
                };
                if ch == 3 {
                    let mx = z[0].max(z[1]).max(z[2]);
                    let e0 = (z[0] - mx).exp();
                    let e1 = (z[1] - mx).exp();
                    let e2 = (z[2] - mx).exp();
                    let se = e0 + e1 + e2;
                    b_res.push((i, [e0 / se, e1 / se, e2 / se], None, ic_vec));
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
                    b_res.push((
                        i,
                        [(1.0 - kd[2]) * od[0], (1.0 - kd[2]) * od[1], kd[2]],
                        Some([kd[1] / (1.0 - kd[2]).max(1e-6), sc[0], sc[1], sc[2]]),
                        ic_vec,
                    ));
                }
            }
            Ok(b_res)
        };
        let chk_outs = if buckets.len() >= 2 && rayon::current_num_threads() > 1 {
            buckets.into_par_iter().map(run_chk_bucket).collect::<Result<Vec<_>, _>>()?
        } else {
            buckets.into_iter().map(run_chk_bucket).collect::<Result<Vec<_>, _>>()?
        };
        for b_vec in chk_outs {
            for (i, o_val, ex_opt, ic_vec) in b_vec {
                out[i] = o_val;
                if let Some(ev) = ex_opt {
                    ex[i] = ev;
                }
                icon_p[i] = ic_vec;
            }
        }
        Ok((out, ex, icon_p))
    }
}

pub enum IconResolveResult {
    Line {
        text: String,
        has_unknown: bool,
        unknown_spans: Vec<[usize; 2]>,
    },
    IconOnly {
        p_icon: f32,
    },
}

pub(crate) fn is_icon_shape_alias(c: char) -> bool {
    matches!(
        c,
        '○' | '●' | '◎' | '△' | '▲' | '▽' | '▼' | '◇' | '◆' | '☆' | '★' | 'O' | '口' | 'ロ' | '図' | '回' | '田' | '凹' | '凸'
    )
}

fn is_icon_enclosed_kanji(c: char) -> bool {
    matches!(c, '図' | '回' | '田' | '凹' | '凸')
}

pub fn extract_icon_spans(crop_img: &GrayImage, icon_prob: &[f32]) -> Vec<(usize, usize, f32, f32)> {
    extract_icon_spans_shifted(crop_img, icon_prob, 0)
}

pub fn extract_icon_spans_shifted(crop_img: &GrayImage, icon_prob: &[f32], px_shift: isize) -> Vec<(usize, usize, f32, f32)> {
    let w = crop_img.w;
    if w == 0 || crop_img.h == 0 || icon_prob.is_empty() {
        return Vec::new();
    }
    let t4 = icon_prob.len();
    let mut raw: Vec<[usize; 2]> = Vec::new();
    let mut f = 0usize;
    while f < t4 {
        if icon_prob[f] >= 0.50 {
            let mut e = f + 1;
            while e < t4 && icon_prob[e] >= 0.50 {
                e += 1;
            }
            if (e - f) >= 2 && icon_prob[f..e].iter().copied().fold(0.0f32, f32::max) >= 0.80 {
                raw.push([f, e]);
            }
            f = e;
        } else {
            f += 1;
        }
    }
    if raw.is_empty() {
        return Vec::new();
    }
    let mut merged: Vec<[usize; 2]> = vec![raw[0]];
    for &[f0, f1] in &raw[1..] {
        let last = merged.last_mut().unwrap();
        let pf1 = last[1];
        if f0.saturating_sub(pf1) <= 1
            && (f0 == pf1 || icon_prob[pf1..f0].iter().copied().fold(1.0f32, f32::min) >= 0.32)
        {
            last[1] = f1;
        } else {
            merged.push([f0, f1]);
        }
    }
    let mut spans = Vec::new();
    for [f0, f1] in merged {
        let nf = f1.saturating_sub(f0);
        if nf < 2 {
            continue;
        }
        let seg_p = &icon_prob[f0..f1];
        let pk = seg_p.iter().copied().fold(0.0f32, f32::max);
        let mn = seg_p.iter().copied().sum::<f32>() / (nf as f32);
        if nf == 2 && (pk < 0.88 || mn < 0.74) {
            continue;
        }
        if nf == 3 && (pk < 0.86 || mn < 0.72) {
            continue;
        }
        if nf >= 4 && (pk < 0.80 || mn < 0.65) {
            continue;
        }
        let px0 = ((4 * f0) as isize - px_shift).clamp(0, w as isize) as usize;
        let px1 = ((4 * f1) as isize - px_shift).clamp(0, w as isize) as usize;
        if px1 <= px0 {
            continue;
        }
        let mut sub = Vec::with_capacity(crop_img.h * (px1 - px0));
        for y in 0..crop_img.h {
            for x in px0..px1 {
                sub.push(crop_img.data[y * w + x] as f32);
            }
        }
        if sub.len() < 32 {
            continue;
        }
        let p04 = quantile_f32(&sub, 0.04);
        let p85 = quantile_f32(&sub, 0.85);
        let p96 = quantile_f32(&sub, 0.96);
        if (p96 - p04) < 48.0 {
            continue;
        }
        let thr = (p85 - 38.0).min(200.0);
        if sub.iter().filter(|&&v| v < thr).count() < 20 {
            continue;
        }
        spans.push((px0, px1, pk, mn));
    }
    spans
}

/// Returns true if character `i0` has an immediate ASCII alphanumeric or `punct` neighbor.
fn has_ascii_neighbor(chars: &[char], i0: usize, punct: &str) -> bool {
    let is_adj = |c: char| c.is_ascii() && (c.is_ascii_alphanumeric() || punct.contains(c));
    (i0 > 0 && is_adj(chars[i0 - 1])) || (i0 + 1 < chars.len() && is_adj(chars[i0 + 1]))
}

pub fn resolve_icon_line(
    text: &str,
    raw_ids: &[usize],
    raw_probs: &[f32],
    crop_img: &GrayImage,
    icon_prob: &[f32],
    is_hand: bool,
    chk: Option<&LineChecker>,
) -> IconResolveResult {
    let mut weak_owned: Option<String> = None;
    if !text.is_empty()
        && !icon_prob.is_empty()
        && !raw_ids.is_empty()
        && raw_ids.len() == raw_probs.len()
        && raw_probs.iter().copied().fold(1.0f32, f32::min) < 0.20
    {
        let chs: Vec<char> = text.chars().collect();
        if let Some(ps) = decoded_char_probs(raw_ids, raw_probs, chs.len()) {
            let trigger = (ps.len() == 1 && ps[0] < 0.10)
                || (ps[0] >= 0.80 && *ps.last().unwrap() >= 0.80 && ps.iter().all(|&p| p < 0.20 || p >= 0.80));
            if trigger {
                weak_owned = Some(
                    chs.into_iter()
                        .zip(ps)
                        .map(|(ch, p)| if p < 0.20 && !ch.is_whitespace() { '□' } else { ch })
                        .collect(),
                );
            }
        }
    }
    let text = weak_owned.as_deref().unwrap_or(text);
    let t_strip = text.trim();
    let t_strip_chars = t_strip.chars().count();

    let mut used_phase_shift = false;
    let mut raw_spans = extract_icon_spans_shifted(crop_img, icon_prob, 0);
    if !is_hand && raw_spans.is_empty() && crop_img.w > 0 && crop_img.h == 32 && !icon_prob.is_empty() {
        if let Some(c_chk) = chk {
            let mx0 = icon_prob.iter().copied().fold(0.0f32, f32::max);
            if (0.42..0.80).contains(&mx0) {
                for sh in [2usize, 3, 1] {
                    let pw = crop_img.w + sh;
                    let mut pdata = vec![255u8; pw * 32];
                    for y in 0..32 {
                        pdata[y * pw + sh..y * pw + pw].copy_from_slice(&crop_img.data[y * crop_img.w..(y + 1) * crop_img.w]);
                    }
                    let c_pad = GrayImage { w: pw, h: 32, data: pdata };
                    if let Ok((_, _, ics)) = c_chk.check_with_icons(&[c_pad]) {
                        if let Some(ip2) = ics.into_iter().next() {
                            let cand: Vec<(usize, usize, f32, f32)> = extract_icon_spans_shifted(crop_img, &ip2, sh as isize)
                                .into_iter()
                                .filter(|&(a, b, pk, mn)| b.saturating_sub(a) >= 16 && pk >= 0.88 && mn >= 0.75)
                                .collect();
                            if !cand.is_empty() {
                                raw_spans = cand;
                                used_phase_shift = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    if raw_spans.is_empty() && !text.contains('□') {
        return IconResolveResult::Line {
            text: text.to_string(),
            has_unknown: false,
            unknown_spans: Vec::new(),
        };
    }
    let t_chars: Vec<char> = text.chars().collect();
    let w = crop_img.w.max(1) as f32;
    let (cxs, cprobs): (Vec<f32>, Vec<f32>) = if t_chars.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let mut chars_t = Vec::new();
        let n_raw = raw_ids.len().min(raw_probs.len());
        let mut t = 0usize;
        while t < n_raw {
            let cid = raw_ids[t];
            if cid > 0 {
                let t0 = t;
                let mut pm = raw_probs[t];
                t += 1;
                while t < n_raw && raw_ids[t] == cid {
                    if raw_probs[t] > pm {
                        pm = raw_probs[t];
                    }
                    t += 1;
                }
                chars_t.push((t0, t, pm));
            } else {
                t += 1;
            }
        }
        if n_raw > 0 && chars_t.len() == t_chars.len() {
            let scale = w / n_raw as f32;
            (
                chars_t.iter().map(|&(a, b, _)| 0.5 * (a + b) as f32 * scale).collect(),
                chars_t.iter().map(|&(_, _, pm)| pm).collect(),
            )
        } else if n_raw > 0 && !chars_t.is_empty() {
            let scale = w / n_raw as f32;
            let tc: Vec<(f32, f32)> = chars_t.iter().map(|&(a, b, pm)| (0.5 * (a + b) as f32 * scale, pm)).collect();
            let cxs_v: Vec<f32> = (0..t_chars.len())
                .map(|i| (i as f32 + 0.5) * w / t_chars.len() as f32)
                .collect();
            let cp_v: Vec<f32> = cxs_v
                .iter()
                .map(|&cx| {
                    tc.iter()
                        .min_by(|a, b| (a.0 - cx).abs().total_cmp(&(b.0 - cx).abs()))
                        .map(|x| x.1)
                        .unwrap_or(0.0)
                })
                .collect();
            (cxs_v, cp_v)
        } else {
            (
                (0..t_chars.len())
                    .map(|i| (i as f32 + 0.5) * w / t_chars.len() as f32)
                    .collect(),
                vec![0.0f32; t_chars.len()],
            )
        }
    };

    let non_ws_cnt = t_chars.iter().filter(|&&ch| !ch.is_whitespace() && ch != '□').count();
    let ov_pad: f32 = if non_ws_cnt == 1 && crop_img.w <= 68 { 10.0 } else { 3.0 };
    let real_cxs: Vec<f32> = t_chars
        .iter()
        .zip(cxs.iter())
        .filter_map(|(&ch, &cx)| if !ch.is_whitespace() && ch != '□' { Some(cx) } else { None })
        .collect();
    let med_cw = if real_cxs.len() >= 2 {
        let diffs: Vec<f32> = real_cxs
            .windows(2)
            .filter_map(|win| if win[1] > win[0] { Some(win[1] - win[0]) } else { None })
            .collect();
        if !diffs.is_empty() {
            median_f32(&diffs)
        } else {
            w / (t_chars.len().max(1) as f32)
        }
    } else {
        w / (t_chars.len().max(1) as f32)
    };

    let mut spans: Vec<(usize, usize, f32)> = Vec::with_capacity(raw_spans.len());
    for (px0, px1, pk, mn) in raw_spans {
        if is_hand && t_strip_chars >= 3 && (pk < 0.97 || mn < 0.90) {
            continue;
        }
        let w_sp = px1.saturating_sub(px0);
        let ov_idx: Vec<usize> = t_chars
            .iter()
            .zip(cxs.iter())
            .enumerate()
            .filter_map(|(i, (&ch, &cx))| {
                if !ch.is_whitespace() && ch != '□' && (px0 as f32 - ov_pad) <= cx && cx <= (px1 as f32 + ov_pad) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        if used_phase_shift {
            if ov_idx.len() != 1 || t_chars[ov_idx[0]].is_ascii() {
                continue;
            }
            let mut sum_ocp = 0.0f32;
            let mut n_ocp = 0usize;
            for (i, &ch) in t_chars.iter().enumerate() {
                if !ov_idx.contains(&i) && !ch.is_whitespace() && ch != '□' {
                    sum_ocp += cprobs[i];
                    n_ocp += 1;
                }
            }
            if n_ocp == 0 || (sum_ocp / (n_ocp as f32)) < 0.82 || cprobs[ov_idx[0]] >= 0.70 {
                continue;
            }
        }
        if ov_idx.is_empty() {
            if w_sp >= 16 && pk >= 0.88 {
                spans.push((px0, px1, pk));
            }
            continue;
        }
        // 既に読めている文字を '■' で置換するには強いアイコン根拠(peak >= 0.88)を必須とする
        if pk < 0.88 {
            continue;
        }
        if ov_idx.len() >= 2 && (w_sp as f32) < 12.0 * (ov_idx.len() as f32) {
            continue;
        }
        let mut all_ok = true;
        for &i0 in &ov_idx {
            let ch0 = t_chars[i0];
            if ch0.is_ascii() && (ch0.is_ascii_alphanumeric() || matches!(ch0, '+' | '-' | '.' | ',')) && !matches!(ch0, '0' | 'O') {
                if ov_idx.len() == 1
                    && (non_ws_cnt >= 2 || !ch0.is_ascii_digit())
                    && !has_ascii_neighbor(&t_chars, i0, "-_.,")
                    && cprobs[i0] < 0.50
                    && w_sp >= 16
                    && pk >= 0.96
                    && mn >= 0.90
                {
                    continue;
                }
                all_ok = false;
                break;
            }
            let has_num_prefix = i0 > 0 && !ov_idx.contains(&(i0 - 1)) && {
                let prev_c = t_chars[i0 - 1];
                prev_c.is_ascii_digit()
                    || matches!(
                        prev_c,
                        '０'..='９' | '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '百' | '千' | '万' | '第' | '全' | '各' | '数' | '何'
                    )
            };
            if has_num_prefix && cprobs[i0] >= 0.55 && pk < 0.94 {
                all_ok = false;
                break;
            }
            if is_icon_shape_alias(ch0) {
                if cprobs[i0] < 0.84 {
                    continue;
                }
                if w_sp >= 16 {
                    if is_icon_enclosed_kanji(ch0) && has_num_prefix {
                        all_ok = false;
                        break;
                    }
                    let (req_pk, req_mn) = if is_icon_enclosed_kanji(ch0) {
                        (0.94f32, 0.84f32)
                    } else {
                        (0.92f32, 0.82f32)
                    };
                    if pk >= req_pk && mn >= req_mn {
                        if ch0 == 'O' && has_ascii_neighbor(&t_chars, i0, "-_") {
                            all_ok = false;
                            break;
                        }
                        continue;
                    }
                }
                all_ok = false;
                break;
            }
            if ch0 == '0' {
                if non_ws_cnt == 1 && cprobs[i0] < 0.78 && w_sp >= 16 && pk >= 0.88 && mn >= 0.78 {
                    continue;
                }
                if cprobs[i0] < 0.84
                    && w_sp >= 16
                    && pk >= 0.92
                    && mn >= 0.82
                    && !has_ascii_neighbor(&t_chars, i0, "-_")
                {
                    continue;
                }
                all_ok = false;
                break;
            }
            if cprobs[i0] < 0.84 {
                continue;
            }
            if ov_idx.len() == 1
                && w_sp >= 16
                && !ch0.is_ascii()
                && !has_num_prefix
                && (w_sp as f32) > 1.85 * med_cw
                && pk >= 0.985
                && mn >= 0.93
            {
                continue;
            }
            all_ok = false;
            break;
        }
        if all_ok {
            spans.push((px0, px1, pk));
        }
    }

    if spans.is_empty() && !text.contains('□') {
        return IconResolveResult::Line {
            text: text.to_string(),
            has_unknown: false,
            unknown_spans: Vec::new(),
        };
    }

    if !spans.is_empty() {
        let any_uncovered_real = t_chars.iter().zip(cxs.iter()).any(|(&ch, &cx)| {
            !ch.is_whitespace()
                && ch != '□'
                && !spans.iter().any(|&(px0, px1, _)| (px0 as f32 - ov_pad) <= cx && cx <= (px1 as f32 + ov_pad))
        });
        if !any_uncovered_real {
            let span_sum: usize = spans.iter().map(|&(px0, px1, _)| px1.saturating_sub(px0)).sum();
            let span_cov = (span_sum as f32) / w.max(1.0);
            let max_pk = spans.iter().map(|s| s.2).fold(0.0f32, f32::max);
            let is_rule_punct = !t_strip.is_empty()
                && t_strip.chars().all(|c| matches!(c, '-' | 'ー' | '―' | '─' | '━' | '_' | '=' | '~' | '〜' | '・' | '.'));
            let mut is_ascii_alnum_tok = !t_strip.is_empty()
                && t_strip
                    .chars()
                    .all(|c| c.is_ascii() && (c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.' | ',')))
                && t_strip != "0"
                && t_strip != "O";
            if is_ascii_alnum_tok && t_strip_chars == 1 && max_pk >= 0.96 {
                let mut max_cp = f32::NEG_INFINITY;
                let mut any_cp = false;
                for (&ch, &cp) in t_chars.iter().zip(cprobs.iter()) {
                    if !ch.is_whitespace() && ch != '□' {
                        max_cp = max_cp.max(cp);
                        any_cp = true;
                    }
                }
                if any_cp && max_cp < 0.50 {
                    is_ascii_alnum_tok = false;
                }
            }
            let req_pk_only = if is_hand { 0.88 } else { 0.84 };
            let req_cov_only = if is_hand { 0.38 } else { 0.32 };
            if !(is_hand && t_strip_chars >= 3)
                && max_pk >= req_pk_only
                && span_cov >= req_cov_only
                && !is_rule_punct
                && !is_ascii_alnum_tok
            {
                return IconResolveResult::IconOnly { p_icon: max_pk };
            }
            if !text.contains('□') {
                return IconResolveResult::Line {
                    text: text.to_string(),
                    has_unknown: false,
                    unknown_spans: Vec::new(),
                };
            }
        }
    }

    let mut events: Vec<(f32, u8, usize, char, bool)> = Vec::with_capacity(t_chars.len() + spans.len());
    for (i, (&ch, &cx)) in t_chars.iter().zip(cxs.iter()).enumerate() {
        if spans.iter().any(|&(px0, px1, _)| (px0 as f32 - ov_pad) <= cx && cx <= (px1 as f32 + ov_pad)) {
            continue;
        }
        let is_unk = ch == '□';
        events.push((cx, u8::from(is_unk), i, if is_unk { '■' } else { ch }, is_unk));
    }
    for (si, &(px0, px1, _)) in spans.iter().enumerate() {
        events.push((0.5 * (px0 + px1) as f32, 1, t_chars.len() + si, '■', true));
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    let mut final_text = String::with_capacity(events.len() * 3);
    let mut unknown_spans = Vec::new();
    let mut prev_unk = false;
    let mut out_idx = 0usize;
    for (_, _, _, ch, is_unk) in events {
        if is_unk && prev_unk {
            continue;
        }
        final_text.push(ch);
        if is_unk {
            unknown_spans.push([out_idx, out_idx + 1]);
        }
        prev_unk = is_unk;
        out_idx += 1;
    }
    let has_unknown = !unknown_spans.is_empty();
    IconResolveResult::Line {
        text: final_text,
        has_unknown,
        unknown_spans,
    }
}

#[inline]
fn is_lower_hex_char(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, 'a'..='f' | '-')
}

pub struct CodeSpecialist {
    pub read: LineReader,
    pub char_set: HashSet<char>,
    pub span_set: HashSet<char>,
    pub conf_th: f32,
}

impl CodeSpecialist {
    pub fn load(sess: Arc<Session>, onnx_path: &Path, conf_th: f32) -> Result<Self, String> {
        let read = LineReader::load(sess, onnx_path)?;
        let char_set: HashSet<char> = read.chars.iter().copied().filter(|&c| c != '□').collect();
        let span_set: HashSet<char> = char_set
            .iter()
            .copied()
            .filter(|&c| c.is_ascii() && (c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '#' | '.')))
            .collect();
        Ok(Self {
            read,
            char_set,
            span_set,
            conf_th,
        })
    }

    pub fn eligible(&self, text: &str, min_conf: f32) -> bool {
        let n_ch = text.chars().count();
        if text.is_empty() || n_ch > 64 || min_conf >= self.conf_th {
            return false;
        }
        if n_ch >= 24
            && text.chars().any(|c| matches!(c, 'a'..='f'))
            && text.chars().all(is_lower_hex_char)
            && min_conf >= 0.88
        {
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
        if l_len < 4 || raw_ids.is_empty() {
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
        let ink_thr = bg.saturating_sub(26).max(20);
        let mut col_ink = vec![0usize; w];
        for x in 0..w {
            let mut cnt = 0usize;
            for y in 0..crop_img.h {
                if crop_img.data[y * w + x] < ink_thr {
                    cnt += 1;
                }
            }
            col_ink[x] = cnt;
        }

        let mut spans = Vec::new();
        let mut i = 0usize;
        while i < l_len {
            if !self.span_set.contains(&tchars[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < l_len && self.span_set.contains(&tchars[j]) {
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
            if b >= a + 4 {
                let sub = &tchars[a..b];
                if sub.len() >= 16
                    && sub.iter().any(|&c| matches!(c, 'a'..='f'))
                    && sub.iter().copied().all(is_lower_hex_char)
                {
                    i = j;
                    continue;
                }
                let has_alpha = sub.iter().any(|c| c.is_ascii_alphabetic());
                let has_dig_sep = sub.iter().any(|c| c.is_ascii_digit() || matches!(c, '-' | '.' | '_' | '#'));
                if has_alpha && has_dig_sep {
                    let probs: Vec<f32> = (a..b).map(|p| chars_t[p].2).collect();
                    let min_p = probs.iter().copied().fold(f32::INFINITY, f32::min);
                    let is_homo_c = |c: char| {
                        matches!(
                            c,
                            '0' | 'O' | 'o' | '1' | 'I' | 'l' | '|' | 'v' | 'y' | 'B' | '8' | 'S' | '5' | 'Z' | '2' | 'G' | '6'
                        )
                    };
                    let need_sub = min_p < 0.90
                        || sub.iter().copied().zip(probs.iter().copied()).any(|(ch, pr)| is_homo_c(ch) && pr < 0.985);
                    if need_sub {
                        let px0 = if a > 0 {
                            let ca = (0.5 * (chars_t[a - 1].1 + chars_t[a].0) as f32 * scale).round() as isize;
                            let la = (ca - 9).max(0) as usize;
                            let lb = ((ca + 2).max(0) as usize).min(w);
                            if lb > la {
                                let mut best_x = la;
                                for xx in (la + 1)..lb {
                                    if col_ink[xx] < col_ink[best_x] {
                                        best_x = xx;
                                    }
                                }
                                best_x
                            } else {
                                (ca - 4).max(0) as usize
                            }
                        } else {
                            (((chars_t[a].0 as f32 - 3.5) * scale).floor() as isize).max(0) as usize
                        };
                        let px1 = if b < l_len {
                            let cb = (0.5 * (chars_t[b - 1].1 + chars_t[b].0) as f32 * scale).round() as isize;
                            let ra = ((cb - 9).max((px0 + 4) as isize)) as usize;
                            let rb = ((cb + 2).max(0) as usize).min(w);
                            if rb > ra {
                                let mut best_x = ra;
                                for xx in (ra + 1)..rb {
                                    if col_ink[xx] < col_ink[best_x] {
                                        best_x = xx;
                                    }
                                }
                                (best_x + 1).min(w)
                            } else {
                                (cb.max(0) as usize).min(w)
                            }
                        } else {
                            (((chars_t[b - 1].1 as f32 + 2.5) * scale).ceil() as usize).min(w)
                        };
                        if px1 >= px0 + 12 {
                            let sub_im = crop_img.crop_rect(px0, 0, px1, crop_img.h);
                            let padded = copy_make_border_const(&sub_im, 0, 0, 10, 10, bg);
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
        if cand_txt.is_empty() {
            return sub.to_vec();
        }
        let is_trim_punc = |c: char| matches!(c, ' ' | ':' | ',' | '.' | '/' | '|' | '!' | '(' | ')' | '[' | ']');
        let trimmed_str = cand_txt.trim_matches(is_trim_punc);
        let c_clean: Vec<char> = trimmed_str.chars().collect();
        let raw_c: Vec<char> = cand_txt.chars().collect();
        let n = sub.len();
        let mut trimmed_bleed = false;
        let cchars: Vec<char> = if c_clean.len() == n {
            c_clean
        } else if right_adj
            && c_clean.len() == n + 1
            && c_clean[..n].iter().zip(sub.iter()).filter(|(a, b)| a == b).count() + 2 >= n
        {
            trimmed_bleed = true;
            c_clean[..n].to_vec()
        } else if left_adj
            && c_clean.len() == n + 1
            && c_clean[1..].iter().zip(sub.iter()).filter(|(a, b)| a == b).count() + 2 >= n
        {
            trimmed_bleed = true;
            c_clean[1..].to_vec()
        } else if left_adj
            && right_adj
            && c_clean.len() == n + 2
            && c_clean[1..n + 1].iter().zip(sub.iter()).filter(|(a, b)| a == b).count() + 2 >= n
        {
            trimmed_bleed = true;
            c_clean[1..n + 1].to_vec()
        } else if raw_c.len() == n {
            raw_c
        } else {
            return sub.to_vec();
        };

        let mean_orig: f32 = probs.iter().sum::<f32>() / probs.len().max(1) as f32;
        let min_cf_req = if trimmed_bleed {
            (mean_orig - 0.08).min(0.86)
        } else {
            mean_orig - 0.03
        };
        if cand_cf < min_cf_req {
            return sub.to_vec();
        }
        let pr_cap = if sub.contains(&'-') && cand_cf >= (if trimmed_bleed { 0.88 } else { 0.94 }) {
            0.985
        } else {
            0.90
        };
        let is_homo = |c: char| {
            matches!(
                c,
                '0' | 'O' | 'o' | '1' | 'I' | 'l' | '|' | 'v' | 'y' | 'B' | '8' | 'S' | '5' | 'Z' | '2' | 'G' | '6'
            )
        };
        let mut out = sub.to_vec();
        for p in 0..n {
            let c_old = sub[p];
            let c_new = cchars[p];
            if c_old == c_new || probs[p] >= pr_cap {
                continue;
            }
            if matches!(c_old, 'O' | 'I') && matches!(c_new, '0' | '1') {
                continue;
            }
            if !(is_homo(c_old) && is_homo(c_new)) {
                continue;
            }
            if left_adj && p == 0 && (c_new == '1' || c_new == 'I') && c_old != 'l' && c_old != '|' {
                continue;
            }
            if right_adj && p + 1 == n && (c_new == '1' || c_new == 'I') && c_old != 'l' && c_old != '|' {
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
    pub ctc_temp: f32,
    pub max_cal_gap: f32,
}

impl CTCRescorer {
    pub fn load(sess: Arc<Session>, chars_path: &Path, rchars: Vec<char>, alpha: f32, ctc_temp: f32) -> Result<Self, String> {
        if !alpha.is_finite() || !ctc_temp.is_finite() || ctc_temp <= 0.0 {
            return Err("Invalid CTC rescore configuration".into());
        }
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
            ctc_temp,
            max_cal_gap: 1.20,
        })
    }

    pub fn rescore_lines(&self, texts: &[String], topks: &[Option<Vec<TopKItem>>]) -> Result<Vec<String>, String> {
        let mut cands: Vec<(usize, Vec<char>, Vec<(usize, &TopKItem)>)> = Vec::new();
        let inv_t = 1.0f32 / self.ctc_temp.max(1e-3);
        let raw_gap_lim = self.max_cal_gap * self.ctc_temp;
        for (idx, (txt, tk_opt)) in texts.iter().zip(topks.iter()).enumerate() {
            let tk = match tk_opt {
                Some(t) => t,
                None => continue,
            };
            let tchars: Vec<char> = txt.chars().collect();
            let l = tchars.len();
            if !(2..=96).contains(&l) || tk.len() != l {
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
                let c0 = self.rchars.get(item.ids[0] - 1).copied().unwrap_or('\0');
                if c0.is_ascii() || is_protected_num_sec(c0) || !self.c2i.contains_key(&c0) {
                    continue;
                }
                let lp0 = item.logps[0];
                let lp1 = item.logps[1];
                if (lp0 - lp1) > raw_gap_lim || lp1.exp() < self.second_prob_th {
                    continue;
                }
                let c1 = self.rchars.get(item.ids[1] - 1).copied().unwrap_or('\0');
                if is_labial_pair(c0, c1) && item.p1 >= 0.55 {
                    continue;
                }
                if !c1.is_ascii() && !is_protected_num_sec(c1) && self.c2i.contains_key(&c1) {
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
                    let lp0_ctc = item.logps[0];
                    let c0_sc = lp0_ctc * inv_t + self.alpha * (v_c0 - lse);
                    let mut best_sc = c0_sc;
                    let mut best_ch = c0_ch;
                    let mut best_v = v_c0;
                    for (&ci, &lp_ctc) in item.ids.iter().zip(item.logps.iter()) {
                        if (lp0_ctc - lp_ctc) > raw_gap_lim {
                            continue;
                        }
                        if let Some(&ch) = self.rchars.get(ci - 1) {
                            if ch.is_ascii() || is_protected_num_sec(ch) {
                                continue;
                            }
                            if let Some(&lm_id) = self.c2i.get(&ch) {
                                let vv = v[lm_id];
                                let sc = lp_ctc * inv_t + self.alpha * (vv - lse);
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


#[inline]
fn is_labial_diacritic(c: char) -> bool {
    matches!(
        c,
        'バ' | 'ビ' | 'ブ' | 'ベ' | 'ボ'
            | 'パ' | 'ピ' | 'プ' | 'ペ' | 'ポ'
            | 'ば' | 'び' | 'ぶ' | 'べ' | 'ぼ'
            | 'ぱ' | 'ぴ' | 'ぷ' | 'ぺ' | 'ぽ'
    )
}

#[inline]
fn is_labial_pair(a: char, b: char) -> bool {
    matches!(
        (a, b),
        ('バ', 'パ') | ('パ', 'バ')
            | ('ビ', 'ピ') | ('ピ', 'ビ')
            | ('ブ', 'プ') | ('プ', 'ブ')
            | ('ベ', 'ペ') | ('ペ', 'ベ')
            | ('ボ', 'ポ') | ('ポ', 'ボ')
            | ('ば', 'ぱ') | ('ぱ', 'ば')
            | ('び', 'ぴ') | ('ぴ', 'び')
            | ('ぶ', 'ぷ') | ('ぷ', 'ぶ')
            | ('べ', 'ぺ') | ('ぺ', 'べ')
            | ('ぼ', 'ぽ') | ('ぽ', 'ぼ')
    )
}

fn is_protected_num_sec(c: char) -> bool {
    c.is_ascii_digit() || ('①'..='⑳').contains(&c)
}

fn is_safe_punct_sec(c: char) -> bool {
    ":/()・,.- 、。，．「」『』【】（）［］・：；〜~".contains(c)
}

fn is_comp_ext_sec(c: char) -> bool {
    "㈱㈲㈳㈴㈵㈶㈹㈻㈼㈽㍾㍽㍼㍻㋿⑴⑵⑶⑷⑸⑹⑺⑻⑼⑽⑾⑿錢鐵“”《》〈〉『』〔〕±×÷§¶".contains(c)
}

pub fn want_fp32_second(
    txt: &str,
    cf: f32,
    mc: f32,
    skip_th: f32,
    raw_main: Option<(&[usize], &[f32])>,
) -> bool {
    if txt.is_empty() {
        return mc < skip_th;
    }
    if txt.contains('□') {
        return true;
    }
    let chs: Vec<char> = txt.chars().collect();
    let n_ch = chs.len();
    if cf >= 0.88
        && mc >= 0.55
        && chs
            .iter()
            .all(|&c| c.is_ascii_digit() || "¥￥$,.-+/%() ".contains(c))
    {
        return false;
    }
    if (txt.is_ascii() && n_ch >= 16)
        || (n_ch >= 24 && chs.iter().filter(|c| c.is_ascii()).count() * 100 >= 88 * n_ch)
    {
        return cf < 0.88 || mc < 0.70;
    }
    let base_th = if n_ch <= 18 || cf < 0.94 { 0.85 } else { 0.78 };
    let eff_th = skip_th.max(base_th);
    let has_labial = chs.iter().copied().any(is_labial_diacritic);
    let has_upper = chs.iter().any(|c| c.is_ascii_uppercase());
    let has_mix_upper = n_ch <= 36 && chs.iter().any(|c| !c.is_ascii()) && has_upper;
    let ps_opt = raw_main.and_then(|(ids, prs)| decoded_char_probs(ids, prs, n_ch));
    if cf < 0.88 {
        return true;
    }
    if mc < eff_th {
        let only_safe_low = ps_opt.as_ref().is_some_and(|ps| {
            cf >= 0.91
                && chs.iter().filter(|&&c| c == '(').count() == chs.iter().filter(|&&c| c == ')').count()
                && chs.iter().filter(|&&c| c == '【').count() == chs.iter().filter(|&&c| c == '】').count()
                && chs.iter().filter(|&&c| c == '「').count() == chs.iter().filter(|&&c| c == '」').count()
                && chs
                    .iter()
                    .zip(ps.iter())
                    .all(|(&c, &p)| p >= eff_th || is_safe_punct_sec(c) || (is_protected_num_sec(c) && p >= 0.55))
        });
        if !only_safe_low {
            return true;
        }
    }
    if mc >= 0.995 {
        return false;
    }
    if has_labial {
        let Some(ref ps) = ps_opt else {
            return true;
        };
        if chs
            .iter()
            .zip(ps.iter())
            .any(|(&c, &p)| is_labial_diacritic(c) && p < 0.72)
        {
            return true;
        }
    }
    if has_mix_upper {
        let Some(ref ps) = ps_opt else {
            return true;
        };
        if mc < 0.965 {
            return true;
        }
        for (idx, &c) in chs.iter().enumerate() {
            if c.is_ascii_uppercase() {
                let p_here = ps[idx];
                let p_left = if idx > 0 { ps[idx - 1] } else { 1.0 };
                let p_right = if idx + 1 < ps.len() { ps[idx + 1] } else { 1.0 };
                if p_here.min(p_left).min(p_right) < 0.988 {
                    return true;
                }
            }
        }
    }
    false
}

fn is_single_i_insertion(shorter: &[char], longer: &[char]) -> bool {
    if longer.len() != shorter.len() + 1 {
        return false;
    }
    let mut i = 0usize;
    while i < shorter.len() && (shorter[i] == longer[i] || is_labial_pair(shorter[i], longer[i])) {
        i += 1;
    }
    if i >= longer.len() || longer[i] != 'I' {
        return false;
    }
    for k in i..shorter.len() {
        if !(shorter[k] == longer[k + 1] || is_labial_pair(shorter[k], longer[k + 1])) {
            return false;
        }
    }
    let left_up = i > 0 && longer[i - 1].is_ascii_uppercase();
    let right_up = (i + 1 < longer.len()) && longer[i + 1].is_ascii_uppercase();
    left_up || right_up
}

pub(crate) fn decoded_char_probs(raw_ids: &[usize], raw_probs: &[f32], n_chars: usize) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity(n_chars);
    let mut prev = 0usize;
    let mut cur_p = 0.0f32;
    for (&cid, &pr) in raw_ids.iter().zip(raw_probs.iter()) {
        if cid > 0 {
            if cid != prev {
                if prev > 0 {
                    out.push(cur_p);
                }
                cur_p = pr;
            } else if pr > cur_p {
                cur_p = pr;
            }
        } else {
            if prev > 0 {
                out.push(cur_p);
            }
            cur_p = 0.0;
        }
        prev = cid;
    }
    if prev > 0 {
        out.push(cur_p);
    }
    if out.len() == n_chars { Some(out) } else { None }
}

fn collect_matching_blocks(a: &[char], b: &[char], alo: usize, ahi: usize, blo: usize, bhi: usize, out: &mut Vec<(usize, usize, usize)>) {
    let mut best_i = alo;
    let mut best_j = blo;
    let mut best_len = 0usize;
    for i in alo..ahi {
        for j in blo..bhi {
            if a[i] == b[j] {
                let mut k = 1usize;
                while i + k < ahi && j + k < bhi && a[i + k] == b[j + k] {
                    k += 1;
                }
                if k > best_len {
                    best_i = i;
                    best_j = j;
                    best_len = k;
                }
            }
        }
    }
    if best_len > 0 {
        if alo < best_i && blo < best_j {
            collect_matching_blocks(a, b, alo, best_i, blo, best_j, out);
        }
        out.push((best_i, best_j, best_len));
        if best_i + best_len < ahi && best_j + best_len < bhi {
            collect_matching_blocks(a, b, best_i + best_len, ahi, best_j + best_len, bhi, out);
        }
    }
}

fn seq_opcodes(a: &[char], b: &[char]) -> Vec<(bool, usize, usize, usize, usize)> {
    let mut blocks = Vec::new();
    collect_matching_blocks(a, b, 0, a.len(), 0, b.len(), &mut blocks);
    blocks.push((a.len(), b.len(), 0));
    let mut ops = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    for (ai, bj, sz) in blocks {
        if i < ai || j < bj {
            ops.push((false, i, ai, j, bj));
        }
        if sz > 0 {
            ops.push((true, ai, ai + sz, bj, bj + sz));
        }
        i = ai + sz;
        j = bj + sz;
    }
    ops
}

pub fn arbitrate_fp32_second(
    rd_txt: &str,
    cf_main: f32,
    mc_main: f32,
    raw_main: Option<(&[usize], &[f32])>,
    sec_txt: &str,
    cf_sec: f32,
    mc_sec: f32,
    raw_sec: Option<(&[usize], &[f32])>,
) -> Option<(String, f32, f32, bool)> {
    if sec_txt.is_empty() || sec_txt == rd_txt {
        return None;
    }
    if sec_txt.contains('□') && !rd_txt.contains('□') {
        return None;
    }
    let c_main: Vec<char> = rd_txt.chars().collect();
    let c_sec: Vec<char> = sec_txt.chars().collect();
    let ps_m_opt = raw_main.and_then(|(ids, prs)| decoded_char_probs(ids, prs, c_main.len()));
    let ps_s_opt = raw_sec.and_then(|(ids, prs)| decoded_char_probs(ids, prs, c_sec.len()));

    if is_single_i_insertion(&c_main, &c_sec) && cf_sec >= 0.90 && cf_sec >= cf_main - 0.028 {
        return Some((sec_txt.to_string(), cf_sec, mc_sec, true));
    }

    if cf_main < 0.84 && cf_sec >= 0.90 && cf_sec >= cf_main + 0.07 && c_sec.len().abs_diff(c_main.len()) <= 2 {
        if c_sec.len() == c_main.len() {
            if let Some(ref ps_m) = ps_m_opt {
                let clobbers_num = c_main
                    .iter()
                    .zip(c_sec.iter())
                    .enumerate()
                    .any(|(i, (&a, &b))| a != b && (is_protected_num_sec(a) || is_protected_num_sec(b)) && ps_m[i] >= 0.55);
                if !clobbers_num {
                    return Some((sec_txt.to_string(), cf_sec, mc_sec, true));
                }
            }
        } else if !c_main.iter().copied().any(is_protected_num_sec) {
            return Some((sec_txt.to_string(), cf_sec, mc_sec, true));
        }
    }

    let (Some(ps_m), Some(ps_s)) = (ps_m_opt, ps_s_opt) else {
        if c_sec.len() == c_main.len() {
            let diff_idx: Vec<(usize, char, char)> = c_main
                .iter()
                .copied()
                .zip(c_sec.iter().copied())
                .enumerate()
                .filter_map(|(idx, (a, b))| if a != b { Some((idx, a, b)) } else { None })
                .collect();
            if diff_idx.len() == 1 && mc_main < 0.84 && cf_sec >= 0.92 && cf_sec >= cf_main + 0.025 && mc_sec >= mc_main + 0.15 {
                let (_, a_ch, b_ch) = diff_idx[0];
                if !(is_protected_num_sec(a_ch) || is_protected_num_sec(b_ch)) || mc_main < 0.55 {
                    return Some((sec_txt.to_string(), cf_sec, mc_sec, true));
                }
            }
        }
        return None;
    };

    let ops = seq_opcodes(&c_main, &c_sec);
    let eq_chars: usize = ops.iter().filter(|o| o.0).map(|o| o.2 - o.1).sum();
    let max_len = c_main.len().max(c_sec.len()).max(1);
    if max_len >= 4 && (eq_chars as f32) / (max_len as f32) < 0.62 {
        return None;
    }
    if max_len < 4 && cf_sec < 0.94 {
        return None;
    }

    let mut out_chars: Vec<char> = Vec::with_capacity(max_len);
    let mut out_probs: Vec<f32> = Vec::with_capacity(max_len);
    let mut changed = false;

    for (is_eq, i1, i2, j1, j2) in ops {
        if is_eq {
            out_chars.extend_from_slice(&c_main[i1..i2]);
            out_probs.extend_from_slice(&ps_m[i1..i2]);
            continue;
        }
        let a_sp = &c_main[i1..i2];
        let b_sp = &c_sec[j1..j2];
        let la = i2 - i1;
        let lb = j2 - j1;
        let mut take_sec = false;

        if !b_sp.contains(&'□') && la.max(lb) <= 4 && la.abs_diff(lb) <= 1 {
            let has_num = a_sp.iter().copied().any(is_protected_num_sec) || b_sp.iter().copied().any(is_protected_num_sec);
            let m_min = if la > 0 {
                ps_m[i1..i2].iter().copied().fold(1.0f32, f32::min)
            } else {
                let lo = i1.saturating_sub(1);
                let hi = (i1 + 1).min(ps_m.len());
                if lo < hi {
                    ps_m[lo..hi].iter().copied().fold(1.0f32, f32::min)
                } else {
                    mc_main
                }
            };
            let m_mean = if la > 0 { ps_m[i1..i2].iter().sum::<f32>() / (la as f32) } else { m_min };
            let s_min = if lb > 0 { ps_s[j1..j2].iter().copied().fold(1.0f32, f32::min) } else { 1.0 };
            let s_mean = if lb > 0 { ps_s[j1..j2].iter().sum::<f32>() / (lb as f32) } else { 0.0 };

            if la > 0 && lb == 0 {
                if la == 1 && !has_num && m_min < 0.42 && cf_sec >= cf_main + 0.02 {
                    take_sec = true;
                }
            } else if la == 0 && lb == 1 {
                if !has_num && s_min >= 0.94 && cf_sec >= cf_main + 0.02 && (m_min < 0.86 || i1 == 0) {
                    take_sec = true;
                }
            } else if la > 0 && lb > 0 {
                if a_sp.contains(&'□') {
                    if s_min >= 0.80 {
                        take_sec = true;
                    }
                } else if !has_num && b_sp.iter().copied().any(is_comp_ext_sec) {
                    if m_min < 0.94 && s_min >= 0.84 {
                        take_sec = true;
                    }
                } else if has_num {
                    if m_min < 0.55 && s_min >= 0.93 && s_min >= m_min + 0.20 {
                        take_sec = true;
                    }
                } else if la == lb && a_sp.iter().copied().zip(b_sp.iter().copied()).all(|(x, y)| is_labial_pair(x, y)) {
                    if m_min < 0.65 && s_min >= 0.95 && s_min >= m_min + 0.20 {
                        take_sec = true;
                    }
                } else if (m_min < 0.85 && s_min >= 0.91 && s_min >= m_min + 0.08)
                    || (la == 2 && lb == 2 && m_min < 0.97 && s_min >= 0.985 && s_mean >= m_mean + 0.015 && cf_sec >= cf_main + 0.025)
                {
                    take_sec = true;
                }
            }
        }

        if take_sec {
            out_chars.extend_from_slice(b_sp);
            out_probs.extend_from_slice(&ps_s[j1..j2]);
            changed = true;
        } else {
            out_chars.extend_from_slice(a_sp);
            out_probs.extend_from_slice(&ps_m[i1..i2]);
        }
    }

    if !changed || out_chars.is_empty() {
        return None;
    }
    let merged: String = out_chars.into_iter().collect();
    if merged == rd_txt {
        return None;
    }
    let new_cf = out_probs.iter().sum::<f32>() / (out_probs.len().max(1) as f32);
    let new_mc = out_probs.iter().copied().fold(1.0f32, f32::min);
    let used_full_sec = merged == sec_txt;
    Some((merged, new_cf, new_mc, used_full_sec))
}

#[allow(dead_code)]
pub fn accept_fp32_second(
    rd_txt: &str,
    cf_main: f32,
    mc_main: f32,
    sec_txt: &str,
    cf_sec: f32,
    mc_sec: f32,
    raw_main: Option<(&[usize], &[f32])>,
) -> bool {
    arbitrate_fp32_second(rd_txt, cf_main, mc_main, raw_main, sec_txt, cf_sec, mc_sec, None)
        .map_or(false, |(_, _, _, full)| full)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dark_box_crop(w: usize, h: usize, x0: usize, x1: usize) -> GrayImage {
        let mut g = GrayImage::new(w, h, 250);
        for y in 4..(h - 4) {
            for x in x0..x1.min(w) {
                g.data[y * w + x] = 20;
            }
        }
        g
    }

    #[test]
    fn test_line_checker_filter_rules() {
        assert!(!LineChecker::filter("■m", 0.43, 0.12, true, 0.9, 0.7, true));
        assert!(!LineChecker::filter("■", 0.45, 0.70, true, 0.9, 0.7, true));
        assert!(LineChecker::filter("■", 0.65, 0.80, true, 0.9, 0.7, true));
        assert!(!LineChecker::filter("ab", 0.25, 0.55, false, 0.9, 0.7, true));
        assert!(LineChecker::filter("高", 0.95, 0.99, false, 0.9, 0.7, true));
        assert!(LineChecker::filter("ab", 0.75, 0.30, false, 0.9, 0.7, false));
    }

    #[test]
    fn test_resolve_icon_line_is_hand_standalone_and_high_conf_protection() {
        // Standalone gear icon misclassified as is_hand=true and decoded as "※"
        let crop = make_dark_box_crop(44, 32, 8, 36);
        let icon_p = vec![0.95f32; 11];
        let raw_ids = vec![0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0];
        let raw_probs = vec![0.99, 0.99, 0.99, 0.99, 0.99, 0.80, 0.78, 0.99, 0.99, 0.99, 0.99];
        match resolve_icon_line("※", &raw_ids, &raw_probs, &crop, &icon_p, true, None) {
            IconResolveResult::IconOnly { p_icon } => assert!(p_icon >= 0.94),
            _ => panic!("Expected IconOnly for standalone icon even when is_hand=true"),
        }

        // High-confidence "恒" inside normal text line must NOT be overwritten to "■"
        let crop_txt = make_dark_box_crop(80, 32, 52, 76);
        let mut icon_txt = vec![0.1f32; 20];
        for v in &mut icon_txt[13..19] {
            *v = 0.95;
        }
        let raw_ids_t = vec![0, 1, 1, 0, 2, 2, 0, 3, 3, 0];
        let raw_probs_t = vec![0.99, 0.98, 0.97, 0.99, 0.99, 0.96, 0.99, 0.96, 0.95, 0.99];
        match resolve_icon_line("池田恒", &raw_ids_t, &raw_probs_t, &crop_txt, &icon_txt, false, None) {
            IconResolveResult::Line { text, has_unknown, .. } => {
                assert_eq!(text, "池田恒");
                assert!(!has_unknown);
            }
            _ => panic!("Expected high-conf 池田恒 to be preserved"),
        }

        // U3_trail_bell: trailing icon misdecoded as low-conf ASCII 'A' after CJK char -> replaced with ■
        let crop_u3 = make_dark_box_crop(100, 32, 74, 98);
        let mut icon_u3 = vec![0.05f32; 25];
        for v in &mut icon_u3[18..25] {
            *v = 0.99;
        }
        // 5 characters: '添', '付', '参', '照', 'A'
        let raw_ids_u3 = vec![0, 1, 1, 0, 2, 2, 0, 3, 3, 0, 4, 4, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut raw_probs_u3 = vec![0.99f32; 25];
        // Map last char directly over icon span using equal-length tokens
        let raw_ids_u3_eq = vec![0, 1, 1, 0, 2, 2, 0, 3, 3, 0, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 0, 0];
        let _ = raw_ids_u3;
        raw_probs_u3[20] = 0.397;
        raw_probs_u3[21] = 0.397;
        raw_probs_u3[22] = 0.397;
        match resolve_icon_line("添付参照A", &raw_ids_u3_eq, &raw_probs_u3, &crop_u3, &icon_u3, false, None) {
            IconResolveResult::Line { text, has_unknown, .. } => {
                assert_eq!(text, "添付参照■");
                assert!(has_unknown);
            }
            _ => panic!("Expected 添付参照A with low-conf A to become 添付参照■"),
        }

        // ASCII-flanked low-conf 'A' ("CTL-0A", "添付参照1A", "添付参照-A") must be preserved
        let raw_ids_fl = vec![0, 1, 1, 0, 2, 2, 0, 3, 3, 0, 4, 4, 0, 5, 5, 0, 0, 0, 0, 0, 6, 6, 6, 0, 0];
        let mut raw_probs_fl = vec![0.99f32; 25];
        raw_probs_fl[20] = 0.35;
        raw_probs_fl[21] = 0.35;
        raw_probs_fl[22] = 0.35;
        for flanked in ["添付参照1A", "添付参照-A", "CTL-0A"] {
            match resolve_icon_line(flanked, &raw_ids_fl, &raw_probs_fl, &crop_u3, &icon_u3, false, None) {
                IconResolveResult::Line { text, has_unknown, .. } => {
                    assert_eq!(text, flanked);
                    assert!(!has_unknown);
                }
                _ => panic!("Expected flanked {flanked} to be preserved"),
            }
        }

        // Standalone single low-conf non-digit 'A' (< 0.50, pk >= 0.96) -> IconOnly;
        // standalone high-conf 'A' (0.92) or low-conf digit '9' (0.30) -> preserved.
        let crop_s1 = make_dark_box_crop(40, 32, 8, 36);
        let icon_s1 = vec![0.98f32; 10];
        let raw_ids_s1 = vec![0, 0, 0, 1, 1, 1, 0, 0, 0, 0];
        let raw_probs_lo = vec![0.99, 0.99, 0.99, 0.38, 0.38, 0.38, 0.99, 0.99, 0.99, 0.99];
        match resolve_icon_line("A", &raw_ids_s1, &raw_probs_lo, &crop_s1, &icon_s1, false, None) {
            IconResolveResult::IconOnly { p_icon } => assert!(p_icon >= 0.96),
            _ => panic!("Expected standalone low-conf 'A' to become IconOnly"),
        }
        match resolve_icon_line("9", &raw_ids_s1, &raw_probs_lo, &crop_s1, &icon_s1, false, None) {
            IconResolveResult::Line { text, has_unknown, .. } => {
                assert_eq!(text, "9");
                assert!(!has_unknown);
            }
            _ => panic!("Expected standalone low-conf digit '9' to be preserved"),
        }
        let raw_probs_hi = vec![0.99, 0.99, 0.99, 0.92, 0.92, 0.92, 0.99, 0.99, 0.99, 0.99];
        match resolve_icon_line("A", &raw_ids_s1, &raw_probs_hi, &crop_s1, &icon_s1, false, None) {
            IconResolveResult::Line { text, has_unknown, .. } => {
                assert_eq!(text, "A");
                assert!(!has_unknown);
            }
            _ => panic!("Expected standalone high-conf 'A' to be preserved"),
        }
    }

    #[test]
    fn test_arbitrate_fp32_second_span_merge_and_num_protection() {
        // Multi-span degraded line: comp_clean fixes two uncertain spans while keeping main's high-conf span
        let main_txt = "適格護求書とはえを配齟する";
        let sec_txt = "適格請求書とはぇを記載する";
        // 13 chars -> 13 isolated token frames (9/13 = 0.69 >= 0.62 anchor agreement)
        let ids: Vec<usize> = vec![1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 12, 0, 13];
        let p_main: Vec<f32> = vec![
            0.99, 0.99, 0.99, 0.99, 0.62, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99,
            0.53, 0.99, 0.41, 0.99, 0.99, 0.99, 0.99,
        ];
        let p_sec: Vec<f32> = vec![
            0.99, 0.99, 0.99, 0.99, 0.97, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.61, 0.99, 0.99, 0.99,
            0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99,
        ];
        let arb = arbitrate_fp32_second(
            main_txt,
            0.85,
            0.41,
            Some((&ids, &p_main)),
            sec_txt,
            0.95,
            0.61,
            Some((&ids, &p_sec)),
        )
        .expect("expected localized span merge");
        assert_eq!(arb.0, "適格請求書とはえを記載する");
        assert!(!arb.3);

        // Protected circled number / digit with main prob >= 0.55 must NOT be overwritten
        let m_num = "⑩外部証憑";
        let s_num = "①外部証憑";
        let ids5: Vec<usize> = vec![1, 0, 2, 0, 3, 0, 4, 0, 5];
        let pm5: Vec<f32> = vec![0.68, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99];
        let ps5: Vec<f32> = vec![0.98, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99];
        assert!(arbitrate_fp32_second(m_num, 0.93, 0.68, Some((&ids5, &pm5)), s_num, 0.99, 0.98, Some((&ids5, &ps5))).is_none());
    }
}
