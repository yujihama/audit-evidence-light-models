use crate::imgproc::{
    adaptive_threshold_mean_inv, blur_box_f32, connected_components_8, copy_make_border_const,
    dilate_rect_bin, gaussian_blur_u8_sigma2, median_blur_u8, median_u8, morph_close_bin,
    morph_close_u8_rect, morph_open_bin, polar, project_color_crop_u8, quantile_f32,
    resize_area_u8, resize_bicubic_u8, resize_bilinear_u8, rot90_u8, GrayImage, RgbImage,
};
use crate::ort_api::Session;
use crate::reader::{tidy, CTCRescorer, CodeSpecialist, LineReader};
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

fn warp_affine_rot_u8(src: &GrayImage, deg: f32, border_val: u8) -> (GrayImage, [f32; 6]) {
    let w = src.w;
    let h = src.h;
    let cx = w as f64 / 2.0;
    let cy = h as f64 / 2.0;
    let rad = (deg as f64).to_radians();
    let alpha = rad.cos();
    let beta = rad.sin();
    let m02 = (1.0 - alpha) * cx - beta * cy;
    let m12 = beta * cx + (1.0 - alpha) * cy;
    let i00 = alpha;
    let i01 = -beta;
    let i02 = -(i00 * m02 + i01 * m12);
    let i10 = beta;
    let i11 = alpha;
    let i12 = -(i10 * m02 + i11 * m12);

    let mut dst = vec![border_val; w * h];
    let wf = w as i32;
    let hf = h as i32;
    let bv = border_val as f32;
    let sdata = &src.data;

    let sample = |x: i32, y: i32| -> f32 {
        if x >= 0 && x < wf && y >= 0 && y < hf {
            sdata[y as usize * w + x as usize] as f32
        } else {
            bv
        }
    };

    for dy in 0..h {
        let dyf = dy as f64;
        let row_off = dy * w;
        let bx = i01 * dyf + i02;
        let by = i11 * dyf + i12;
        for dx in 0..w {
            let dxf = dx as f64;
            let sx = (i00 * dxf + bx) as f32;
            let sy = (i10 * dxf + by) as f32;
            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            if x0 < -1 || x0 >= wf || y0 < -1 || y0 >= hf {
                continue;
            }
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let v00 = sample(x0, y0);
            let v10 = sample(x0 + 1, y0);
            let v01 = sample(x0, y0 + 1);
            let v11 = sample(x0 + 1, y0 + 1);
            let v0 = v00 + fx * (v10 - v00);
            let v1 = v01 + fx * (v11 - v01);
            dst[row_off + dx] = (v0 + fy * (v1 - v0)).round().clamp(0.0, 255.0) as u8;
        }
    }
    let mi = [i00 as f32, i01 as f32, i02 as f32, i10 as f32, i11 as f32, i12 as f32];
    (GrayImage { w, h, data: dst }, mi)
}

fn back_rect_affine(x0: f32, y0: f32, x1: f32, y1: f32, mi: &[f32; 6]) -> ([f32; 4], [[f32; 2]; 4]) {
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    let mut q = [[0.0f32; 2]; 4];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (k, &[px, py]) in corners.iter().enumerate() {
        let nx = mi[0] * px + mi[1] * py + mi[2];
        let ny = mi[3] * px + mi[4] * py + mi[5];
        q[k] = [nx, ny];
        min_x = min_x.min(nx);
        min_y = min_y.min(ny);
        max_x = max_x.max(nx);
        max_y = max_y.max(ny);
    }
    ([min_x, min_y, max_x, max_y], q)
}

fn dark_band_lines<F>(
    sm: &GrayImage,
    mh: usize,
    mw: usize,
    line_len: usize,
    p_at: &F,
) -> Option<(Vec<bool>, Vec<bool>, Vec<bool>)>
where
    F: Fn(usize, usize, usize) -> f32,
{
    let sw = sm.w;
    let sh = sm.h;
    let mut dark = vec![0u8; sw * sh];
    let mut dark_cnt = 0usize;
    for (i, &v) in sm.data.iter().enumerate() {
        if v < 108 {
            dark[i] = 255;
            dark_cnt += 1;
        }
    }
    if dark_cnt < line_len * 4 {
        return None;
    }
    let cl = morph_close_bin(&dark, sw, sh, 15, 3);
    let band = morph_open_bin(&cl, sw, sh, (2 * line_len).max(40), 5);
    let (nb, _, stb) = connected_components_8(&band, sw, sh);
    if nb <= 1 {
        return None;
    }
    let mut mask_interior = vec![false; sw * sh];
    let mut dh = vec![false; sw * sh];
    let mut dv = vec![false; sw * sh];
    let mut any_ok = false;
    for k in 1..nb {
        let [bx_i, by_i, bw_i, bh_i, _] = stb[k];
        let (bx, by, bw, bh) = (bx_i as usize, by_i as usize, bw_i as usize, bh_i as usize);
        if bw < (2 * line_len).max(48)
            || bh < 8
            || bh > (sh / 6).max(76)
            || (bw as f32) < 2.5 * bh as f32
        {
            continue;
        }
        let sub = sm.crop_rect(bx, by, bx + bw, by + bh);
        let n_sub = (sub.w * sub.h).max(1) as f32;
        let dark_r = sub.data.iter().filter(|&&v| v < 115).count() as f32 / n_sub;
        if dark_r < 0.62 || median_u8(&sub.data) >= 105.0 {
            continue;
        }
        let white_r = sub.data.iter().filter(|&&v| v >= 148).count() as f32 / n_sub;
        if !(0.015..=0.38).contains(&white_r) {
            continue;
        }
        let mx0 = (bx / 2).min(mw);
        let mx1 = ((bx + bw + 1) / 2).min(mw);
        let my0 = (by.saturating_sub(bh) / 2).min(mh);
        let my1 = ((by + 2 * bh + 1) / 2).min(mh);
        if mx1 <= mx0 || my1 <= my0 {
            continue;
        }
        let mut p0_max = 0.0f32;
        for rr in my0..my1 {
            for cc in mx0..mx1 {
                p0_max = p0_max.max(p_at(0, rr, cc));
            }
        }
        if p0_max < 0.25 {
            continue;
        }
        any_ok = true;
        if bh > 4 && bw > 4 {
            for yy in (by + 1)..(by + bh - 1) {
                for xx in (bx + 1)..(bx + bw - 1) {
                    mask_interior[yy * sw + xx] = true;
                }
            }
        }
        for yy in by..(by + 2).min(sh) {
            for xx in bx..(bx + bw).min(sw) {
                dh[yy * sw + xx] = true;
            }
        }
        for yy in (by + bh).saturating_sub(2)..(by + bh).min(sh) {
            for xx in bx..(bx + bw).min(sw) {
                dh[yy * sw + xx] = true;
            }
        }
        for yy in by..(by + bh).min(sh) {
            for xx in bx..(bx + 2).min(sw) {
                dv[yy * sw + xx] = true;
            }
            for xx in (bx + bw).saturating_sub(2)..(bx + bw).min(sw) {
                dv[yy * sw + xx] = true;
            }
        }
        if bh >= 8 {
            let sub_in = &sub.data[2 * sub.w..(bh - 2) * sub.w];
            let bg_med = median_u8(&sub.data);
            let div_thr = (bg_med + 34.0).max(98.0).min(145.0);
            let inv_in: Vec<u8> = sub_in.iter().map(|&v| if (v as f32) >= div_thr { 255 } else { 0 }).collect();
            let k_h = ((0.75 * (bh - 4).max(1) as f32) as usize).max(6);
            let v_white = morph_open_bin(&inv_in, sub.w, bh - 4, 1, k_h);
            let v_thick = morph_open_bin(&inv_in, sub.w, bh - 4, 5, k_h);
            for dx in 0..sub.w {
                let is_thin_v = (0..(bh - 4))
                    .any(|dy| v_white[dy * sub.w + dx] > 0 && v_thick[dy * sub.w + dx] == 0);
                if is_thin_v {
                    for dy in 0..bh {
                        dv[(by + dy) * sw + (bx + dx)] = true;
                    }
                }
            }
        } else {
            let inv_b: Vec<u8> = sub.data.iter().map(|&v| if v >= 145 { 255 } else { 0 }).collect();
            let vh_k = ((0.65 * bh as f32) as usize).max(6);
            let v_white = morph_open_bin(&inv_b, sub.w, sub.h, 1, vh_k);
            let v_thick = morph_open_bin(&inv_b, sub.w, sub.h, 5, vh_k);
            for dy in 0..sub.h {
                for dx in 0..sub.w {
                    if v_white[dy * sub.w + dx] > 0 && v_thick[dy * sub.w + dx] == 0 {
                        dv[(by + dy) * sw + (bx + dx)] = true;
                    }
                }
            }
        }
    }
    if any_ok {
        Some((mask_interior, dh, dv))
    } else {
        None
    }
}

/// Evaluates an interior column boundary inside a dark header band:
/// `Some(true)` = white vertical divider present (keep split),
/// `Some(false)` = unbroken dark band (merge across boundary),
/// `None` = not inside a dark band.
fn dark_banner_vdiv(
    dark_int: Option<&[bool]>,
    dv_band: Option<&[bool]>,
    small: &GrayImage,
    ya: usize,
    yb: usize,
    x_2x: usize,
    xl0: usize,
    xr1: usize,
) -> Option<bool> {
    let di = dark_int?;
    if yb <= ya {
        return None;
    }
    let sh = small.h;
    let sw = small.w;
    let y0 = ya.min(sh);
    let y1 = yb.min(sh);
    let x_l0 = xl0.min(sw);
    let x_m = x_2x.min(sw);
    let x_r1 = xr1.min(sw);
    if y1 <= y0 || x_m <= x_l0 || x_r1 <= x_m {
        return None;
    }
    let h_span = (y1 - y0) as f32;
    let lw = (x_m - x_l0) as f32;
    let rw = (x_r1 - x_m) as f32;
    let mut l_cnt = 0usize;
    let mut r_cnt = 0usize;
    for yy in y0..y1 {
        let row = yy * sw;
        for xx in x_l0..x_m {
            if di[row + xx] {
                l_cnt += 1;
            }
        }
        for xx in x_m..x_r1 {
            if di[row + xx] {
                r_cnt += 1;
            }
        }
    }
    if (l_cnt as f32 / (h_span * lw)) < 0.45 || (r_cnt as f32 / (h_span * rw)) < 0.45 {
        return None;
    }
    let mx0 = x_m.saturating_sub(4);
    let mx1 = (x_m + 5).min(sw);
    if let Some(dvb) = dv_band {
        let mut hit_rows = 0usize;
        for yy in y0..y1 {
            let row = yy * sw;
            if (mx0..mx1).any(|xx| dvb[row + xx]) {
                hit_rows += 1;
            }
        }
        if (hit_rows as f32 / h_span) >= 0.45 {
            return Some(true);
        }
    }
    let bx0 = (x_l0 + 2).min(sw);
    let bx1 = x_r1.saturating_sub(2);
    if bx1 > bx0 && mx1.saturating_sub(mx0) >= 3 {
        let mut bg_vals = Vec::with_capacity((y1 - y0) * (bx1 - bx0));
        for yy in y0..y1 {
            let row = yy * sw;
            bg_vals.extend_from_slice(&small.data[row + bx0..row + bx1]);
        }
        let bg_d = median_u8(&bg_vals);
        if bg_d < 115.0 {
            let thr = bg_d + 24.0;
            let w_st = mx1 - mx0;
            let mut max_col_white = 0.0f32;
            for col in 0..w_st {
                let xx = mx0 + col;
                let w_cnt = (y0..y1)
                    .filter(|&yy| (small.data[yy * sw + xx] as f32) >= thr)
                    .count();
                max_col_white = max_col_white.max(w_cnt as f32 / h_span);
            }
            let left_mean = (y0..y1)
                .map(|yy| small.data[yy * sw + mx0] as f32)
                .sum::<f32>()
                / h_span;
            let right_mean = (y0..y1)
                .map(|yy| small.data[yy * sw + (mx1 - 1)] as f32)
                .sum::<f32>()
                / h_span;
            if max_col_white >= 0.72 && left_mean.min(right_mean) < bg_d + 20.0 {
                return Some(true);
            }
        }
    }
    Some(false)
}

/// Checks whether a faint gray rule line or color-fill step boundary is physically present in `small`.
fn has_faint_rule_or_step(
    small: &GrayImage,
    axis: u8,
    coord_2x: usize,
    p_val: f32,
    solid_frac: f32,
    seg0: usize,
    seg1: usize,
) -> bool {
    if solid_frac < 0.45 || seg1 <= seg0 {
        return false;
    }
    let (l_seg, w_st, b0, strip) = if axis == 1 {
        let s0 = seg0.min(small.h);
        let s1 = seg1.min(small.h);
        let b0 = coord_2x.saturating_sub(6);
        let b1 = (coord_2x + 7).min(small.w);
        if s1 <= s0 || b1 <= b0 {
            return false;
        }
        let l_seg = s1 - s0;
        let w_st = b1 - b0;
        let mut st = Vec::with_capacity(l_seg * w_st);
        for r in s0..s1 {
            let row = r * small.w;
            for c in b0..b1 {
                st.push(small.data[row + c] as f32);
            }
        }
        (l_seg, w_st, b0, st)
    } else {
        let s0 = seg0.min(small.w);
        let s1 = seg1.min(small.w);
        let b0 = coord_2x.saturating_sub(6);
        let b1 = (coord_2x + 7).min(small.h);
        if s1 <= s0 || b1 <= b0 {
            return false;
        }
        let l_seg = s1 - s0;
        let w_st = b1 - b0;
        let mut st = Vec::with_capacity(l_seg * w_st);
        for c in s0..s1 {
            for r in b0..b1 {
                st.push(small.data[r * small.w + c] as f32);
            }
        }
        (l_seg, w_st, b0, st)
    };
    let ctr = coord_2x.saturating_sub(b0).min(w_st - 1);
    let in0 = ctr.saturating_sub(4);
    let in1 = (ctr + 5).min(w_st);
    let mut d_prof_hit = 0usize;
    for i in 0..l_seg {
        let row = &strip[i * w_st..(i + 1) * w_st];
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in &row[in0..in1] {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        if mx - mn >= 1.8 {
            d_prof_hit += 1;
        }
    }
    let lf = l_seg as f32;
    if solid_frac >= 0.75 && p_val >= 0.68 && (d_prof_hit as f32 / lf) >= 0.75 {
        return true;
    }
    if l_seg < 6 || w_st < 5 {
        return false;
    }
    let k0 = 2usize.max(ctr.saturating_sub(3));
    let k1 = (w_st - 2).min(ctr + 4);
    let mut prof = vec![0.0f32; l_seg];
    let mut l_sh = vec![0.0f32; l_seg];
    let mut r_sh = vec![0.0f32; l_seg];
    for k in k0..k1 {
        for i in 0..l_seg {
            let row = i * w_st;
            prof[i] = strip[row + k];
            l_sh[i] = strip[row + k - 2];
            r_sh[i] = strip[row + k + 2];
        }
        if quantile_f32(&prof, 0.90) - quantile_f32(&prof, 0.10) > 24.0 {
            continue;
        }
        let mut dip45 = 0usize;
        let mut dip25 = 0usize;
        let mut step12 = 0usize;
        let mut step14 = 0usize;
        for i in 0..l_seg {
            let dip = l_sh[i].min(r_sh[i]) - prof[i];
            let step = (l_sh[i] - r_sh[i]).abs();
            if dip >= 4.5 {
                dip45 += 1;
            }
            if dip >= 2.5 {
                dip25 += 1;
            }
            if step >= 12.0 {
                step12 += 1;
            }
            if step >= 14.0 {
                step14 += 1;
            }
        }
        if (dip45 as f32 / lf) >= 0.80 {
            return true;
        }
        if (step12 as f32 / lf) >= 0.80 && (dip25 as f32 / lf) >= 0.65 {
            return true;
        }
        if (step14 as f32 / lf) >= 0.85
            && (quantile_f32(&l_sh, 0.90) - quantile_f32(&l_sh, 0.10)) <= 20.0
            && (quantile_f32(&r_sh, 0.90) - quantile_f32(&r_sh, 0.10)) <= 20.0
        {
            return true;
        }
    }
    false
}

/// Checks whether a physical vertical divider (dark rule on light bg, or white divider on dark bg)
/// exists between adjacent header cells in `g_tab`.
fn has_phys_vrule(g_tab: &GrayImage, bx: f32, cy0: f32, cy1: f32, ly0: f32, ly1: f32) -> bool {
    let gh = g_tab.h;
    let gw = g_tab.w;
    if gh == 0 || gw == 0 {
        return false;
    }
    let mut ys0 = (cy0.round() as i32 + 3).max(0) as usize;
    let mut ys1 = (cy1.round() as i32 - 3).clamp(0, gh as i32) as usize;
    if ys1 < ys0 + 6 {
        ys0 = (ly0.round().max(0.0) as usize).min(gh);
        ys1 = (ly1.round().max(0.0) as usize).min(gh);
    }
    if ys1 < ys0 + 4 {
        return false;
    }
    let ix = bx.round() as i32;
    let sx0 = (ix - 3).max(0) as usize;
    let sx1 = (ix + 4).clamp(0, gw as i32) as usize;
    let cx0 = (ix - 14).max(0) as usize;
    let cx1 = (ix + 15).clamp(0, gw as i32) as usize;
    if sx1 <= sx0 || cx1 <= cx0 {
        return false;
    }
    let h_seg = (ys1 - ys0) as f32;
    let mut ctx_vals = Vec::with_capacity((ys1 - ys0) * (cx1 - cx0));
    for yy in ys0..ys1 {
        let row = yy * gw;
        ctx_vals.extend_from_slice(&g_tab.data[row + cx0..row + cx1]);
    }
    if ctx_vals.is_empty() {
        return false;
    }
    let bg_med = median_u8(&ctx_vals);
    if bg_med < 115.0 {
        let thr_w = (bg_med + 28.0).max(100.0).min(155.0);
        for xx in sx0..sx1 {
            let cnt = (ys0..ys1).filter(|&yy| (g_tab.data[yy * gw + xx] as f32) > thr_w).count();
            if (cnt as f32 / h_seg) >= 0.72 {
                return true;
            }
        }
        false
    } else {
        let thr_d = bg_med - 18.0;
        for xx in sx0..sx1 {
            let cnt = (ys0..ys1).filter(|&yy| (g_tab.data[yy * gw + xx] as f32) < thr_d).count();
            if (cnt as f32 / h_seg) >= 0.72 {
                return true;
            }
        }
        false
    }
}

fn resize_bilinear_f32_plane(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    if dw == 0 || dh == 0 || sw == 0 || sh == 0 {
        return vec![0.0; dw * dh];
    }
    let sx_scale = sw as f64 / dw as f64;
    let sy_scale = sh as f64 / dh as f64;
    let mut out = vec![0.0f32; dw * dh];
    for dy in 0..dh {
        let fy_c = ((dy as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy_c.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy_c - y0 as f64) as f32;
        for dx in 0..dw {
            let fx_c = ((dx as f64 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx_c.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx_c - x0 as f64) as f32;
            let v00 = src[y0 * sw + x0];
            let v10 = src[y0 * sw + x1];
            let v01 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let v0 = v00 + wx * (v10 - v00);
            let v1 = v01 + wx * (v11 - v01);
            out[dy * dw + dx] = v0 + wy * (v1 - v0);
        }
    }
    out
}

fn subtle_and_dashed_lines<F>(
    sm: &GrayImage,
    hl_base: &[bool],
    vl_base: &[bool],
    mh: usize,
    mw: usize,
    pmax: f32,
    line_len: usize,
    p_at: &F,
) -> (Vec<bool>, Vec<bool>)
where
    F: Fn(usize, usize, usize) -> f32,
{
    let sw = sm.w;
    let sh = sm.h;
    if pmax < 0.45 || sw < 18 || sh < 18 || mh == 0 || mw == 0 {
        return (hl_base.to_vec(), vl_base.to_vec());
    }
    let is_dual_wide = sw >= 1600 && (sw as f32) >= 1.65 * (sh as f32);
    if !is_dual_wide {
        let bg_h = median_blur_u8(sm, 9);
        let mut thin = vec![0u8; sw * sh];
        for i in 0..sw * sh {
            if bg_h.data[i].saturating_sub(sm.data[i]) >= 8 {
                thin[i] = 255;
            }
        }
        let l_sub = (3 * line_len).max(96);
        let v_char = morph_open_bin(&thin, sw, sh, 1, 5);
        let h_char = morph_open_bin(&thin, sw, sh, 5, 1);
        let thin_h: Vec<u8> = (0..sw * sh).map(|i| if thin[i] > 0 && v_char[i] == 0 { 255 } else { 0 }).collect();
        let thin_v: Vec<u8> = (0..sw * sh).map(|i| if thin[i] > 0 && h_char[i] == 0 { 255 } else { 0 }).collect();
        let cl_h = morph_close_bin(&thin_h, sw, sh, 7, 1);
        let cl_v = morph_close_bin(&thin_v, sw, sh, 1, 7);
        let open_h = morph_open_bin(&cl_h, sw, sh, l_sub, 1);
        let open_v = morph_open_bin(&cl_v, sw, sh, 1, l_sub);
        if !open_h.iter().any(|&v| v > 0) && !open_v.iter().any(|&v| v > 0) {
            return (hl_base.to_vec(), vl_base.to_vec());
        }
        let tf: Vec<f32> = thin.iter().map(|&v| if v > 0 { 1.0 } else { 0.0 }).collect();
        let fr_h = blur_box_f32(&tf, sw, sh, l_sub, 1);
        let fr_v = blur_box_f32(&tf, sw, sh, 1, l_sub);
        let mut cand_h = vec![false; sw * sh];
        let mut cand_v = vec![false; sw * sh];
        for y in 0..sh {
            let yn3 = (y + sh - 3) % sh;
            let yn5 = (y + sh - 5) % sh;
            let yp3 = (y + 3) % sh;
            let yp5 = (y + 5) % sh;
            for x in 0..sw {
                let idx = y * sw + x;
                if open_h[idx] > 0 {
                    let top_s = 0.5 * (fr_h[yn3 * sw + x] + fr_h[yn5 * sw + x]);
                    let bot_s = 0.5 * (fr_h[yp3 * sw + x] + fr_h[yp5 * sw + x]);
                    if top_s.max(bot_s) < 0.055 {
                        cand_h[idx] = true;
                    }
                }
                if open_v[idx] > 0 {
                    let lft_s = 0.5 * (fr_v[y * sw + (x + sw - 3) % sw] + fr_v[y * sw + (x + sw - 5) % sw]);
                    let rgt_s = 0.5 * (fr_v[y * sw + (x + 3) % sw] + fr_v[y * sw + (x + 5) % sw]);
                    if lft_s.max(rgt_s) < 0.055 {
                        cand_v[idx] = true;
                    }
                }
            }
        }
        if !cand_h.iter().any(|&v| v) && !cand_v.iter().any(|&v| v) {
            return (hl_base.to_vec(), vl_base.to_vec());
        }
        let mut p0_up = vec![0u8; sw * sh];
        for y in 0..sh {
            let mr = (y * mh / sh).min(mh.saturating_sub(1));
            for x in 0..sw {
                let mc = (x * mw / sw).min(mw.saturating_sub(1));
                if p_at(0, mr, mc) > 0.42 {
                    p0_up[y * sw + x] = 255;
                }
            }
        }
        let p0_dil = dilate_rect_bin(&p0_up, sw, sh, 15, 15);
        let mut forbid = vec![false; sw * sh];
        let base_u: Vec<u8> = (0..sw * sh).map(|i| if hl_base[i] || vl_base[i] { 255 } else { 0 }).collect();
        let lm_base = dilate_rect_bin(&base_u, sw, sh, 5, 5);
        let (nbc, _, stb) = connected_components_8(&lm_base, sw, sh);
        for kc in 1..nbc {
            let [bx_i, by_i, bwc_i, bhc_i, _] = stb[kc];
            let (bx, by, bwc, bhc) = (bx_i as usize, by_i as usize, bwc_i as usize, bhc_i as usize);
            if bwc >= 2 * line_len && bhc >= 28 {
                let nh_r = (by..by + bhc)
                    .filter(|&yy| (bx..bx + bwc).filter(|&xx| hl_base[yy * sw + xx]).count() as f32 / bwc as f32 >= 0.45)
                    .count();
                let nv_r = (bx..bx + bwc)
                    .filter(|&xx| (by..by + bhc).filter(|&yy| vl_base[yy * sw + xx]).count() as f32 / bhc as f32 >= 0.45)
                    .count();
                if nh_r >= 3 && nv_r >= 2 {
                    for yy in by..(by + bhc).min(sh) {
                        for xx in bx..(bx + bwc).min(sw) {
                            forbid[yy * sw + xx] = true;
                        }
                    }
                }
            }
        }
        let mut hl_out = hl_base.to_vec();
        let mut vl_out = vl_base.to_vec();
        for i in 0..sw * sh {
            if p0_dil[i] > 0 && !forbid[i] {
                if cand_h[i] {
                    hl_out[i] = true;
                }
                if cand_v[i] {
                    vl_out[i] = true;
                }
            }
        }
        return (hl_out, vl_out);
    }

    // Dual-resolution wide table: estimate background roughness on 4x4 grid to gate 4-level light-gray valley extractor
    let sm_f: Vec<f32> = sm.data.iter().map(|&v| v as f32).collect();
    let sm_b5 = blur_box_f32(&sm_f, sw, sh, 5, 5);
    let mut diffs_sub = Vec::with_capacity((sw / 4 + 1) * (sh / 4 + 1));
    for y in (0..sh).step_by(4) {
        for x in (0..sw).step_by(4) {
            let idx = y * sw + x;
            diffs_sub.push((sm.data[idx] as f32 - sm_b5[idx].round()).abs());
        }
    }
    diffs_sub.sort_by(|a, b| a.total_cmp(b));
    let bg_rough = if diffs_sub.is_empty() { 0.0 } else { diffs_sub[diffs_sub.len() / 2] };

    let mut p0_raw = vec![0u8; mw * mh];
    for r in 0..mh {
        for c in 0..mw {
            if p_at(0, r, c) > 0.24 {
                p0_raw[r * mw + c] = 255;
            }
        }
    }
    let p0_bin = morph_close_bin(&p0_raw, mw, mh, 17, 17);
    let (npc, lpc, stp) = connected_components_8(&p0_bin, mw, mh);
    let mut p0_keep = vec![0u8; mw * mh];
    let mut any_p0 = false;
    for kp in 1..npc {
        let [px_i, py_i, pw_i, ph_i, parea] = stp[kp];
        if parea < 32 {
            continue;
        }
        let (px, py, pw, ph) = (px_i as usize, py_i as usize, pw_i as usize, ph_i as usize);
        let mut comp_max = 0.0f32;
        let mut comp_sum = 0.0f64;
        let mut comp_n = 0usize;
        let mut box_sum = 0.0f64;
        for rr in py..(py + ph).min(mh) {
            for cc in px..(px + pw).min(mw) {
                let pv = p_at(0, rr, cc);
                box_sum += pv as f64;
                if lpc[rr * mw + cc] == kp as i32 {
                    comp_max = comp_max.max(pv);
                    comp_sum += pv as f64;
                    comp_n += 1;
                }
            }
        }
        let comp_mean = (comp_sum / comp_n.max(1) as f64) as f32;
        let box_mean = (box_sum / (pw * ph).max(1) as f64) as f32;
        if comp_max >= 0.55 && comp_mean >= 0.34 {
            any_p0 = true;
            if box_mean >= 0.30 {
                for rr in py..(py + ph).min(mh) {
                    for cc in px..(px + pw).min(mw) {
                        p0_keep[rr * mw + cc] = 255;
                    }
                }
            } else {
                for rr in py..(py + ph).min(mh) {
                    for cc in px..(px + pw).min(mw) {
                        if lpc[rr * mw + cc] == kp as i32 {
                            p0_keep[rr * mw + cc] = 255;
                        }
                    }
                }
            }
        }
    }
    if !any_p0 {
        return (hl_base.to_vec(), vl_base.to_vec());
    }

    let bg_h = median_blur_u8(sm, 9);
    let mut thin = vec![0u8; sw * sh];
    for i in 0..sw * sh {
        if bg_h.data[i].saturating_sub(sm.data[i]) >= 8 {
            thin[i] = 255;
        }
    }
    let l_sub = (3 * line_len).max(96);
    let v_char = morph_open_bin(&thin, sw, sh, 1, 5);
    let h_char = morph_open_bin(&thin, sw, sh, 5, 1);
    let thin_h: Vec<u8> = (0..sw * sh).map(|i| if thin[i] > 0 && v_char[i] == 0 { 255 } else { 0 }).collect();
    let thin_v: Vec<u8> = (0..sw * sh).map(|i| if thin[i] > 0 && h_char[i] == 0 { 255 } else { 0 }).collect();
    let cl_h = morph_close_bin(&thin_h, sw, sh, 7, 1);
    let cl_v = morph_close_bin(&thin_v, sw, sh, 1, 7);
    let open_h = morph_open_bin(&cl_h, sw, sh, l_sub, 1);
    let open_v = morph_open_bin(&cl_v, sw, sh, 1, l_sub);
    let mut cand_h = vec![false; sw * sh];
    let mut cand_v = vec![false; sw * sh];
    if open_h.iter().any(|&v| v > 0) {
        let tf_h: Vec<f32> = thin_h.iter().map(|&v| if v > 0 { 1.0 } else { 0.0 }).collect();
        let fr_h = blur_box_f32(&tf_h, sw, sh, l_sub, 1);
        for y in 0..sh {
            let yn3 = (y + sh - 3) % sh;
            let yn5 = (y + sh - 5) % sh;
            let yp3 = (y + 3) % sh;
            let yp5 = (y + 5) % sh;
            for x in 0..sw {
                let idx = y * sw + x;
                if open_h[idx] > 0 {
                    let top_s = 0.5 * (fr_h[yn3 * sw + x] + fr_h[yn5 * sw + x]);
                    let bot_s = 0.5 * (fr_h[yp3 * sw + x] + fr_h[yp5 * sw + x]);
                    if top_s.max(bot_s) < 0.060 {
                        cand_h[idx] = true;
                    }
                }
            }
        }
    }
    if open_v.iter().any(|&v| v > 0) {
        let tf_v: Vec<f32> = thin_v.iter().map(|&v| if v > 0 { 1.0 } else { 0.0 }).collect();
        let fr_v = blur_box_f32(&tf_v, sw, sh, 1, l_sub);
        for y in 0..sh {
            for x in 0..sw {
                let idx = y * sw + x;
                if open_v[idx] > 0 {
                    let lft_s = 0.5 * (fr_v[y * sw + (x + sw - 3) % sw] + fr_v[y * sw + (x + sw - 5) % sw]);
                    let rgt_s = 0.5 * (fr_v[y * sw + (x + 3) % sw] + fr_v[y * sw + (x + 5) % sw]);
                    if lft_s.max(rgt_s) < 0.060 {
                        cand_v[idx] = true;
                    }
                }
            }
        }
    }

    if bg_rough <= 3.0 {
        let dark_ink: Vec<f32> = sm.data.iter().map(|&v| if v < 168 { 1.0 } else { 0.0 }).collect();
        let mut h_hit = vec![0u8; sw * sh];
        let mut v_hit = vec![0u8; sw * sh];
        for y in 0..sh {
            let ym2 = (y + sh - 2) % sh;
            let ym3 = (y + sh - 3) % sh;
            let ym4 = (y + sh - 4) % sh;
            let yp2 = (y + 2) % sh;
            let yp3 = (y + 3) % sh;
            let yp4 = (y + 4) % sh;
            for x in 0..sw {
                let idx = y * sw + x;
                let sv = sm.data[idx] as i16;
                if sv >= 175 {
                    let bg_up = (sm.data[ym2 * sw + x].max(sm.data[ym3 * sw + x]).max(sm.data[ym4 * sw + x])) as i16;
                    let bg_dn = (sm.data[yp2 * sw + x].max(sm.data[yp3 * sw + x]).max(sm.data[yp4 * sw + x])) as i16;
                    let vh = bg_up.min(bg_dn) - sv;
                    if (4..=52).contains(&vh) {
                        h_hit[idx] = 255;
                    }
                    let xm2 = (x + sw - 2) % sw;
                    let xm3 = (x + sw - 3) % sw;
                    let xm4 = (x + sw - 4) % sw;
                    let xp2 = (x + 2) % sw;
                    let xp3 = (x + 3) % sw;
                    let xp4 = (x + 4) % sw;
                    let bg_lf = (sm.data[y * sw + xm2].max(sm.data[y * sw + xm3]).max(sm.data[y * sw + xm4])) as i16;
                    let bg_rt = (sm.data[y * sw + xp2].max(sm.data[y * sw + xp3]).max(sm.data[y * sw + xp4])) as i16;
                    let vv = bg_lf.min(bg_rt) - sv;
                    if (4..=52).contains(&vv) {
                        v_hit[idx] = 255;
                    }
                }
            }
        }
        let h_wide = morph_open_bin(&h_hit, sw, sh, 1, 4);
        let h_nar: Vec<u8> = (0..sw * sh).map(|i| if h_hit[i] > 0 && h_wide[i] == 0 { 255 } else { 0 }).collect();
        let cont_h_o = morph_open_bin(&morph_close_bin(&h_nar, sw, sh, 9, 1), sw, sh, l_sub, 1);
        if cont_h_o.iter().any(|&v| v > 0) {
            let dk_h = blur_box_f32(&dark_ink, sw, sh, l_sub, 1);
            for i in 0..sw * sh {
                if cont_h_o[i] > 0 && dk_h[i] < 0.06 {
                    cand_h[i] = true;
                }
            }
        }
        let v_wide = morph_open_bin(&v_hit, sw, sh, 5, 1);
        let v_nar: Vec<u8> = (0..sw * sh).map(|i| if v_hit[i] > 0 && v_wide[i] == 0 { 255 } else { 0 }).collect();
        let cont_v_o = morph_open_bin(&morph_close_bin(&v_nar, sw, sh, 1, 9), sw, sh, 1, l_sub);
        if cont_v_o.iter().any(|&v| v > 0) {
            let dk_v = blur_box_f32(&dark_ink, sw, sh, 1, l_sub);
            for i in 0..sw * sh {
                if cont_v_o[i] > 0 && dk_v[i] < 0.06 {
                    cand_v[i] = true;
                }
            }
        }
    }

    if !cand_h.iter().any(|&v| v) && !cand_v.iter().any(|&v| v) {
        return (hl_base.to_vec(), vl_base.to_vec());
    }
    let mut p0_up = vec![0u8; sw * sh];
    for y in 0..sh {
        let mr = (y / 2).min(mh.saturating_sub(1));
        for x in 0..sw {
            let mc = (x / 2).min(mw.saturating_sub(1));
            p0_up[y * sw + x] = p0_keep[mr * mw + mc];
        }
    }
    let p0_dil = dilate_rect_bin(&p0_up, sw, sh, 15, 15);
    let mut forbid_box = vec![false; sw * sh];
    if bg_rough > 3.0 {
        let base_u: Vec<u8> = (0..sw * sh).map(|i| if hl_base[i] || vl_base[i] { 255 } else { 0 }).collect();
        let lm_base = dilate_rect_bin(&base_u, sw, sh, 5, 5);
        let (nbc, _, stb) = connected_components_8(&lm_base, sw, sh);
        for kc in 1..nbc {
            let [bx_i, by_i, bwc_i, bhc_i, _] = stb[kc];
            let (bx, by, bwc, bhc) = (bx_i as usize, by_i as usize, bwc_i as usize, bhc_i as usize);
            if bwc >= 2 * line_len && bhc >= 28 {
                let nh_r = (by..by + bhc)
                    .filter(|&yy| (bx..bx + bwc).filter(|&xx| hl_base[yy * sw + xx]).count() as f32 / bwc as f32 >= 0.45)
                    .count();
                let nv_r = (bx..bx + bwc)
                    .filter(|&xx| (by..by + bhc).filter(|&yy| vl_base[yy * sw + xx]).count() as f32 / bhc as f32 >= 0.45)
                    .count();
                if nh_r >= 3 && nv_r >= 2 {
                    for yy in by..(by + bhc).min(sh) {
                        for xx in bx..(bx + bwc).min(sw) {
                            forbid_box[yy * sw + xx] = true;
                        }
                    }
                }
            }
        }
    }
    let hl_u: Vec<u8> = hl_base.iter().map(|&v| if v { 255 } else { 0 }).collect();
    let vl_u: Vec<u8> = vl_base.iter().map(|&v| if v { 255 } else { 0 }).collect();
    let forbid_h = dilate_rect_bin(&hl_u, sw, sh, 1, 9);
    let forbid_v = dilate_rect_bin(&vl_u, sw, sh, 9, 1);
    let mut hl_out = hl_base.to_vec();
    let mut vl_out = vl_base.to_vec();
    for i in 0..sw * sh {
        if p0_dil[i] > 0 && !forbid_box[i] {
            if cand_h[i] && forbid_h[i] == 0 {
                hl_out[i] = true;
            }
            if cand_v[i] && forbid_v[i] == 0 {
                vl_out[i] = true;
            }
        }
    }
    (hl_out, vl_out)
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
    pub max_skew: f32,
    pub line_cov: f32,
    pub min_lines: usize,
    pub agree: f32,
    pub grow_r: f32,
    pub keep_cov: f32,
    pub keep_sc: f32,
    pub split_cov: f32,
    pub photo_dark: f32,
    pub dark_abs: f32,
    pub part_tol: f32,
    pub noisy_tol: f32,
    pub part_noisy: f32,
    pub join_gap: i32,
    pub join_al: i32,
    pub join_reg: f32,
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
            max_skew: 4.0,
            line_cov: 0.6,
            min_lines: 2,
            agree: 0.6,
            grow_r: 0.7,
            keep_cov: 0.2,
            keep_sc: 0.8,
            split_cov: 0.25,
            photo_dark: 40.0,
            dark_abs: 90.0,
            part_tol: 6.0,
            noisy_tol: 2.0,
            part_noisy: 0.7,
            join_gap: 45,
            join_al: 8,
            join_reg: 0.6,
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

    fn estimate_skew(&self, g: &GrayImage, long_side: usize) -> (f32, Option<(GrayImage, Option<GrayImage>, bool)>) {
        let h = g.h;
        let w = g.w;
        let f = long_side as f32 / h.max(w).max(1) as f32;
        let sw = ((w as f32 * f) as usize).max(1);
        let sh = ((h as f32 * f) as usize).max(1);
        let sm = if f <= 1.0 {
            resize_area_u8(g, sw, sh)
        } else {
            resize_bicubic_u8(g, sw, sh)
        };

        let mut smin = 255u8;
        let mut smax = 0u8;
        for y in (0..sh).step_by(4) {
            for x in (0..sw).step_by(4) {
                let v = sm.data[y * sw + x];
                smin = smin.min(v);
                smax = smax.max(v);
            }
        }
        if (smax as i32 - smin as i32) < 15 {
            return (0.0, Some((sm.clone(), Some(sm), true)));
        }
        let nsm = if self.lines { Some(self.normalize(&sm)) } else { None };
        let b_src = nsm.as_ref().unwrap_or(&sm);
        let b = adaptive_threshold_mean_inv(b_src, 25, 15);
        let nz = b.iter().filter(|&&v| v > 0).count();
        if nz < 200 {
            return (0.0, Some((sm, nsm, true)));
        }

        let s_strips = (sw / 12).clamp(8, 48);
        let mut xs = Vec::with_capacity(s_strips + 1);
        for k in 0..=s_strips {
            xs.push((k * sw) / s_strips);
        }
        let mut xc = Vec::with_capacity(s_strips);
        for k in 0..s_strips {
            xc.push(0.5 * (xs[k] + xs[k + 1]) as f32 - 0.5 * sw as f32);
        }
        let pad = (0.5 * sw as f32 * self.max_skew.to_radians().sin()).ceil() as usize + 4;
        let pw = sh + 2 * pad;
        let mut pp = vec![0.0f32; s_strips * pw];
        for y in 0..sh {
            let row = &b[y * sw..(y + 1) * sw];
            for k in 0..s_strips {
                let mut cnt = 0u32;
                for &v in &row[xs[k]..xs[k + 1]] {
                    cnt += u32::from(v > 0);
                }
                pp[k * pw + pad + y] = cnt as f32;
            }
        }

        let mut v_buf = vec![0.0f32; sh];
        let mut score = |a_deg: f32| -> f32 {
            let sin_a = -a_deg.to_radians().sin();
            let dy0 = (sin_a * xc[0]).round() as isize;
            let off0 = (pad as isize - dy0) as usize;
            v_buf.copy_from_slice(&pp[off0..off0 + sh]);
            for k in 1..s_strips {
                let dy = (sin_a * xc[k]).round() as isize;
                let off = (pad as isize - dy) as usize;
                let src_s = &pp[k * pw + off..k * pw + off + sh];
                for i in 0..sh {
                    v_buf[i] += src_s[i];
                }
            }
            let mut acc = 0.0f32;
            for i in 0..(sh - 1) {
                let d = v_buf[i + 1] - v_buf[i];
                acc += d * d;
            }
            acc
        };

        let mut best_a = 0.0f32;
        let mut best_sc = f32::NEG_INFINITY;
        let n_coarse = ((2.0 * self.max_skew) / 0.2).round() as i32;
        for step in 0..=n_coarse {
            let a = -self.max_skew + 0.2 * step as f32;
            let sc = score(a);
            if sc > best_sc {
                best_sc = sc;
                best_a = a;
            }
        }
        let center = best_a;
        for step in -4..=4 {
            let a = center + 0.05 * step as f32;
            let sc = score(a);
            if sc > best_sc {
                best_sc = sc;
                best_a = a;
            }
        }
        (best_a, Some((sm, nsm, false)))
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

    fn dual_longs(&self, h: usize, w: usize, long_side: usize) -> (usize, usize) {
        let m_max = h.max(w);
        let m_min = h.min(w).max(1);
        if self.lines && m_max >= 1600 && (m_max as f32) >= 1.65 * (m_min as f32) {
            let target_l = ((1120.0f32 * m_max as f32 / m_min as f32).round() as usize).min(2880);
            let line_long = long_side.max(target_l).min(m_max);
            let net_long = long_side.min(1440);
            return (line_long, net_long);
        }
        (long_side, long_side)
    }

    pub fn find_tables_with_long(&self, g: &GrayImage, long_side: usize) -> Result<(Vec<RawTable>, TableInfoJson), String> {
        let (line_long, net_long) = self.dual_longs(g.h, g.w, long_side);
        let (angle, cache) = self.estimate_skew(g, line_long);
        if angle.abs() < 0.15 {
            let (tables, noisy) = self.find_tables_inner(g, cache, line_long, net_long)?;
            Ok((tables, TableInfoJson { skew: 0.0, noisy }))
        } else {
            let (warped, mi) = warp_affine_rot_u8(g, angle, 255);
            let (mut tables, noisy) = self.find_tables_inner(&warped, None, line_long, net_long)?;
            for t in &mut tables {
                let (bb, q) = back_rect_affine(t.box_rect[0], t.box_rect[1], t.box_rect[2], t.box_rect[3], &mi);
                t.box_rect = bb;
                t.quad = Some(q);
                for c in &mut t.cells {
                    let (cbb, cq) = back_rect_affine(c.x0, c.y0, c.x1, c.y1, &mi);
                    c.x0 = cbb[0];
                    c.y0 = cbb[1];
                    c.x1 = cbb[2];
                    c.y1 = cbb[3];
                    c.quad = Some(cq);
                }
            }
            let skew_r = (angle * 10.0).round() / 10.0;
            Ok((tables, TableInfoJson { skew: skew_r, noisy }))
        }
    }

    fn expand_h_ruled_box(
        &self,
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
        mw: usize,
        mh: usize,
        hl: &[bool],
        vl: &[bool],
        sw: usize,
        sh: usize,
    ) -> (usize, usize, usize, usize) {
        let _ = mw;
        let x0_s = (2 * x0).min(sw);
        let x1_s = (2 * (x0 + bw)).min(sw);
        if x1_s < x0_s + 2 * self.line_len {
            return (x0, y0, bw, bh);
        }
        let y0_s = (2 * y0).min(sh);
        let y1_s = (2 * (y0 + bh)).min(sh);
        if y1_s <= y0_s {
            return (x0, y0, bw, bh);
        }
        let rows_s = (y1_s - y0_s) as f32;
        let vmax = (x0_s..x1_s)
            .map(|xx| (y0_s..y1_s).filter(|&yy| vl[yy * sw + xx]).count() as f32 / rows_s)
            .fold(0.0f32, f32::max);
        if vmax >= 0.55 {
            return (x0, y0, bw, bh);
        }
        let cols_s = (x1_s - x0_s) as f32;
        let mut h_cov = vec![0.0f32; sh];
        for yy in 0..sh {
            let cnt = (x0_s..x1_s).filter(|&xx| hl[yy * sw + xx]).count();
            h_cov[yy] = cnt as f32 / cols_s;
        }
        let inside_hmax = h_cov[y0_s..y1_s].iter().copied().fold(0.0f32, f32::max);
        if inside_hmax < 0.55 {
            return (x0, y0, bw, bh);
        }
        let max_reach = ((0.38 * (y1_s - y0_s) as f32) as usize).max(36);
        let mut ny0_s = y0_s;
        let mut ny1_s = y1_s;
        for yy in y0_s.saturating_sub(max_reach)..y0_s {
            if h_cov[yy] >= 0.62 {
                ny0_s = yy;
                break;
            }
        }
        for yy in y1_s..(y1_s + max_reach).min(sh) {
            if h_cov[yy] >= 0.62 {
                ny1_s = yy + 1;
            }
        }
        let ny0 = ny0_s / 2;
        let ny1 = ((ny1_s + 1) / 2).min(mh);
        (x0, ny0, bw, bh.max(ny1.saturating_sub(ny0)))
    }

    fn snap_unruled_cols(
        &self,
        xs: &[usize],
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
        bin: &[bool],
        hl: &[bool],
        vl: &[bool],
        sw: usize,
        sh: usize,
    ) -> Vec<usize> {
        if xs.len() <= 2 {
            return xs.to_vec();
        }
        let x0_s = (2 * x0).min(sw);
        let y0_s = (2 * y0).min(sh);
        let x1_s = (2 * (x0 + bw)).min(sw);
        let y1_s = (2 * (y0 + bh)).min(sh);
        if x1_s < x0_s + 24 || y1_s < y0_s + 16 {
            return xs.to_vec();
        }
        let w_s = x1_s - x0_s;
        let h_s = y1_s - y0_s;
        let mut tb_u8 = vec![0u8; w_s * h_s];
        for dy in 0..h_s {
            let gy = y0_s + dy;
            for dx in 0..w_s {
                let gi = gy * sw + x0_s + dx;
                if bin[gi] && !hl[gi] && !vl[gi] {
                    tb_u8[dy * w_s + dx] = 255;
                }
            }
        }
        let tb_cl = morph_close_bin(&tb_u8, w_s, h_s, 7, 1);
        let mut col_occ = vec![0.0f32; w_s];
        for dx in 0..w_s {
            let cnt = (0..h_s).filter(|&dy| tb_cl[dy * w_s + dx] > 0).count();
            col_occ[dx] = cnt as f32 / h_s as f32;
        }
        let mut kept = vec![xs[0]];
        for &xv in &xs[1..xs.len() - 1] {
            let rel = (2 * xv).saturating_sub(x0_s);
            if rel <= 4 || rel + 4 >= w_s {
                continue;
            }
            let w_lo = rel.saturating_sub(12).max(2);
            let w_hi = (rel + 13).min(w_s - 2);
            if w_hi <= w_lo {
                continue;
            }
            let win = &col_occ[w_lo..w_hi];
            let wmin = win.iter().copied().fold(1.0f32, f32::min);
            if wmin > 0.08 {
                continue;
            }
            let thr_e = 0.03f32.max(wmin + 0.015);
            let emp: Vec<f32> = win
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| if v <= thr_e { Some(i as f32) } else { None })
                .collect();
            if emp.is_empty() {
                continue;
            }
            let med_e = crate::imgproc::median_f32(&emp).round() as usize;
            let best_rel = w_lo + med_e;
            let nx = ((x0_s + best_rel) as f32 / 2.0).round() as usize;
            if nx >= kept.last().unwrap() + 6 {
                kept.push(nx);
            }
        }
        let x_last = *xs.last().unwrap();
        if x_last >= kept.last().unwrap() + 6 {
            kept.push(x_last);
        } else {
            *kept.last_mut().unwrap() = x_last;
        }
        while kept.len() >= 3 {
            let r_last0 = (2 * kept[kept.len() - 2]).saturating_sub(x0_s) + 2;
            let r_last1 = ((2 * kept[kept.len() - 1]).saturating_sub(x0_s)).saturating_sub(2).min(w_s);
            if r_last1 > r_last0 {
                let mut sum_c = 0usize;
                for dy in 0..h_s {
                    for dx in r_last0..r_last1 {
                        if tb_cl[dy * w_s + dx] > 0 {
                            sum_c += 1;
                        }
                    }
                }
                if (sum_c as f32 / ((r_last1 - r_last0) * h_s) as f32) < 0.004 {
                    let pos_rm = kept.len() - 2;
                    kept.remove(pos_rm);
                    continue;
                }
            }
            break;
        }
        if h_s >= 48 {
            let mut extra_x = Vec::new();
            for idx_k in 0..(kept.len() - 1) {
                let ka = kept[idx_k];
                let kb = kept[idx_k + 1];
                if kb < ka + 84 {
                    continue;
                }
                let ra = ((2 * ka).saturating_sub(x0_s) + 14).min(w_s);
                let rb = ((2 * kb).saturating_sub(x0_s)).saturating_sub(14).min(w_s);
                if rb < ra + 36 {
                    continue;
                }
                let mut gi = ra;
                let mut prev_rel = (2 * ka).saturating_sub(x0_s);
                while gi < rb {
                    if col_occ[gi] > 0.015 {
                        gi += 1;
                        continue;
                    }
                    let mut gj = gi + 1;
                    while gj < rb && col_occ[gj] <= 0.015 {
                        gj += 1;
                    }
                    if gj - gi >= 12 {
                        let g_mid = (gi + gj) / 2;
                        let la = (prev_rel + 4).min(w_s);
                        let lb = g_mid.saturating_sub(4).max(la + 1).min(w_s);
                        let r_a = (g_mid + 4).min(w_s - 1);
                        let r_b = ((2 * kb).saturating_sub(x0_s)).saturating_sub(4).min(w_s);
                        if g_mid >= prev_rel + 36 && r_b > r_a {
                            let lft_rows = (0..h_s).filter(|&dy| (la..lb).any(|dx| tb_cl[dy * w_s + dx] > 0)).count();
                            let rgt_rows = (0..h_s).filter(|&dy| (r_a..r_b).any(|dx| tb_cl[dy * w_s + dx] > 0)).count();
                            let req = (0.16 * h_s as f32) as usize;
                            if lft_rows >= req && rgt_rows >= req {
                                extra_x.push(((x0_s + g_mid) as f32 / 2.0).round() as usize);
                                prev_rel = g_mid;
                            }
                        }
                    }
                    gi = gj;
                }
            }
            if !extra_x.is_empty() {
                kept.extend(extra_x);
                kept.sort_unstable();
                kept.dedup();
            }
        }
        if kept.len() >= 3 { kept } else { xs.to_vec() }
    }

    fn grow_box(
        &self,
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
        mw: usize,
        mh: usize,
        hl: &[bool],
        vl: &[bool],
        sw: usize,
        sh: usize,
    ) -> (usize, usize, usize, usize) {
        let x0_s = (2 * x0).min(sw);
        let y0_s = (2 * y0).min(sh);
        let x1_s = (2 * (x0 + bw)).min(sw);
        let y1_s = (2 * (y0 + bh)).min(sh);
        let mut out = [x0, y0, x0 + bw, y0 + bh];

        if x1_s > x0_s + 8 && y1_s > y0_s {
            let mut cnt = vec![0.0f32; sw];
            for x in 0..sw {
                let mut s = 0u32;
                for y in y0_s..y1_s {
                    s += u32::from(hl[y * sw + x]);
                }
                cnt[x] = s as f32;
            }
            let mut ref_s: Vec<f32> = cnt[x0_s..x1_s].to_vec();
            ref_s.sort_by(|a, b| a.total_cmp(b));
            let med = ref_s[ref_s.len() / 2];
            if med >= 2.0 {
                let thr = self.grow_r * med;
                let mut lo = x0_s;
                let mut hi = x1_s;
                while hi < sw && cnt[hi] >= thr {
                    hi += 1;
                }
                while lo > 0 && cnt[lo - 1] >= thr {
                    lo -= 1;
                }
                out[0] = out[0].min(lo / 2);
                out[2] = out[2].max(((hi + 1) / 2).min(mw));
            }
        }
        if y1_s > y0_s + 8 && x1_s > x0_s {
            let mut cnt = vec![0.0f32; sh];
            for y in 0..sh {
                let mut s = 0u32;
                for x in x0_s..x1_s {
                    s += u32::from(vl[y * sw + x]);
                }
                cnt[y] = s as f32;
            }
            let mut ref_s: Vec<f32> = cnt[y0_s..y1_s].to_vec();
            ref_s.sort_by(|a, b| a.total_cmp(b));
            let med = ref_s[ref_s.len() / 2];
            if med >= 2.0 {
                let thr = self.grow_r * med;
                let mut lo = y0_s;
                let mut hi = y1_s;
                while hi < sh && cnt[hi] >= thr {
                    hi += 1;
                }
                while lo > 0 && cnt[lo - 1] >= thr {
                    lo -= 1;
                }
                out[1] = out[1].min(lo / 2);
                out[3] = out[3].max(((hi + 1) / 2).min(mh));
            }
        }
        (out[0], out[1], out[2].saturating_sub(out[0]), out[3].saturating_sub(out[1]))
    }

    fn trim_box(&self, x0: usize, y0: usize, bw: usize, bh: usize, bin: &[bool], sw: usize, sh: usize) -> (usize, usize, usize, usize) {
        let x0_s = (2 * x0).min(sw);
        let y0_s = (2 * y0).min(sh);
        let x1_s = (2 * (x0 + bw)).min(sw);
        let y1_s = (2 * (y0 + bh)).min(sh);
        if x1_s <= x0_s || y1_s <= y0_s {
            return (x0, y0, bw, bh);
        }
        let mut c_first = None;
        let mut c_last = 0usize;
        let mut c_cnt = 0usize;
        for dx in 0..(x1_s - x0_s) {
            let s: usize = (y0_s..y1_s).filter(|&y| bin[y * sw + x0_s + dx]).count();
            if s > 2 {
                if c_first.is_none() {
                    c_first = Some(dx);
                }
                c_last = dx;
                c_cnt += 1;
            }
        }
        let mut r_first = None;
        let mut r_last = 0usize;
        let mut r_cnt = 0usize;
        for dy in 0..(y1_s - y0_s) {
            let s: usize = (x0_s..x1_s).filter(|&x| bin[(y0_s + dy) * sw + x]).count();
            if s > 2 {
                if r_first.is_none() {
                    r_first = Some(dy);
                }
                r_last = dy;
                r_cnt += 1;
            }
        }
        if c_cnt < 2 || r_cnt < 2 {
            return (x0, y0, bw, bh);
        }
        let nx0 = x0 + c_first.unwrap() / 2;
        let ny0 = y0 + r_first.unwrap() / 2;
        let nx1 = x0 + (c_last + 1) / 2;
        let ny1 = y0 + (r_last + 1) / 2;
        (nx0, ny0, nx1.saturating_sub(nx0), ny1.saturating_sub(ny0))
    }

    fn split_box(
        &self,
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
        depth: usize,
        bin: &[bool],
        hl: &[bool],
        vl: &[bool],
        sw: usize,
        sh: usize,
    ) -> Vec<(usize, usize, usize, usize)> {
        let x0_s = (2 * x0).min(sw);
        let y0_s = (2 * y0).min(sh);
        let x1_s = (2 * (x0 + bw)).min(sw);
        let y1_s = (2 * (y0 + bh)).min(sh);
        let ih = y1_s.saturating_sub(y0_s);
        let iw = x1_s.saturating_sub(x0_s);
        if depth >= 6 || ih < 12 || iw < 12 {
            return if depth == 0 {
                vec![(x0, y0, bw, bh)]
            } else {
                vec![self.trim_box(x0, y0, bw, bh, bin, sw, sh)]
            };
        }
        let mut best: Option<(usize, usize, usize)> = None;
        for axis in [1usize, 0usize] {
            let (n, l_len_ortho) = if axis == 1 { (iw, ih) } else { (ih, iw) };
            let thr_emp = (0.02 * l_len_ortho as f32).max(2.0);
            let mut emp = vec![false; n];
            let mut cov = vec![0.0f32; n];
            for k in 0..n {
                let (ink_cnt, lm_cnt) = if axis == 1 {
                    let x = x0_s + k;
                    let ic = (y0_s..y1_s).filter(|&y| bin[y * sw + x]).count();
                    let lc = (y0_s..y1_s).filter(|&y| vl[y * sw + x]).count();
                    (ic, lc)
                } else {
                    let y = y0_s + k;
                    let ic = (x0_s..x1_s).filter(|&x| bin[y * sw + x]).count();
                    let lc = (x0_s..x1_s).filter(|&x| hl[y * sw + x]).count();
                    (ic, lc)
                };
                emp[k] = (ink_cnt as f32) <= thr_emp;
                cov[k] = lm_cnt as f32 / l_len_ortho.max(1) as f32;
            }
            let max_cov = |a: isize, b: isize| -> f32 {
                let lo = a.max(0) as usize;
                let hi = (b.max(0) as usize).min(n);
                if lo >= hi {
                    0.0
                } else {
                    cov[lo..hi].iter().copied().fold(0.0f32, f32::max)
                }
            };
            let mut i = 0usize;
            while i < n {
                if !emp[i] {
                    i += 1;
                    continue;
                }
                let mut j = i;
                while j + 1 < n && emp[j + 1] {
                    j += 1;
                }
                if i > 3
                    && j + 4 < n
                    && j - i + 1 >= 2
                    && max_cov(i as isize - 6, i as isize) >= self.split_cov
                    && max_cov(j as isize + 1, j as isize + 7) >= self.split_cov
                {
                    if best.map_or(true, |b| j - i > b.2 - b.1) {
                        best = Some((axis, i, j));
                    }
                }
                i = j + 1;
            }
        }
        let Some((axis, i, j)) = best else {
            return if depth == 0 {
                vec![(x0, y0, bw, bh)]
            } else {
                vec![self.trim_box(x0, y0, bw, bh, bin, sw, sh)]
            };
        };
        let (a, b) = if axis == 1 {
            ((x0, y0, i / 2, bh), (x0 + (j + 1) / 2, y0, bw.saturating_sub((j + 1) / 2), bh))
        } else {
            ((x0, y0, bw, i / 2), (x0, y0 + (j + 1) / 2, bw, bh.saturating_sub((j + 1) / 2)))
        };
        let mut res = self.split_box(a.0, a.1, a.2, a.3, depth + 1, bin, hl, vl, sw, sh);
        res.extend(self.split_box(b.0, b.1, b.2, b.3, depth + 1, bin, hl, vl, sw, sh));
        res
    }

    fn by_lines<F>(
        &self,
        ps: &[usize],
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
        axis: usize,
        force: bool,
        dual_ratio: f32,
        hl_mask: &[bool],
        vl_mask: &[bool],
        sw: usize,
        sh: usize,
        mw: usize,
        mh: usize,
        p_at: &F,
    ) -> (Vec<usize>, bool)
    where
        F: Fn(usize, usize, usize) -> f32,
    {
        let x0_s = (2 * x0).min(sw);
        let y0_s = (2 * y0).min(sh);
        let x1_s = (2 * (x0 + bw)).min(sw);
        let y1_s = (2 * (y0 + bh)).min(sh);
        let n = if axis == 1 {
            x1_s.saturating_sub(x0_s)
        } else {
            y1_s.saturating_sub(y0_s)
        };
        let ortho = if axis == 1 {
            y1_s.saturating_sub(y0_s)
        } else {
            x1_s.saturating_sub(x0_s)
        };
        if n < 8 || ortho == 0 {
            return (ps.to_vec(), false);
        }
        let mut raw = vec![0.0f32; n];
        let mut cov = vec![0.0f32; n];
        if axis == 1 {
            for dx in 0..n {
                let c = (y0_s..y1_s).filter(|&y| vl_mask[y * sw + x0_s + dx]).count();
                raw[dx] = c as f32 / ortho as f32;
                let c_or = (y0_s..y1_s)
                    .filter(|&y| {
                        vl_mask[y * sw + x0_s + dx]
                            || (dx > 0 && vl_mask[y * sw + x0_s + dx - 1])
                            || (dx + 1 < n && vl_mask[y * sw + x0_s + dx + 1])
                    })
                    .count();
                cov[dx] = c_or as f32 / ortho as f32;
            }
        } else {
            for dy in 0..n {
                let y = y0_s + dy;
                let c = (x0_s..x1_s).filter(|&x| hl_mask[y * sw + x]).count();
                raw[dy] = c as f32 / ortho as f32;
                let c_or = (x0_s..x1_s)
                    .filter(|&x| {
                        hl_mask[y * sw + x]
                            || (dy > 0 && hl_mask[(y - 1) * sw + x])
                            || (dy + 1 < n && hl_mask[(y + 1) * sw + x])
                    })
                    .count();
                cov[dy] = c_or as f32 / ortho as f32;
            }
        }
        let mut on = vec![false; n];
        for i in 0..n {
            on[i] = cov[i] >= self.line_cov;
        }
        let a0 = if axis == 1 { x0 } else { y0 };
        let a1 = a0 + if axis == 1 { bw } else { bh };
        let mut ln: Vec<f32> = Vec::new();
        let mut i = 0usize;
        while i < n {
            if on[i] {
                let mut j = i;
                while j + 1 < n && on[j + 1] {
                    j += 1;
                }
                let mut w_sum = 0.0f32;
                let mut wx_sum = 0.0f32;
                for kk in i..=j {
                    w_sum += raw[kk];
                    wx_sum += kk as f32 * raw[kk];
                }
                let c_idx = if w_sum > 0.0 { wx_sum / w_sum } else { (i + j) as f32 / 2.0 };
                ln.push(c_idx / 2.0 + a0 as f32);
                i = j + 1;
            } else {
                i += 1;
            }
        }
        let inner: Vec<f32> = ln
            .iter()
            .copied()
            .filter(|&v| v > (a0 + 4) as f32 && v < (a1.saturating_sub(4)) as f32)
            .collect();
        let pin_cnt = ps
            .iter()
            .filter(|&&p| p > a0 + 4 && p + 4 < a1)
            .count();
        if !force && (inner.len() < self.min_lines || (inner.len() as f32) < self.agree * pin_cnt as f32) {
            return (ps.to_vec(), false);
        }
        let snap_tol = if dual_ratio > 1.1 {
            (4.0 * dual_ratio).round().max(3.0)
        } else {
            3.0f32
        };
        let near = |p: usize| -> f32 {
            let rel = 2 * (p as isize - a0 as isize);
            let lo = (rel - 6).max(0) as usize;
            let hi = ((rel + 7).max(0) as usize).min(n);
            if lo >= hi {
                0.0
            } else {
                cov[lo..hi].iter().copied().fold(0.0f32, f32::max)
            }
        };
        let full = |p: usize| -> f32 {
            if axis == 1 {
                let c_lo = p.saturating_sub(1);
                let c_hi = (p + 2).min(mw);
                let r_end = (y0 + bh).min(mh);
                if r_end <= y0 || c_hi <= c_lo {
                    return 0.0;
                }
                let s: f32 = (y0..r_end)
                    .map(|r| (c_lo..c_hi).map(|c| p_at(2, r, c)).fold(0.0f32, f32::max))
                    .sum();
                s / (r_end - y0) as f32
            } else {
                let r_lo = p.saturating_sub(1);
                let r_hi = (p + 2).min(mh);
                let c_end = (x0 + bw).min(mw);
                if c_end <= x0 || r_hi <= r_lo {
                    return 0.0;
                }
                let s: f32 = (x0..c_end)
                    .map(|c| (r_lo..r_hi).map(|r| p_at(1, r, c)).fold(0.0f32, f32::max))
                    .sum();
                s / (c_end - x0) as f32
            }
        };
        let mut keep: Vec<usize> = Vec::new();
        for &p in ps {
            let mut best_v: Option<f32> = None;
            for &v in &ln {
                if (p as f32 - v).abs() <= snap_tol {
                    if best_v.map_or(true, |bv| (p as f32 - v).abs() < (p as f32 - bv).abs()) {
                        best_v = Some(v);
                    }
                }
            }
            if let Some(vb) = best_v {
                let sv = if vb > (a0 + 4) as f32 && vb < (a1.saturating_sub(4)) as f32 {
                    vb.round() as usize
                } else {
                    p
                };
                if keep.iter().all(|&q| q.abs_diff(sv) > 3) {
                    keep.push(sv);
                }
            } else if !(p > a0 + 4 && p + 4 < a1)
                || near(p) >= self.keep_cov
                || (axis == 0 && full(p) >= self.keep_sc)
            {
                if keep.iter().all(|&q| q.abs_diff(p) > 3) {
                    keep.push(p);
                }
            }
        }
        for &v in &inner {
            let rv = v.round() as usize;
            if keep.iter().all(|&p| (p as f32 - v).abs() > snap_tol) {
                keep.push(rv);
            }
        }
        keep.sort_unstable();
        keep.dedup();
        (keep, true)
    }

    fn partial_lines<F>(
        &self,
        xs: &[usize],
        ys: &[usize],
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
        axis: usize,
        noisy: bool,
        hl_mask: &[bool],
        vl_mask: &[bool],
        sw: usize,
        sh: usize,
        mw: usize,
        mh: usize,
        p_at: &F,
    ) -> Vec<usize>
    where
        F: Fn(usize, usize, usize) -> f32,
    {
        let x0_s = (2 * x0).min(sw);
        let y0_s = (2 * y0).min(sh);
        let x1_s = (2 * (x0 + bw)).min(sw);
        let y1_s = (2 * (y0 + bh)).min(sh);
        let (len_along, n_pos) = if axis == 1 {
            (y1_s.saturating_sub(y0_s), x1_s.saturating_sub(x0_s))
        } else {
            (x1_s.saturating_sub(x0_s), y1_s.saturating_sub(y0_s))
        };
        let (ps, qs, a0, b0) = if axis == 1 {
            (xs, ys, x0, y0)
        } else {
            (ys, xs, y0, x0)
        };
        if len_along < self.line_len || n_pos < 8 {
            return ps.to_vec();
        }
        let sub_at = |along: usize, pos: usize| -> bool {
            if axis == 1 {
                vl_mask[(y0_s + along) * sw + x0_s + pos]
            } else {
                hl_mask[(y0_s + pos) * sw + x0_s + along]
            }
        };
        let mut cnt = vec![0usize; n_pos];
        for p in 0..n_pos {
            cnt[p] = (0..len_along).filter(|&t| sub_at(t, p)).count();
        }
        let mut anc: Vec<f32> = qs.iter().map(|&q| 2.0 * (q as f32 - b0 as f32)).collect();
        anc.sort_by(|a, b| a.total_cmp(b));
        let mut tol = self.part_tol;
        if anc.len() > 1 {
            let min_d = anc.windows(2).map(|w| w[1] - w[0]).fold(f32::INFINITY, f32::min);
            tol = tol.min(0.3 * min_d);
        }
        if noisy {
            tol = tol.min(self.noisy_tol);
        }
        let mut add: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while i < n_pos {
            if cnt[i] < self.line_len {
                i += 1;
                continue;
            }
            let mut j = i;
            while j + 1 < n_pos && cnt[j + 1] >= self.line_len {
                j += 1;
            }
            let pm = (i + j) as f32 / 4.0 + a0 as f32;
            let far_ps = ps.iter().all(|&p| (pm - p as f32).abs() > 3.0)
                && add.iter().all(|&p| (pm - p as f32).abs() > 3.0);
            if far_ps && pm > (a0 + 3) as f32 && pm < a0 as f32 + n_pos as f32 / 2.0 - 3.0 {
                let p_lo = i.saturating_sub(1);
                let p_hi = (j + 2).min(n_pos);
                let mut band = vec![0u8; len_along];
                for t in 0..len_along {
                    if (p_lo..p_hi).any(|p| sub_at(t, p)) {
                        band[t] = 255;
                    }
                }
                let closed = morph_close_bin(&band, 1, len_along, 1, 5);
                let mut t = 0usize;
                while t < len_along {
                    if closed[t] == 0 {
                        t += 1;
                        continue;
                    }
                    let mut u = t;
                    while u + 1 < len_along && closed[u + 1] > 0 {
                        u += 1;
                    }
                    let min_anc_t = anc.iter().map(|&a| (a - t as f32).abs()).fold(f32::INFINITY, f32::min);
                    let min_anc_u = anc.iter().map(|&a| (a - u as f32).abs()).fold(f32::INFINITY, f32::min);
                    if u - t + 1 >= self.line_len && min_anc_t <= tol && min_anc_u <= tol {
                        let q = pm.round() as usize;
                        let mut sc = 1.0f32;
                        if noisy {
                            if axis == 1 {
                                let r0 = b0 + t / 2;
                                let r1 = (b0 + u / 2 + 1).min(mh);
                                let c0 = q.saturating_sub(1);
                                let c1 = (q + 2).min(mw);
                                if r1 > r0 && c1 > c0 {
                                    let s: f32 = (r0..r1)
                                        .map(|r| (c0..c1).map(|c| p_at(2, r, c)).fold(0.0f32, f32::max))
                                        .sum();
                                    sc = s / (r1 - r0) as f32;
                                } else {
                                    sc = 0.0;
                                }
                            } else {
                                let c0 = b0 + t / 2;
                                let c1 = (b0 + u / 2 + 1).min(mw);
                                let r0 = q.saturating_sub(1);
                                let r1 = (q + 2).min(mh);
                                if c1 > c0 && r1 > r0 {
                                    let s: f32 = (c0..c1)
                                        .map(|c| (r0..r1).map(|r| p_at(1, r, c)).fold(0.0f32, f32::max))
                                        .sum();
                                    sc = s / (c1 - c0) as f32;
                                } else {
                                    sc = 0.0;
                                }
                            }
                        }
                        if !noisy || sc >= self.part_noisy {
                            add.push(q);
                            break;
                        }
                    }
                    t = u + 1;
                }
            }
            i = j + 1;
        }
        let mut out = ps.to_vec();
        out.extend(add);
        out.sort_unstable();
        out.dedup();
        out
    }

    fn find_tables_inner(
        &self,
        g: &GrayImage,
        cache: Option<(GrayImage, Option<GrayImage>, bool)>,
        line_long: usize,
        net_long: usize,
    ) -> Result<(Vec<RawTable>, bool), String> {
        if let Some((_, _, true)) = cache {
            return Ok((Vec::new(), false));
        }
        let h = g.h;
        let w = g.w;
        let dual_ratio = line_long as f32 / net_long.max(1) as f32;
        let f = line_long as f32 / h.max(w).max(1) as f32;
        let (small, cached_nsm) = match cache {
            Some((sm, nsm, _)) => (sm, nsm),
            None => {
                let sw = ((w as f32 * f) as usize).max(1);
                let sh = ((h as f32 * f) as usize).max(1);
                let sm = if f <= 1.0 {
                    resize_area_u8(g, sw, sh)
                } else {
                    resize_bicubic_u8(g, sw, sh)
                };
                (sm, None)
            }
        };
        let sw = small.w;
        let sh = small.h;
        let sm_net = if net_long != line_long {
            let fn_s = net_long as f32 / h.max(w).max(1) as f32;
            resize_area_u8(&small, ((w as f32 * fn_s) as usize).max(1), ((h as f32 * fn_s) as usize).max(1))
        } else {
            small.clone()
        };
        let swn = sm_net.w;
        let shn = sm_net.h;
        let hp = (shn + 31) / 32 * 32;
        let wp = (swn + 31) / 32 * 32;
        let mut x = vec![1.0f32; hp * wp];
        let inv255 = 1.0f32 / 255.0f32;
        for y in 0..shn {
            for col in 0..swn {
                x[y * wp + col] = sm_net.data[y * swn + col] as f32 * inv255;
            }
        }
        let pout = &self.sess.run_f32(&x, &[1, 1, hp as i64, wp as i64])?[0];
        let full_mh = pout.shape[2] as usize;
        let full_mw = pout.shape[3] as usize;
        let mhn = (shn + 1) / 2;
        let mwn = (swn + 1) / 2;
        let mh = (sh + 1) / 2;
        let mw = (sw + 1) / 2;
        let plane = full_mh * full_mw;

        let p_planes: Option<[Vec<f32>; 3]> = if (mhn, mwn) != (mh, mw) {
            let mut chs = [Vec::new(), Vec::new(), Vec::new()];
            for c in 0..3 {
                let mut src_c = vec![0.0f32; mhn * mwn];
                for rr in 0..mhn {
                    src_c[rr * mwn..(rr + 1) * mwn]
                        .copy_from_slice(&pout.data[c * plane + rr * full_mw..c * plane + rr * full_mw + mwn]);
                }
                chs[c] = resize_bilinear_f32_plane(&src_c, mwn, mhn, mw, mh);
            }
            Some(chs)
        } else {
            None
        };
        let p_at = |c: usize, r: usize, col: usize| -> f32 {
            if let Some(ref chs) = p_planes {
                chs[c][r * mw + col]
            } else {
                pout.data[c * plane + r * full_mw + col]
            }
        };
        let mut pmax = 0.0f32;
        let mut p0_gt05 = 0usize;
        for r in 0..mh {
            for col in 0..mw {
                let pv = p_at(0, r, col);
                pmax = pmax.max(pv);
                if pv > 0.5 {
                    p0_gt05 += 1;
                }
            }
        }

        let nsm = if self.lines {
            cached_nsm.unwrap_or_else(|| self.normalize(&small))
        } else {
            small.clone()
        };
        let b = adaptive_threshold_mean_inv(&nsm, 25, 12);
        let nz_b = b.iter().filter(|&&v| v > 0).count();
        if pmax < self.th_reg && (nz_b < 4 * self.line_len) {
            return Ok((Vec::new(), false));
        }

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
        let (hl, vl, dark_int_opt, dv_band_opt) = if noisy {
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
            let (hl_s, vl_s) = Self::soft_lines(&b, sw, sh, self.line_len);
            (hl_s, vl_s, None, None)
        } else {
            let dark_opt = dark_band_lines(&small, mh, mw, self.line_len, &p_at);
            let bf: Vec<f32> = b.iter().map(|&v| if v > 0 { 1.0 } else { 0.0 }).collect();
            let blk = blur_box_f32(&bf, sw, sh, 9, 9);
            let mut b_clean: Vec<u8> = b
                .iter()
                .zip(blk.iter())
                .map(|(&v, &d)| if d >= 0.65 { 0 } else { v })
                .collect();
            let mut dark_int_keep = None;
            let mut dv_band_keep = None;
            if let Some((dark_int, dh_b, dv_b)) = dark_opt {
                for i in 0..sw * sh {
                    if dark_int[i] {
                        b_clean[i] = 0;
                    }
                }
                let h_open = morph_open_bin(&b_clean, sw, sh, self.line_len, 1);
                let v_open = morph_open_bin(&b_clean, sw, sh, 1, self.line_len);
                let mut hl0: Vec<bool> = h_open.into_iter().map(|v| v > 0).collect();
                let mut vl0: Vec<bool> = v_open.into_iter().map(|v| v > 0).collect();
                for i in 0..sw * sh {
                    hl0[i] |= dh_b[i];
                    vl0[i] |= dv_b[i];
                }
                dark_int_keep = Some(dark_int);
                dv_band_keep = Some(dv_b);
                let (hl_s, vl_s) = subtle_and_dashed_lines(&small, &hl0, &vl0, mh, mw, pmax, self.line_len, &p_at);
                (hl_s, vl_s, dark_int_keep, dv_band_keep)
            } else {
                let h_open = morph_open_bin(&b_clean, sw, sh, self.line_len, 1);
                let v_open = morph_open_bin(&b_clean, sw, sh, 1, self.line_len);
                let hl0: Vec<bool> = h_open.into_iter().map(|v| v > 0).collect();
                let vl0: Vec<bool> = v_open.into_iter().map(|v| v > 0).collect();
                let (hl_s, vl_s) = subtle_and_dashed_lines(&small, &hl0, &vl0, mh, mw, pmax, self.line_len, &p_at);
                (hl_s, vl_s, dark_int_keep, dv_band_keep)
            }
        };

        // Full-page uniform graph-grid guard
        if pmax < 0.72 && (p0_gt05 as f32 / (mh * mw).max(1) as f32) < 0.05 {
            let h_ys = (0..sh)
                .filter(|&y| (0..sw).filter(|&x| hl[y * sw + x]).count() as f32 / sw.max(1) as f32 >= 0.55)
                .count();
            let v_xs = (0..sw)
                .filter(|&x| (0..sh).filter(|&y| vl[y * sw + x]).count() as f32 / sh.max(1) as f32 >= 0.55)
                .count();
            if h_ys >= 18 && v_xs >= 14 {
                return Ok((Vec::new(), false));
            }
        }

        // 1. Model region boxes
        let mut reg_boxes_raw: Vec<(usize, usize, usize, usize)> = Vec::new();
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
                let mut bx = (x0 as usize, y0 as usize, bw as usize, bh as usize);
                if self.lines {
                    bx = self.grow_box(bx.0, bx.1, bx.2, bx.3, mw, mh, &hl, &vl, sw, sh);
                    for sbx in self.split_box(bx.0, bx.1, bx.2, bx.3, 0, &bin, &hl, &vl, sw, sh) {
                        reg_boxes_raw.push(self.expand_h_ruled_box(
                            sbx.0, sbx.1, sbx.2, sbx.3, mw, mh, &hl, &vl, sw, sh,
                        ));
                    }
                } else {
                    reg_boxes_raw.push(bx);
                }
            }
        }

        // 2. Connected ruled components
        let hl_cnt = hl.iter().filter(|&&v| v).count();
        let vl_cnt = vl.iter().filter(|&&v| v).count();
        let mut comp_boxes: Vec<(usize, usize, usize, usize, i32)> = Vec::new();
        let mut lab_c: Vec<i32> = Vec::new();
        if self.lines && hl_cnt >= 2 * self.line_len && vl_cnt >= 2 * self.line_len {
            let mut line_union = vec![0u8; sw * sh];
            for i in 0..sw * sh {
                if hl[i] || vl[i] {
                    line_union[i] = 255;
                }
            }
            let lm = dilate_rect_bin(&line_union, sw, sh, 3, 3);
            let (_, mut lab, mut st) = connected_components_8(&lm, sw, sh);
            let mut kc = 1usize;
            while kc < st.len() {
                let [xc, yc, wc, hc, _] = st[kc];
                if wc >= 2 * self.line_len as i32 && hc >= 4 * self.line_len as i32 {
                    let mx0 = (xc.max(0) as usize / 2).min(mw);
                    let my0 = (yc.max(0) as usize / 2).min(mh);
                    let mx1 = (((xc + wc + 1).max(0) as usize) / 2).min(mw);
                    let my1 = (((yc + hc + 1).max(0) as usize) / 2).min(mh);
                    let bh_m = my1.saturating_sub(my0);
                    if bh_m >= 28 && mx1 > mx0 {
                        let mut low = vec![false; bh_m];
                        for dy in 0..bh_m {
                            let mut rmax = 0.0f32;
                            for col in mx0..mx1 {
                                let pv = p_at(0, my0 + dy, col);
                                if pv > rmax {
                                    rmax = pv;
                                }
                            }
                            low[dy] = rmax < 0.25;
                        }
                        let mut best_cut: Option<(usize, usize)> = None;
                        let mut ii = 0usize;
                        while ii < bh_m {
                            if !low[ii] {
                                ii += 1;
                                continue;
                            }
                            let mut jj = ii;
                            while jj + 1 < bh_m && low[jj + 1] {
                                jj += 1;
                            }
                            if ii >= 12 && bh_m - (jj + 1) >= 12 && (jj - ii + 1) >= 4 {
                                if best_cut.map_or(true, |(ba, bb)| (jj + 1 - ii) > (bb - ba)) {
                                    best_cut = Some((ii, jj + 1));
                                }
                            }
                            ii = jj + 1;
                        }
                        if let Some((ca, cb_)) = best_cut {
                            let cy_top = (2 * (my0 + ca)).min(sh);
                            let cy_bot = (2 * (my0 + cb_)).min(sh);
                            let x_st = xc.max(0) as usize;
                            let x_en = ((xc + wc).max(0) as usize).min(sw);
                            let y_st = yc.max(0) as usize;
                            let y_en = ((yc + hc).max(0) as usize).min(sh);
                            for yy in cy_top..cy_bot.min(y_en) {
                                for xx in x_st..x_en {
                                    if lab[yy * sw + xx] == kc as i32 {
                                        lab[yy * sw + xx] = 0;
                                    }
                                }
                            }
                            let new_id = st.len() as i32;
                            let (mut bx0, mut by0, mut bx1, mut by1, mut b_area) = (sw, sh, 0usize, 0usize, 0i32);
                            for yy in cy_bot..y_en {
                                for xx in x_st..x_en {
                                    if lab[yy * sw + xx] == kc as i32 {
                                        lab[yy * sw + xx] = new_id;
                                        bx0 = bx0.min(xx);
                                        by0 = by0.min(yy);
                                        bx1 = bx1.max(xx + 1);
                                        by1 = by1.max(yy + 1);
                                        b_area += 1;
                                    }
                                }
                            }
                            if b_area > 0 {
                                st.push([bx0 as i32, by0 as i32, (bx1 - bx0) as i32, (by1 - by0) as i32, b_area]);
                            }
                            let (mut tx0, mut ty0, mut tx1, mut ty1, mut t_area) = (sw, sh, 0usize, 0usize, 0i32);
                            for yy in y_st..cy_top.min(y_en) {
                                for xx in x_st..x_en {
                                    if lab[yy * sw + xx] == kc as i32 {
                                        tx0 = tx0.min(xx);
                                        ty0 = ty0.min(yy);
                                        tx1 = tx1.max(xx + 1);
                                        ty1 = ty1.max(yy + 1);
                                        t_area += 1;
                                    }
                                }
                            }
                            if t_area > 0 {
                                st[kc] = [tx0 as i32, ty0 as i32, (tx1 - tx0) as i32, (ty1 - ty0) as i32, t_area];
                                continue;
                            }
                        }
                    }
                }
                kc += 1;
            }
            let nc = st.len();
            let mut dead: HashSet<usize> = HashSet::new();

            let merge_comp = |a: usize, b_id: usize, st: &mut Vec<[i32; 5]>, lab: &mut [i32], dead: &mut HashSet<usize>| {
                let [xa, ya, wa, ha, _] = st[a];
                let [xb, yb, wb, hb, _] = st[b_id];
                for yy in (yb.max(0) as usize)..((yb + hb).max(0) as usize).min(sh) {
                    let base = yy * sw;
                    for xx in (xb.max(0) as usize)..((xb + wb).max(0) as usize).min(sw) {
                        if lab[base + xx] == b_id as i32 {
                            lab[base + xx] = a as i32;
                        }
                    }
                }
                let x0_ = xa.min(xb);
                let y0_ = ya.min(yb);
                let x1_ = (xa + wa).max(xb + wb);
                let y1_ = (ya + ha).max(yb + hb);
                st[a][0] = x0_;
                st[a][1] = y0_;
                st[a][2] = x1_ - x0_;
                st[a][3] = y1_ - y0_;
                dead.insert(b_id);
            };

            if self.join_gap > 0 {
                let al_eff = self.join_al.max(((self.join_al as f32 * sh as f32) / 720.0).round() as i32);
                let gap_eff = self.join_gap.max(((self.join_gap as f32 * sh as f32) / 720.0).round() as i32);
                let band_h_cap = (sh as i32 / 16).max(44);
                let band_gap_cap = (sh as i32 / 90).max(10);
                let mut cs: Vec<usize> = (1..nc)
                    .filter(|&i| st[i][2] >= 2 * self.line_len as i32 && st[i][3] >= 8)
                    .collect();
                cs.sort_by_key(|&i| st[i][1]);
                let mut done = false;
                while !done {
                    done = true;
                    for ii in 0..cs.len() {
                        for jj in 0..cs.len() {
                            let a = cs[ii];
                            let b_id = cs[jj];
                            if a == b_id || dead.contains(&a) || dead.contains(&b_id) {
                                continue;
                            }
                            let [xa, ya, wa, ha, _] = st[a];
                            let [xb, yb, wb, hb, _] = st[b_id];
                            let gap = yb - (ya + ha);
                            if !(-6..=gap_eff).contains(&gap)
                                || (xa - xb).abs() > al_eff
                                || ((xa + wa) - (xb + wb)).abs() > al_eff
                            {
                                continue;
                            }
                            let is_band_hdr = dual_ratio > 1.1 && ha.min(hb) <= band_h_cap && gap <= band_gap_cap;
                            if !is_band_hdr && gap > 3 {
                                let ya_end = (ya + ha).clamp(0, sh as i32) as usize;
                                let ya_st = ya_end.saturating_sub(5);
                                let xa_u = xa.max(0) as usize;
                                let xa_e = ((xa + wa).max(0) as usize).min(sw);
                                let bot_cl = if xa_e > xa_u && ya_end > ya_st {
                                    (xa_u..xa_e).filter(|&xx| (ya_st..ya_end).any(|yy| hl[yy * sw + xx])).count() as f32
                                        / (xa_e - xa_u) as f32
                                        >= 0.7
                                } else {
                                    false
                                };
                                let yb_st = yb.clamp(0, sh as i32) as usize;
                                let yb_end = (yb_st + 5).min(sh);
                                let xb_u = xb.max(0) as usize;
                                let xb_e = ((xb + wb).max(0) as usize).min(sw);
                                let top_cl = if xb_e > xb_u && yb_end > yb_st {
                                    (xb_u..xb_e).filter(|&xx| (yb_st..yb_end).any(|yy| hl[yy * sw + xx])).count() as f32
                                        / (xb_e - xb_u) as f32
                                        >= 0.7
                                } else {
                                    false
                                };
                                if bot_cl && top_cl {
                                    continue;
                                }
                            }
                            if gap > 2 {
                                let r0 = ((ya + ha).max(0) as usize / 2).min(mh);
                                let r1 = ((yb.max(0) as usize / 2).max(r0 + 1)).min(mh);
                                let c0 = (xa.max(xb).max(0) as usize / 2).min(mw);
                                let c1 = ((xa + wa).min(xb + wb).max(0) as usize / 2).min(mw);
                                if r1 > r0 && c1 > c0 {
                                    let mut s = 0.0f32;
                                    for rr in r0..r1 {
                                        for cc in c0..c1 {
                                            s += p_at(0, rr, cc);
                                        }
                                    }
                                    if (s / ((r1 - r0) * (c1 - c0)) as f32) < self.join_reg {
                                        continue;
                                    }
                                }
                            }
                            merge_comp(a, b_id, &mut st, &mut lab, &mut dead);
                            done = false;
                        }
                    }
                }

                let mut cs_h: Vec<usize> = (1..nc)
                    .filter(|&i| !dead.contains(&i) && st[i][3] >= 3 * self.line_len as i32 && st[i][2] >= 8)
                    .collect();
                cs_h.sort_by_key(|&i| st[i][0]);
                let mut done_h = false;
                while !done_h {
                    done_h = true;
                    for ii in 0..cs_h.len() {
                        for jj in 0..cs_h.len() {
                            let a = cs_h[ii];
                            let b_id = cs_h[jj];
                            if a == b_id || dead.contains(&a) || dead.contains(&b_id) {
                                continue;
                            }
                            let [xa, ya, wa, ha, _] = st[a];
                            let [xb, yb, _wb, hb, _] = st[b_id];
                            let gap = xb - (xa + wa);
                            if xb < xa
                                || gap > self.join_gap
                                || (ya - yb).abs() > self.join_al
                                || ((ya + ha) - (yb + hb)).abs() > self.join_al
                            {
                                continue;
                            }
                            // Protect side-by-side separate tables (e.g. A3 spread) when both inner vertical borders are closed
                            if gap > 3 {
                                let xa_e = (xa + wa).clamp(0, sw as i32) as usize;
                                let xa_s = xa_e.saturating_sub(5);
                                let ya_u = ya.max(0) as usize;
                                let ya_e = ((ya + ha).max(0) as usize).min(sh);
                                let r_cl = if ya_e > ya_u && xa_e > xa_s {
                                    (ya_u..ya_e).filter(|&yy| (xa_s..xa_e).any(|xx| vl[yy * sw + xx])).count() as f32
                                        / (ya_e - ya_u) as f32
                                        >= 0.7
                                } else {
                                    false
                                };
                                let xb_s = xb.clamp(0, sw as i32) as usize;
                                let xb_e = (xb_s + 5).min(sw);
                                let yb_u = yb.max(0) as usize;
                                let yb_e = ((yb + hb).max(0) as usize).min(sh);
                                let l_cl = if yb_e > yb_u && xb_e > xb_s {
                                    (yb_u..yb_e).filter(|&yy| (xb_s..xb_e).any(|xx| vl[yy * sw + xx])).count() as f32
                                        / (yb_e - yb_u) as f32
                                        >= 0.7
                                } else {
                                    false
                                };
                                if r_cl && l_cl {
                                    continue;
                                }
                            }
                            if gap >= 0 {
                                let gx0 = ((xa + wa).max(0) as usize / 2).min(mw);
                                let gx1 = ((xb.max(0) as usize / 2).max(gx0 + 1)).min(mw);
                                let gy0 = (ya.max(yb).max(0) as usize / 2).min(mh);
                                let gy1 = (((ya + ha).min(yb + hb).max(0) as usize / 2).max(gy0 + 1)).min(mh);
                                if gx1 > gx0 && gy1 > gy0 {
                                    let mut p1s = 0.0f32;
                                    let mut p0s = 0.0f32;
                                    for rr in gy0..gy1 {
                                        for cc in gx0..gx1 {
                                            p1s += p_at(1, rr, cc);
                                            p0s += p_at(0, rr, cc);
                                        }
                                    }
                                    let denom = ((gy1 - gy0) * (gx1 - gx0)) as f32;
                                    if p1s / denom < 0.18 && gap > 2 && (p0s / denom) < self.join_reg {
                                        continue;
                                    }
                                }
                            }
                            merge_comp(a, b_id, &mut st, &mut lab, &mut dead);
                            done_h = false;
                        }
                    }
                }
            }

            let big_cs: Vec<usize> = if dual_ratio > 1.1 {
                (1..nc)
                    .filter(|&i| !dead.contains(&i) && st[i][2] >= 2 * self.line_len as i32 && st[i][3] >= self.line_len as i32)
                    .collect()
            } else {
                Vec::new()
            };
            for &a in &big_cs {
                if dead.contains(&a) {
                    continue;
                }
                let [xa, ya, wa, ha, _] = st[a];
                for b_id in 1..nc {
                    if b_id == a || dead.contains(&b_id) {
                        continue;
                    }
                    let [xb, yb, wb, hb, _] = st[b_id];
                    if (wb as i64) * (hb as i64) > (wa as i64) * (ha as i64) {
                        continue;
                    }
                    let iw = ((xa + wa + 4).min(xb + wb) - (xa - 4).max(xb)).max(0) as i64;
                    let ih = ((ya + ha + 4).min(yb + hb) - (ya - 4).max(yb)).max(0) as i64;
                    if (iw * ih) as f64 >= 0.85 * ((wb as i64 * hb as i64).max(1) as f64) {
                        merge_comp(a, b_id, &mut st, &mut lab, &mut dead);
                    }
                }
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
            for i in 1..nc {
                if dead.contains(&i) {
                    continue;
                }
                let [cx, cy, cw, ch, _] = st[i];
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
                        if lab[idx] == i as i32 && hl[idx] {
                            rsum += 1;
                        }
                    }
                    row_hits[y] = rsum as f32 >= 0.5 * cw as f32;
                }
                for x_ in 0..cw {
                    let mut csum = 0usize;
                    for y in 0..ch {
                        let idx = (cy + y) * sw + cx + x_;
                        if lab[idx] == i as i32 && vl[idx] {
                            csum += 1;
                        }
                    }
                    col_hits[x_] = csum as f32 >= 0.5 * ch as f32;
                }
                let nh = count_runs(&row_hits);
                let nv = count_runs(&col_hits);
                if nh < 2 || nv < 2 || nh + nv < 5 {
                    continue;
                }
                let x0 = cx / 2;
                let y0 = cy / 2;
                let x1 = ((cx + cw + 1) / 2).min(mw);
                let y1 = ((cy + ch + 1) / 2).min(mh);
                comp_boxes.push((x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0), i as i32));
            }
            lab_c = lab;
        }

        let mut all_cands: Vec<(usize, usize, usize, usize, i32)> = Vec::new();
        for bx in reg_boxes_raw {
            if !comp_boxes.is_empty() {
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
                if cov >= 0.2 {
                    continue;
                }
            }
            all_cands.push((bx.0, bx.1, bx.2, bx.3, 0));
        }
        all_cands.extend(comp_boxes);

        let k_scale = 2.0 / f;
        let mut out = Vec::new();
        let mut hl_sub_mask = vec![false; sw * sh];
        let mut vl_sub_mask = vec![false; sw * sh];

        for (x0, y0, bw, bh, cid) in all_cands {
            if bw < 8 || bh < 6 {
                continue;
            }
            if self.photo_dark > 0.0 {
                let xa = (2 * x0).min(sw);
                let ya = (2 * y0).min(sh);
                let xb = (2 * (x0 + bw)).min(sw);
                let yb = (2 * (y0 + bh)).min(sh);
                if xb > xa && yb > ya {
                    let r_ = 12usize;
                    let q75_rect = |ry0: usize, ry1: usize, rx0: usize, rx1: usize| -> Option<f32> {
                        if ry1 <= ry0 || rx1 <= rx0 || (ry1 - ry0) * (rx1 - rx0) < 40 {
                            return None;
                        }
                        let mut vals = Vec::with_capacity((ry1 - ry0) * (rx1 - rx0));
                        for yy in ry0..ry1 {
                            for xx in rx0..rx1 {
                                vals.push(small.data[yy * sw + xx] as f32);
                            }
                        }
                        Some(quantile_f32(&vals, 0.75))
                    };
                    let pairs = [
                        (q75_rect(ya.saturating_sub(r_), ya.saturating_sub(2), xa, xb), q75_rect((ya + 3).min(sh), (ya + 3 + r_).min(sh), xa, xb)),
                        (q75_rect((yb + 2).min(sh), (yb + r_).min(sh), xa, xb), q75_rect(yb.saturating_sub(3 + r_), yb.saturating_sub(3), xa, xb)),
                        (q75_rect(ya, yb, xa.saturating_sub(r_), xa.saturating_sub(2)), q75_rect(ya, yb, (xa + 3).min(sw), (xa + 3 + r_).min(sw))),
                        (q75_rect(ya, yb, (xb + 2).min(sw), (xb + r_).min(sw)), q75_rect(ya, yb, xb.saturating_sub(3 + r_), xb.saturating_sub(3))),
                    ];
                    let valid_pairs: Vec<(f32, f32)> = pairs.into_iter().filter_map(|(a, b_)| Some((a?, b_?))).collect();
                    let dark_cnt = valid_pairs.iter().filter(|&&(o, n_)| n_ < o - self.photo_dark).count();
                    let mut inner_u8 = Vec::with_capacity((yb - ya) * (xb - xa));
                    for yy in ya..yb {
                        inner_u8.extend_from_slice(&small.data[yy * sw + xa..yy * sw + xb]);
                    }
                    let med_val = median_u8(&inner_u8);
                    if (valid_pairs.len() >= 3 && dark_cnt >= 3)
                        || (!valid_pairs.is_empty() && valid_pairs.len() < 3 && dark_cnt == valid_pairs.len())
                        || med_val < self.dark_abs
                    {
                        continue;
                    }
                }
            }

            let (hl_ref, vl_ref): (&[bool], &[bool]) = if cid > 0 && !lab_c.is_empty() {
                for idx in 0..sw * sh {
                    let m = lab_c[idx] == cid;
                    hl_sub_mask[idx] = hl[idx] && m;
                    vl_sub_mask[idx] = vl[idx] && m;
                }
                (&hl_sub_mask, &vl_sub_mask)
            } else {
                (&hl, &vl)
            };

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

            let mut ruled_cols = false;
            if self.lines {
                let force = cid > 0;
                let (xs_l, rc_flag) = self.by_lines(&xs, x0, y0, bw, bh, 1, force, dual_ratio, hl_ref, vl_ref, sw, sh, mw, mh, &p_at);
                xs = xs_l;
                ruled_cols = rc_flag;
                ys = self.by_lines(&ys, x0, y0, bw, bh, 0, force, dual_ratio, hl_ref, vl_ref, sw, sh, mw, mh, &p_at).0;
            }

            let eg = if cid > 0 { 10 } else { 4 };
            let er = if cid > 0 && noisy { 8 } else { 4 };
            if ys.is_empty() || ys[0].saturating_sub(y0) > er {
                ys.insert(0, y0);
            }
            if (y0 + bh).saturating_sub(1) > *ys.last().unwrap() + er {
                ys.push(y0 + bh - 1);
            }
            if ys.len() >= 3 && ys[1] - ys[0] <= 6 {
                ys.remove(1);
            }
            if ys.len() >= 3 && ys[ys.len() - 1] - ys[ys.len() - 2] <= 6 {
                let rm_i = ys.len() - 2;
                ys.remove(rm_i);
            }
            if xs.is_empty() || xs[0].saturating_sub(x0) > eg {
                xs.insert(0, x0);
            }
            if (x0 + bw).saturating_sub(1) > *xs.last().unwrap() + eg {
                xs.push(x0 + bw - 1);
            }
            if cid > 0 && dual_ratio > 1.1 {
                if xs.len() >= 3 && xs[1] - xs[0] <= 6 {
                    xs.remove(1);
                }
                if xs.len() >= 3 && xs[xs.len() - 1] - xs[xs.len() - 2] <= 6 {
                    let rm_i = xs.len() - 2;
                    xs.remove(rm_i);
                }
            }
            if cid == 0 && self.lines && !ruled_cols {
                xs = self.snap_unruled_cols(&xs, x0, y0, bw, bh, &bin, hl_ref, vl_ref, sw, sh);
            }

            if self.lines && ys.len() >= 2 && xs.len() >= 2 && (!noisy || self.part_noisy < 1.0) {
                xs = self.partial_lines(&xs, &ys, x0, y0, bw, bh, 1, noisy, hl_ref, vl_ref, sw, sh, mw, mh, &p_at);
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
                let mut reg_vals = Vec::with_capacity(r_end.saturating_sub(y0) * c_end.saturating_sub(x0));
                for rr in y0..r_end {
                    for cc in x0..c_end {
                        reg_vals.push(p_at(0, rr, cc));
                    }
                }
                if reg_vals.is_empty() {
                    continue;
                }
                let p0_mean = reg_vals.iter().sum::<f32>() / reg_vals.len() as f32;
                let p0_q75 = quantile_f32(&reg_vals, 0.75);
                let hx0 = (2 * x0).min(sw);
                let hx1 = (2 * (x0 + bw)).min(sw);
                let hy0 = (2 * y0).min(sh);
                let hy1 = (2 * (y0 + bh)).min(sh);
                let mut h_runs = 0usize;
                let mut prev_h = false;
                if hx1 > hx0 {
                    for yy in hy0..hy1 {
                        let on_h = (hx0..hx1).filter(|&xx| hl_ref[yy * sw + xx]).count() as f32
                            / (hx1 - hx0) as f32
                            >= 0.50;
                        if on_h && !prev_h {
                            h_runs += 1;
                        }
                        prev_h = on_h;
                    }
                }
                let has_3h = h_runs >= 3;
                if p0_mean < 0.82 && !(has_3h && p0_q75 >= 0.82 && p0_mean >= 0.58) {
                    continue;
                }
                if is_unruled_fp(x0, y0, bw, bh, &xs, &ys, hl_ref, vl_ref, &bin, sw, sh, noisy) {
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
            let y_all0 = (2 * ys[0]).min(sh);
            let y_all1 = (2 * *ys.last().unwrap()).min(sh);
            let x_all0 = (2 * xs[0]).min(sw);
            let x_all1 = (2 * *xs.last().unwrap()).min(sw);

            for r in 0..nr {
                let a0 = ys[r];
                let a1 = ys[r + 1];
                let s0 = (a0 as f32 + 0.25 * (a1 - a0) as f32) as usize;
                let s1 = ((a1 as f32 - 0.25 * (a1 - a0) as f32) as usize).max(s0 + 1);
                let sy0 = (2 * s0).min(sh);
                let sy1 = (2 * s1).min(sh);
                for c in 0..(nc_g - 1) {
                    let xv = xs[c + 1];
                    match dark_banner_vdiv(
                        dark_int_opt.as_deref(),
                        dv_band_opt.as_deref(),
                        &small,
                        2 * s0,
                        2 * s1,
                        2 * xv,
                        2 * xs[c],
                        2 * xs[c + 2],
                    ) {
                        Some(false) => {
                            let has_body_v = cid > 0
                                || (self.lines
                                    && y_all1 > y_all0
                                    && (y_all0..y_all1)
                                        .filter(|&yy| {
                                            ((2 * xv).saturating_sub(3)..(2 * xv + 4).min(sw))
                                                .any(|xx| vl_ref[yy * sw + xx])
                                        })
                                        .count() as f32
                                        / (y_all1 - y_all0) as f32
                                        >= 0.18);
                            if has_body_v {
                                let ra = fd(&mut par, r * nc_g + c);
                                let rb = fd(&mut par, r * nc_g + c + 1);
                                par[ra] = rb;
                                continue;
                            }
                        }
                        Some(true) => continue,
                        None => {}
                    }
                    let has_v = self.lines
                        && sy1 > sy0
                        && (sy0..sy1)
                            .filter(|&yy| ((2 * xv).saturating_sub(3)..(2 * xv + 4).min(sw)).any(|xx| vl_ref[yy * sw + xx]))
                            .count() as f32
                            / (sy1 - sy0) as f32
                            >= 0.5;
                    if has_v {
                        continue;
                    }
                    let p2: f32 = (s0..s1.min(mh))
                        .map(|rr| (xv.saturating_sub(1)..(xv + 2).min(mw)).map(|cc| p_at(2, rr, cc)).fold(0.0f32, f32::max))
                        .sum::<f32>()
                        / (s1 - s0).max(1) as f32;
                    if cid > 0 && self.lines && y_all1 > y_all0 {
                        let col_solid = (y_all0..y_all1)
                            .filter(|&yy| ((2 * xv).saturating_sub(3)..(2 * xv + 4).min(sw)).any(|xx| vl_ref[yy * sw + xx]))
                            .count() as f32
                            / (y_all1 - y_all0) as f32;
                        if col_solid >= 0.45 {
                            if has_faint_rule_or_step(&small, 1, 2 * xv, p2, col_solid, 2 * s0, 2 * s1) {
                                continue;
                            }
                            let col_bin = (y_all0..y_all1)
                                .filter(|&yy| ((2 * xv).saturating_sub(2)..(2 * xv + 3).min(sw)).any(|xx| bin[yy * sw + xx]))
                                .count() as f32
                                / (y_all1 - y_all0) as f32;
                            let seg_ink = if sy1 > sy0 {
                                (sy0..sy1)
                                    .filter(|&yy| ((2 * xv).saturating_sub(2)..(2 * xv + 3).min(sw)).any(|xx| bin[yy * sw + xx]))
                                    .count() as f32
                                    / (sy1 - sy0) as f32
                            } else {
                                1.0
                            };
                            if col_bin >= 0.42 && seg_ink <= 0.08 {
                                let ra = fd(&mut par, r * nc_g + c);
                                let rb = fd(&mut par, r * nc_g + c + 1);
                                par[ra] = rb;
                                continue;
                            }
                        }
                    }
                    if p2 < self.th_merge {
                        let ra = fd(&mut par, r * nc_g + c);
                        let rb = fd(&mut par, r * nc_g + c + 1);
                        par[ra] = rb;
                    }
                }
            }
            for c in 0..nc_g {
                let b0 = xs[c];
                let b1 = xs[c + 1];
                let s0 = (b0 as f32 + 0.25 * (b1 - b0) as f32) as usize;
                let s1 = ((b1 as f32 - 0.25 * (b1 - b0) as f32) as usize).max(s0 + 1);
                let sx0 = (2 * s0).min(sw);
                let sx1 = (2 * s1).min(sw);
                for r in 0..(nr - 1) {
                    let yv = ys[r + 1];
                    let has_h = self.lines
                        && sx1 > sx0
                        && (sx0..sx1)
                            .filter(|&xx| ((2 * yv).saturating_sub(3)..(2 * yv + 4).min(sh)).any(|yy| hl_ref[yy * sw + xx]))
                            .count() as f32
                            / (sx1 - sx0) as f32
                            >= 0.5;
                    if has_h {
                        continue;
                    }
                    let p1: f32 = (s0..s1.min(mw))
                        .map(|cc| (yv.saturating_sub(1)..(yv + 2).min(mh)).map(|rr| p_at(1, rr, cc)).fold(0.0f32, f32::max))
                        .sum::<f32>()
                        / (s1 - s0).max(1) as f32;
                    if cid > 0 && self.lines && x_all1 > x_all0 {
                        let row_solid = (x_all0..x_all1)
                            .filter(|&xx| ((2 * yv).saturating_sub(3)..(2 * yv + 4).min(sh)).any(|yy| hl_ref[yy * sw + xx]))
                            .count() as f32
                            / (x_all1 - x_all0) as f32;
                        if row_solid >= 0.45 {
                            if has_faint_rule_or_step(&small, 0, 2 * yv, p1, row_solid, 2 * s0, 2 * s1) {
                                continue;
                            }
                            let row_bin = (x_all0..x_all1)
                                .filter(|&xx| ((2 * yv).saturating_sub(2)..(2 * yv + 3).min(sh)).any(|yy| bin[yy * sw + xx]))
                                .count() as f32
                                / (x_all1 - x_all0) as f32;
                            let seg_ink = if sx1 > sx0 {
                                (sx0..sx1)
                                    .filter(|&xx| ((2 * yv).saturating_sub(2)..(2 * yv + 3).min(sh)).any(|yy| bin[yy * sw + xx]))
                                    .count() as f32
                                    / (sx1 - sx0) as f32
                            } else {
                                1.0
                            };
                            if row_bin >= 0.42 && seg_ink <= 0.08 {
                                let ra = fd(&mut par, r * nc_g + c);
                                let rb = fd(&mut par, (r + 1) * nc_g + c);
                                par[ra] = rb;
                                continue;
                            }
                        }
                    }
                    if p1 < self.th_merge {
                        let ra = fd(&mut par, r * nc_g + c);
                        let rb = fd(&mut par, (r + 1) * nc_g + c);
                        par[ra] = rb;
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
        Ok((out, noisy))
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
        .map(|xx| (y0_s..y1_s).filter(|&yy| vl[yy * sw + xx]).count() as f32 / rows_s as f32)
        .fold(0.0f32, f32::max);
    let mut hmax = 0.0f32;
    let mut h_runs = 0usize;
    let mut prev_h = false;
    for yy in y0_s..y1_s {
        let hp = (x0_s..x1_s).filter(|&xx| hl[yy * sw + xx]).count() as f32 / cols_s as f32;
        hmax = hmax.max(hp);
        let on = hp >= 0.45;
        if on && !prev_h {
            h_runs += 1;
        }
        prev_h = on;
    }
    if h_runs >= 3 && hmax >= 0.55 && ys.len() >= 4 {
        return false;
    }
    if !(vsep == 0 && (vmax < 0.50 || hmax < 0.20)) {
        return false;
    }
    if ys.len() < 3 {
        return true;
    }
    if xs.len() == 3 && hmax < 0.20 && vmax < 0.20 {
        let w_tot = (xs[2] - xs[0]).max(1) as f32;
        if (xs[1] - xs[0]) as f32 >= 0.34 * w_tot && (xs[2] - xs[1]) as f32 >= 0.34 * w_tot {
            return true;
        }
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
    let g_lo = ((0.055 * h as f32).round() as usize).max(2);
    let g_hi = ((0.14 * h as f32).round() as usize).max(g_lo + 2);
    for y in (0..hb).chain((h.saturating_sub(hb).max(hb))..h) {
        let row = &ink0[y * w..(y + 1) * w];
        let is_top = y < hb;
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
                for xx in x..xe {
                    let blocked = if is_top {
                        ((y + g_lo).min(h)..(y + g_hi).min(h)).any(|yy| ink0[yy * w + xx])
                    } else {
                        ((y + 1).saturating_sub(g_hi)..(y + 1).saturating_sub(g_lo)).any(|yy| ink0[yy * w + xx])
                    };
                    if !blocked {
                        h_erase[y * w + xx] = true;
                    }
                }
            }
            x = xe;
        }
    }

    let mut v_erase = vec![false; w * h];
    let wb = w.min(((0.20 * w as f32).round() as usize).max(5));
    let min_run_v = ((0.50 * h as f32) as usize).max(8);
    for x in (0..wb).chain((w.saturating_sub(wb).max(wb))..w) {
        let is_left = x < wb;
        let mut runs = Vec::new();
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
                runs.push((y, ye));
            }
            y = ye;
        }
        if runs.is_empty() {
            continue;
        }
        let adj_empty = if is_left {
            x + 2 < w && {
                let x_hi = (x + 3).min(w);
                let mut cnt = 0usize;
                for yy in 0..h {
                    for xx in (x + 1)..x_hi {
                        if ink0[yy * w + xx] {
                            cnt += 1;
                        }
                    }
                }
                (cnt as f32 / (h * (x_hi - (x + 1))).max(1) as f32) < 0.08
            }
        } else {
            x >= 2 && {
                let x_lo = x.saturating_sub(2);
                let mut cnt = 0usize;
                for yy in 0..h {
                    for xx in x_lo..x {
                        if ink0[yy * w + xx] {
                            cnt += 1;
                        }
                    }
                }
                (cnt as f32 / (h * (x - x_lo)).max(1) as f32) < 0.08
            }
        };
        for (y0, y1) in runs {
            for yy in y0..y1 {
                let blocked = if adj_empty {
                    false
                } else if is_left {
                    ((x + 2).min(w)..(x + 5).min(w)).any(|xx| ink0[yy * w + xx])
                } else {
                    (x.saturating_sub(4)..x.saturating_sub(1)).any(|xx| ink0[yy * w + xx])
                };
                if !blocked {
                    v_erase[yy * w + x] = true;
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

fn is_stamp_only_cell(color_or: Option<&RgbImage>, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
    let Some(rgb) = color_or else {
        return false;
    };
    let min_side = (x1 - x0).max(1.0).min((y1 - y0).max(1.0));
    let pad_in = ((0.09 * min_side).round() as isize).max(7);
    let ix0 = (x0.round() as isize + pad_in).clamp(0, rgb.w as isize) as usize;
    let iy0 = (y0.round() as isize + pad_in).clamp(0, rgb.h as isize) as usize;
    let ix1 = (x1.round() as isize - pad_in).clamp(ix0 as isize, rgb.w as isize) as usize;
    let iy1 = (y1.round() as isize - pad_in).clamp(iy0 as isize, rgb.h as isize) as usize;
    if ix1 < ix0 + 10 || iy1 < iy0 + 10 {
        return false;
    }
    let n = (iy1 - iy0) * (ix1 - ix0);
    let mut lum_f = Vec::with_capacity(n);
    let mut sat_v = Vec::with_capacity(n);
    for y in iy0..iy1 {
        for x in ix0..ix1 {
            let idx = (y * rgb.w + x) * 3;
            let r = rgb.data[idx] as i32;
            let g = rgb.data[idx + 1] as i32;
            let b = rgb.data[idx + 2] as i32;
            let sat = r.max(g).max(b) - r.min(g).min(b);
            let lum = (r * 77 + g * 150 + b * 29) >> 8;
            sat_v.push(sat);
            lum_f.push(lum as f32);
        }
    }
    let bg_l = quantile_f32(&lum_f, 0.85);
    if bg_l < 155.0 {
        return false;
    }
    let ach_thr = (bg_l - 72.0).min(138.0);
    let mut n_chr = 0usize;
    let mut n_ach = 0usize;
    for (&s, &l) in sat_v.iter().zip(lum_f.iter()) {
        if s >= 26 && l < bg_l - 12.0 {
            n_chr += 1;
        } else if s < 22 && l < ach_thr {
            n_ach += 1;
        }
    }
    n_chr >= 28 && n_ach <= ((0.06 * n_chr as f32) as usize).max(6)
}

pub fn clean_cell_crop(
    gray: &GrayImage,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    pol: &str,
    ys_scale: f32,
    color_or: Option<&RgbImage>,
) -> Vec<([[f32; 2]; 4], GrayImage)> {
    let ext = 2isize;
    let ix0 = (x0.round() as isize - ext).clamp(0, gray.w as isize) as usize;
    let iy0 = (y0.round() as isize - ext).clamp(0, gray.h as isize) as usize;
    let ix1 = (x1.round() as isize + ext).clamp(0, gray.w as isize) as usize;
    let iy1 = (y1.round() as isize + ext).clamp(0, gray.h as isize) as usize;
    if ix1 < ix0 + 8 || iy1 < iy0 + 8 {
        return Vec::new();
    }
    let raw_cell = gray.crop_rect(ix0, iy0, ix1, iy1);
    let eff_pol = if pol == "median" && median_u8(&raw_cell.data) < 172.0 {
        "color"
    } else {
        pol
    };
    let sub_p = if eff_pol == "color" {
        if let Some(rgb) = color_or.filter(|c| c.w == gray.w && c.h == gray.h) {
            let raw_rgb = rgb.crop_rect(ix0, iy0, ix1, iy1);
            let (proj_opt, _, skip) = project_color_crop_u8(&raw_rgb, &raw_cell, eff_pol);
            if skip {
                return Vec::new();
            }
            proj_opt.unwrap_or_else(|| polar(&raw_cell, eff_pol))
        } else {
            polar(&raw_cell, eff_pol)
        }
    } else {
        polar(&raw_cell, eff_pol)
    };
    let w = sub_p.w;
    let h = sub_p.h;
    let sub_f: Vec<f32> = sub_p.data.iter().map(|&v| v as f32).collect();
    let bg = quantile_f32(&sub_f, 0.85);
    let mn = sub_f.iter().copied().fold(f32::INFINITY, f32::min);
    if bg - mn < 40.0 {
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
    if n_ink < 6 || n_ink > (0.55 * (w * h) as f32) as usize {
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
            .clamp(16, 4800);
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

type CellBand = ([[f32; 2]; 4], String, f32, Option<crate::evidence::Trace>);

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
    color_or: Option<&RgbImage>,
    second: Option<&LineReader>,
    rescore: Option<&CTCRescorer>,
    capture_evidence: bool,
) -> Result<(Vec<TableJson>, Vec<CellBand>), String> {
    if tables.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let k = usize::from(side) + if up { 2 } else { 0 };
    let dpi_s = (g_tab.w.max(g_tab.h) as f32 / 1754.0).max(1.0);
    let color_tab = color_or.filter(|c| c.w == g_tab.w && c.h == g_tab.h);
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
        stamp_only: bool,
        covered: bool,
        orig_cf: f32,
    }
    let mut cell_meta: Vec<HashMap<(usize, usize), CellMeta>> =
        vec![HashMap::new(); tables.len()];

    for (ti, t) in tables.iter().enumerate() {
        for c in &t.cells {
            if is_stamp_only_cell(color_tab, c.x0, c.y0, c.x1, c.y1) {
                cell_meta[ti].entry((c.r0, c.c0)).or_default().stamp_only = true;
            }
        }
    }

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
                    let distinct_rows: HashSet<usize> = multi_rc.iter().map(|&(r, _)| r).collect();
                    if distinct_rows.len() == 1 {
                        let mut m_cells: Vec<&RawCell> = multi_rc
                            .iter()
                            .filter_map(|&(r, c)| t.cells.iter().find(|tc| tc.r0 == r && tc.c0 == c))
                            .collect();
                        m_cells.sort_by_key(|c| c.c0);
                        let contig = m_cells.len() >= 2
                            && (0..m_cells.len() - 1).all(|k| m_cells[k].c1 == m_cells[k + 1].c0);
                        if contig {
                            let cy0_u = m_cells.iter().map(|c| c.y0).fold(f32::INFINITY, f32::min);
                            let cy1_u = m_cells.iter().map(|c| c.y1).fold(f32::NEG_INFINITY, f32::max);
                            let t_has_vrules = t.ruled
                                || (0..m_cells.len() - 1).any(|k| {
                                    has_phys_vrule(g_tab, m_cells[k].x1, ty0, ty1, ty0, ty1)
                                });
                            let has_sep = (0..m_cells.len() - 1).any(|k| {
                                has_phys_vrule(g_tab, m_cells[k].x1, cy0_u, cy1_u, lbb[1], lbb[3])
                            });
                            if t_has_vrules && !has_sep {
                                let rc0 = (m_cells[0].r0, m_cells[0].c0);
                                buckets.entry(rc0).or_default().push((
                                    0.5 * (lbb[1] + lbb[3]),
                                    lh,
                                    lbb[0],
                                    lines_oriented[li].1.clone(),
                                ));
                                *line_cnt.entry(rc0).or_insert(0) += 1;
                                let cf = lines_oriented[li].2;
                                let cur_cf = line_cf.entry(rc0).or_insert(1.0);
                                if cf < *cur_cf {
                                    *cur_cf = cf;
                                }
                                cell_meta[ti].entry(rc0).or_default().covered = true;
                                for mc in &m_cells[1..] {
                                    cell_meta[ti].entry((mc.r0, mc.c0)).or_default().covered = true;
                                }
                                continue;
                            }
                        }
                    }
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
                        let txt_l = lines_oriented[li].1.trim();
                        let cf = lines_oriented[li].2;
                        if cell_meta[ti].get(&rc).map_or(false, |m| m.stamp_only)
                            && txt_l.chars().count() <= 2
                            && cf < 0.90
                        {
                            continue;
                        }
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
                        let strictly_inside = lbb[0] >= c.x0 + 1.5
                            && lbb[2] <= c.x1 - 1.5
                            && lbb[1] >= c.y0 + 1.5
                            && lbb[3] <= c.y1 - 1.5;
                        let touches = cf < 0.90 || (!strictly_inside && cf < 0.96);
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
        let ys_lim = ys_scale.max(dpi_s).max(1.0);
        for (ti, t) in tables.iter().enumerate() {
            for c in &t.cells {
                if !seen.insert((ti, c.r0, c.c0)) {
                    continue;
                }
                let meta = cell_meta[ti].get(&(c.r0, c.c0)).cloned().unwrap_or_default();
                if meta.stamp_only || meta.covered {
                    continue;
                }
                let cw = c.x1 - c.x0;
                let ch = c.y1 - c.y0;
                let is_merged = (c.r1 - c.r0 > 1) || (c.c1 - c.c0 > 1);
                let is_empty = grids[ti][c.r0][c.c0].is_empty();
                let max_w_cap = (if is_merged { 1600.0 } else { 480.0 }) * dpi_s;
                let max_h_cap = (if is_merged { 320.0 } else { 140.0 }) * ys_lim;
                let mode = if meta.force {
                    if !(10.0..=max_w_cap).contains(&cw) || !(10.0..=max_h_cap).contains(&ch) {
                        continue;
                    }
                    Mode::Force
                } else if is_empty {
                    let ew = (if is_merged { 1600.0 } else { 380.0 }) * dpi_s;
                    let eh = (if is_merged { 320.0 } else { 120.0 }) * ys_lim;
                    if !(10.0..=ew).contains(&cw) || !(10.0..=eh).contains(&ch) {
                        continue;
                    }
                    Mode::Empty
                } else if meta.touch {
                    if !(10.0..=(360.0 * dpi_s)).contains(&cw) || !(10.0..=(120.0 * ys_lim)).contains(&ch) {
                        continue;
                    }
                    Mode::Touch
                } else {
                    continue;
                };
                for (q_b, cr_b) in clean_cell_crop(g_read, c.x0, c.y0, c.x1, c.y1, pol, ys_scale, color_tab) {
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
            let want_tk = if rescore.is_some() { 4 } else { 0 };
            let mut res = rd.run(&crops, false, want_tk)?;
            let mut traces: Vec<_> = res.iter().map(|r| {
                capture_evidence.then(|| crate::evidence::trace(r, &rd.chars, None))
            }).collect();
            let mut texts: Vec<String> = res.iter().map(|r| r.text.clone()).collect();
            let mut confs: Vec<f32> = res.iter().map(|r| r.conf).collect();
            let mut used_sec = vec![false; res.len()];
            if let Some(sec_rd) = second {
                let mut need_i = Vec::new();
                let mut need_c = Vec::new();
                let mut mcs_i = Vec::with_capacity(res.len());
                for (i, r) in res.iter().enumerate() {
                    let mut min_c = 1.0f32;
                    let mut any_nb = false;
                    for (&cid, &pr) in r.raw_ids.iter().zip(r.raw_probs.iter()) {
                        if cid > 0 {
                            any_nb = true;
                            if pr < min_c {
                                min_c = pr;
                            }
                        }
                    }
                    let mc_v = if any_nb { min_c } else { 0.0 };
                    mcs_i.push(mc_v);
                    if crate::reader::want_fp32_second(&texts[i], confs[i], mc_v, 0.72, Some((&r.raw_ids, &r.raw_probs))) {
                        need_i.push(i);
                        need_c.push(crops[i].clone());
                    }
                }
                if !need_c.is_empty() {
                    let s_outs = sec_rd.run(&need_c, false, 0)?;
                    for (i, so) in need_i.into_iter().zip(s_outs) {
                        if let Some(trace) = &mut traces[i] {
                            trace.second = Some(so.text.clone());
                        }
                        let mut min_s = 1.0f32;
                        let mut any_s = false;
                        for (&cid, &pr) in so.raw_ids.iter().zip(so.raw_probs.iter()) {
                            if cid > 0 {
                                any_s = true;
                                if pr < min_s {
                                    min_s = pr;
                                }
                            }
                        }
                        let mc_s = if any_s { min_s } else { 0.0 };
                        if crate::reader::accept_fp32_second(
                            &texts[i],
                            confs[i],
                            mcs_i[i],
                            &so.text,
                            so.conf,
                            mc_s,
                            Some((&res[i].raw_ids, &res[i].raw_probs)),
                        ) {
                            texts[i] = so.text.clone();
                            confs[i] = so.conf;
                            res[i] = so;
                            used_sec[i] = true;
                        }
                    }
                }
            }
            if let Some(rs) = rescore {
                let tk_use: Vec<Option<Vec<crate::reader::TopKItem>>> = res
                    .iter()
                    .enumerate()
                    .map(|(i, r)| if used_sec[i] { None } else { r.topk.clone() })
                    .collect();
                texts = rs.rescore_lines(&texts, &tk_use)?;
                for (r, t) in res.iter_mut().zip(texts.iter()) {
                    r.text = t.clone();
                }
            }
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
                        if !co.text.is_empty() && co.conf > confs[i] + 0.002 {
                            if texts[i].contains(',') && co.text.contains('.') && texts[i].replace(',', ".") == co.text {
                                continue;
                            }
                            if texts[i].contains('¥')
                                && !co.text.contains('¥')
                                && co.text.chars().count() == texts[i].chars().count()
                            {
                                continue;
                            }
                            texts[i] = co.text;
                            confs[i] = co.conf;
                        }
                    }
                }
            }

            let mut grp: Vec<(usize, usize, usize, Mode, f32, Vec<CellBand>)> =
                Vec::new();
            let mut grp_map: HashMap<(usize, usize, usize), usize> = HashMap::new();
            for (((cand, txt_raw), cf), trace) in cands.into_iter().zip(texts).zip(confs).zip(traces) {
                let txt = txt_raw.trim().to_string();
                if txt.is_empty() {
                    continue;
                }
                let key = (cand.ti, cand.r0, cand.c0);
                if let Some(&idx) = grp_map.get(&key) {
                    grp[idx].5.push((cand.q, txt, cf, trace));
                } else {
                    grp_map.insert(key, grp.len());
                    grp.push((
                        cand.ti,
                        cand.r0,
                        cand.c0,
                        cand.mode,
                        cand.orig_cf,
                        vec![(cand.q, txt, cf, trace)],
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
                    .replace('□', "■");
                let min_cf = bands.iter().map(|b| b.2).fold(f32::INFINITY, f32::min);
                if joined.is_empty() {
                    continue;
                }
                let old_empty = grids[ti][r0][c0].is_empty();
                let accept = match mode {
                    Mode::Force => min_cf >= 0.54,
                    Mode::Empty => min_cf >= 0.54 && old_empty,
                    Mode::Touch => {
                        if orig_cf >= 0.96 {
                            min_cf >= orig_cf + 0.004
                        } else {
                            (min_cf >= orig_cf - 0.02) || (orig_cf < 0.78 && min_cf >= 0.65)
                        }
                    }
                };
                if accept {
                    grids[ti][r0][c0] = joined.clone();
                    if old_empty && capture_evidence {
                        // A multi-line recovery has a distinct coordinate system for each band.
                        for (quad, txt, cf, trace) in bands {
                            rec_extra.push((back_quad(&quad), txt, (cf * 1000.0).round() / 1000.0, trace));
                        }
                    } else if old_empty {
                        rec_extra.push((
                            back_quad(&bands[0].0),
                            joined,
                            (min_cf * 1000.0).round() / 1000.0,
                            None,
                        ));
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(tables.len());
    for (ti, (t, grid)) in tables.iter().zip(grids).enumerate() {
        let nr = t.n_rows;
        let nc = t.n_cols;
        let non_empty = grid
            .iter()
            .flat_map(|r| r.iter())
            .filter(|v| !v.trim().is_empty())
            .count();
        let n_stamp = cell_meta[ti].values().filter(|m| m.stamp_only).count();
        if non_empty == 0 && (nr * nc >= 12 || nr == 1 || nc == 1) {
            continue;
        }
        if nr == 1 && n_stamp >= (nc / 2).max(1) {
            continue;
        }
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
            n_rows: nr,
            n_cols: nc,
            cells,
            grid,
            ruled: t.ruled,
            csv,
        });
    }
    Ok((out, rec_extra))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dark_banner_vdiv_split_and_merge() {
        let w = 80usize;
        let h = 24usize;
        let mut sm = GrayImage { w, h, data: vec![55u8; w * h] };
        let dark_int = vec![true; w * h];
        // Continuous dark band with no white divider -> should return Some(false) (merge)
        assert_eq!(dark_banner_vdiv(Some(&dark_int), None, &sm, 2, 22, 40, 10, 70), Some(false));
        // Thin white vertical divider along x=40 across rows 0..h -> should return Some(true) (split)
        for y in 0..h {
            sm.data[y * w + 40] = 170;
        }
        assert_eq!(dark_banner_vdiv(Some(&dark_int), None, &sm, 2, 22, 40, 10, 70), Some(true));
        // dv_band hit takes precedence
        let mut dv_band = vec![false; w * h];
        for y in 0..h {
            dv_band[y * w + 41] = true;
            sm.data[y * w + 40] = 55;
        }
        assert_eq!(dark_banner_vdiv(Some(&dark_int), Some(&dv_band), &sm, 2, 22, 40, 10, 70), Some(true));
        // Light band -> None
        let non_dark = vec![false; w * h];
        assert_eq!(dark_banner_vdiv(Some(&non_dark), None, &sm, 2, 22, 40, 10, 70), None);
    }

    #[test]
    fn test_has_faint_rule_or_step_and_phys_vrule() {
        let w = 60usize;
        let h = 40usize;
        let mut sm = GrayImage { w, h, data: vec![240u8; w * h] };
        // Clean uniform background: no faint rule or step
        assert!(!has_faint_rule_or_step(&sm, 1, 30, 0.4, 0.6, 5, 35));
        // Faint vertical dip at x=30 (8 units darker across all rows)
        for y in 0..h {
            sm.data[y * w + 30] = 232;
        }
        assert!(has_faint_rule_or_step(&sm, 1, 30, 0.4, 0.5, 5, 35));
        // Step edge >= 14 across x=28..32 (light left vs slightly darker right gray cell)
        let mut sm_step = GrayImage { w, h, data: vec![242u8; w * h] };
        for y in 0..h {
            for x in 30..w {
                sm_step.data[y * w + x] = 224;
            }
        }
        assert!(has_faint_rule_or_step(&sm_step, 1, 30, 0.4, 0.5, 5, 35));

        // Physical vertical rule check on dark banner vs light sheet
        let mut g_tab = GrayImage { w: 60, h: 40, data: vec![60u8; 60 * 40] };
        assert!(!has_phys_vrule(&g_tab, 30.0, 2.0, 38.0, 4.0, 36.0));
        for y in 0..40 {
            g_tab.data[y * 60 + 30] = 180;
        }
        assert!(has_phys_vrule(&g_tab, 30.0, 2.0, 38.0, 4.0, 36.0));
    }
}
