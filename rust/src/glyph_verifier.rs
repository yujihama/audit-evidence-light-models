//! Page-batched INT8 single-character open-set glyph verification matching ocr/glyph_verifier.py.
use crate::glyph_shapes;
use crate::imgproc::{median_f32, GrayImage};
use crate::ort_api::Session;
use crate::reader::decoded_char_probs;
use std::sync::Arc;

pub fn resize_u8(a: &GrayImage, w: usize, h: usize) -> GrayImage {
    if a.w == 0 || a.h == 0 || w == 0 || h == 0 {
        return GrayImage::new(w, h, 255);
    }
    let axis = |n: usize, m: usize| -> Vec<(usize, usize, f32)> {
        let scale = (n as f32) / (m as f32);
        (0..m)
            .map(|i| {
                let f = ((i as f32) + 0.5) * scale - 0.5;
                let base = f.floor() as isize;
                let i0 = base.clamp(0, (n as isize) - 1) as usize;
                let i1 = (base + 1).clamp(0, (n as isize) - 1) as usize;
                (i0, i1, f - (base as f32))
            })
            .collect()
    };
    let xs = axis(a.w, w);
    let ys = axis(a.h, h);
    let mut tmp = vec![0.0f32; a.h * w];
    for r in 0..a.h {
        let row = &a.data[r * a.w..(r + 1) * a.w];
        let dst = &mut tmp[r * w..(r + 1) * w];
        for (c, &(x0, x1, fx)) in xs.iter().enumerate() {
            dst[c] = (row[x0] as f32) * (1.0 - fx) + (row[x1] as f32) * fx;
        }
    }
    let mut out = GrayImage::new(w, h, 255);
    for (r, &(y0, y1, fy)) in ys.iter().enumerate() {
        let r0 = &tmp[y0 * w..(y0 + 1) * w];
        let r1 = &tmp[y1 * w..(y1 + 1) * w];
        let dst = &mut out.data[r * w..(r + 1) * w];
        for c in 0..w {
            let v = r0[c] * (1.0 - fy) + r1[c] * fy + 0.5;
            dst[c] = v.clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn hist_quantile_u8(data: &[u8], q_num: usize, q_den: usize) -> u8 {
    if data.is_empty() {
        return 255;
    }
    let mut hist = [0usize; 256];
    for &v in data {
        hist[v as usize] += 1;
    }
    let target = (data.len() * q_num + q_den - 1) / q_den;
    let mut acc = 0usize;
    for (val, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc >= target {
            return val as u8;
        }
    }
    255
}

pub struct GlyphSeg {
    pub x0: usize,
    pub x1: usize,
    pub h: usize,
    pub tile: [u8; 24 * 24],
}

pub fn segment_glyph_tiles(crop: &GrayImage) -> Option<Vec<GlyphSeg>> {
    if crop.h != 32 || crop.w < 36 {
        return None;
    }
    let p85 = hist_quantile_u8(&crop.data, 85, 100) as i32;
    if p85 < 170 {
        return None;
    }
    let thr = (p85 - 40).clamp(60, 185) as u8;
    let mut col_cnt = vec![0u8; crop.w];
    for row in crop.data.chunks_exact(crop.w) {
        for (x, &px) in row.iter().enumerate() {
            if px < thr {
                col_cnt[x] += 1;
            }
        }
    }
    let mut runs: Vec<[usize; 2]> = Vec::new();
    let mut x = 0usize;
    while x < crop.w {
        if col_cnt[x] == 0 {
            x += 1;
            continue;
        }
        let x0 = x;
        while x < crop.w && col_cnt[x] > 0 {
            x += 1;
        }
        runs.push([x0, x]);
    }
    if runs.is_empty() {
        return None;
    }

    let mut split_runs: Vec<[usize; 2]> = Vec::new();
    for [x0, x1] in runs {
        let mut cur = x0;
        while x1.saturating_sub(cur) >= 34 {
            let lo = cur + 11;
            let hi = x1.saturating_sub(11).min(cur + 30);
            if hi <= lo {
                break;
            }
            let mut best_k = 0usize;
            let mut best_v = u8::MAX;
            for (k, &v) in col_cnt[lo..hi].iter().enumerate() {
                if v < best_v {
                    best_v = v;
                    best_k = k;
                }
            }
            if best_v <= 2 {
                let cut = lo + best_k;
                split_runs.push([cur, cut]);
                cur = cut + 1;
            } else {
                break;
            }
        }
        if x1 > cur {
            split_runs.push([cur, x1]);
        }
    }

    let mut merged: Vec<[usize; 2]> = Vec::with_capacity(split_runs.len());
    for [x0, x1] in split_runs {
        if let Some(last) = merged.last_mut() {
            if x0.saturating_sub(last[1]) <= 2 && x1.saturating_sub(last[0]) <= 24 {
                last[1] = x1;
                continue;
            }
        }
        merged.push([x0, x1]);
    }

    let mut out = Vec::with_capacity(merged.len());
    for [x0, x1] in merged {
        let (mut y0, mut y1, mut xa, mut xb) = (crop.h, 0usize, x1, x0);
        for (y, row) in crop.data.chunks_exact(crop.w).enumerate() {
            for gx in x0..x1 {
                if row[gx] < thr {
                    y0 = y0.min(y);
                    y1 = y1.max(y + 1);
                    xa = xa.min(gx);
                    xb = xb.max(gx + 1);
                }
            }
        }
        if y1 <= y0 || xb <= xa {
            continue;
        }
        let (h, w) = (y1 - y0, xb - xa);
        if h.max(w) < 3 {
            continue;
        }
        let d = 18usize.max(h).max(w);
        let mut patch = crop.crop_rect(xa, y0, xb, y1);
        if p85 < 245 {
            for px in &mut patch.data {
                let v = ((*px as i32) * 255 + (p85 / 2)) / p85;
                *px = v.clamp(0, 255) as u8;
            }
        }
        let nh = ((h * 22 + d / 2) / d).max(1);
        let nw = ((w * 22 + d / 2) / d).max(1);
        let (ty, tx) = ((24 - nh) / 2, (24 - nw) / 2);
        let resized = resize_u8(&patch, nw, nh);
        let mut tile = [0u8; 24 * 24];
        for r in 0..nh {
            for c in 0..nw {
                tile[(ty + r) * 24 + (tx + c)] = 255 - resized.data[r * nw + c];
            }
        }
        out.push(GlyphSeg { x0, x1, h, tile });
    }
    (!out.is_empty()).then_some(out)
}

fn is_protected_char(chars: &[char], i: usize, cprob: f32) -> bool {
    let ch = chars[i];
    if ch.is_whitespace() || ch.is_ascii_digit() || ('０'..='９').contains(&ch) || ch == '□' {
        return true;
    }
    if "○●◎△▲▽▼◇◆☆★".contains(ch) || ('\u{2460}'..='\u{2473}').contains(&ch) {
        return cprob >= 0.65;
    }
    if ch == '※' {
        return cprob >= 0.96;
    }
    if "・、。，．：；？！ー―─〜～（）「」『』【】［］〈〉《》±×÷〒¥￥".contains(ch) {
        return cprob >= 0.55;
    }
    if ('\u{3041}'..='\u{3096}').contains(&ch) || ('\u{30a1}'..='\u{30fa}').contains(&ch) {
        if cprob >= 0.78 {
            return true;
        }
    }
    if ch.is_ascii() {
        if !ch.is_ascii_alphabetic() {
            return true;
        }
        if cprob >= 0.92 {
            return true;
        }
        let is_tok = |c: char| c.is_ascii() && (c.is_ascii_alphanumeric() || "-_#.".contains(c));
        let mut a = i;
        while a > 0 && is_tok(chars[a - 1]) {
            a -= 1;
        }
        let mut b = i + 1;
        while b < chars.len() && is_tok(chars[b]) {
            b += 1;
        }
        let span = &chars[a..b];
        if span.len() >= 3 || span.iter().any(|&c| c.is_ascii_digit() || "-_#".contains(c)) {
            return true;
        }
    }
    false
}

fn anchor_match(ch: char, cprob: f32, cnn_ch: char, cnn_prob: f32, crop: &GrayImage, seg: &GlyphSeg) -> bool {
    if ch == cnn_ch && cnn_prob >= 0.55 {
        return true;
    }
    if ":：・=-+/.,()（）「」".contains(ch) && cprob >= 0.85 {
        return true;
    }
    if cprob >= 0.985 && glyph_shapes::has_reference(ch) {
        if let Some(sig) = glyph_shapes::signature_slice(crop, seg.x0, seg.x1) {
            if glyph_shapes::similarity(ch, &sig).is_some_and(|s| s >= 0.78) {
                return true;
            }
        }
    }
    false
}

pub struct GlyphVerifier {
    pub sess: Arc<Session>,
    pub chars: Vec<char>,
}

impl GlyphVerifier {
    pub fn new(sess: Arc<Session>, chars: Vec<char>) -> Self {
        Self { sess, chars }
    }

    pub fn verify_page_lines(
        &self,
        texts: &mut [String],
        raw_ids: &[Vec<usize>],
        raw_probs: &[Vec<f32>],
        crops: &[&GrayImage],
        sec_texts: &[Option<&str>],
        vert_flags: &[bool],
        box_heights: &[f32],
    ) -> Result<(), String> {
        if texts.is_empty() {
            return Ok(());
        }
        struct Job {
            idx: usize,
            chars: Vec<char>,
            cprobs: Vec<f32>,
            sec_chars: Option<Vec<char>>,
            segs: Vec<GlyphSeg>,
            t0: usize,
            t1: usize,
        }
        let mut jobs = Vec::new();
        let mut all_tiles: Vec<[u8; 24 * 24]> = Vec::new();

        for idx in 0..texts.len() {
            let txt = &texts[idx];
            if txt.is_empty()
                || txt.is_ascii()
                || txt.contains('□')
                || vert_flags.get(idx).copied().unwrap_or(false)
                || box_heights.get(idx).copied().unwrap_or(24.0) < 18.0
            {
                continue;
            }
            let ch_vec: Vec<char> = txt.chars().collect();
            let n = ch_vec.len();
            if !(3..=32).contains(&n) {
                continue;
            }
            if ch_vec.iter().filter(|&&c| ('\u{3040}'..='\u{9fff}').contains(&c)).count() < 2 {
                continue;
            }
            let Some(cprobs) = decoded_char_probs(&raw_ids[idx], &raw_probs[idx], n) else {
                continue;
            };
            let sec_opt = sec_texts.get(idx).and_then(|o| *o);
            let disagreed = sec_opt.is_some_and(|st| st != txt);
            let min_cp = cprobs.iter().copied().fold(1.0f32, f32::min);
            if !disagreed && min_cp >= 0.975 {
                continue;
            }
            if !(0..n).any(|i_c| !is_protected_char(&ch_vec, i_c, cprobs[i_c]) && (disagreed || cprobs[i_c] < 0.975)) {
                continue;
            }
            let Some(segs) = segment_glyph_tiles(crops[idx]) else {
                continue;
            };
            if segs.len() < 3 || segs.len().abs_diff(n) > 4 {
                continue;
            }
            if segs.len() != n {
                if n.min(segs.len()) < 4
                    || !(0..n).any(|i_c| !is_protected_char(&ch_vec, i_c, cprobs[i_c]) && cprobs[i_c] < 0.95)
                {
                    continue;
                }
            }
            if !disagreed && min_cp >= 0.94 {
                let mut need_cnn = segs.len() != n && min_cp < 0.96;
                if !need_cnn && segs.len() == n {
                    for (pos_c, (&ch_c, &cp_c)) in ch_vec.iter().zip(cprobs.iter()).enumerate() {
                        if cp_c >= 0.975 || is_protected_char(&ch_vec, pos_c, cp_c) || !glyph_shapes::has_reference(ch_c) {
                            continue;
                        }
                        if let Some(sig_c) = glyph_shapes::signature_slice(crops[idx], segs[pos_c].x0, segs[pos_c].x1) {
                            if let Some(sim_c) = glyph_shapes::similarity(ch_c, &sig_c) {
                                if (0.0..0.68).contains(&sim_c) {
                                    need_cnn = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if !need_cnn {
                    continue;
                }
            }
            let t0 = all_tiles.len();
            for s in &segs {
                all_tiles.push(s.tile);
            }
            let t1 = all_tiles.len();
            jobs.push(Job {
                idx,
                chars: ch_vec,
                cprobs,
                sec_chars: sec_opt.map(|s| s.chars().collect()),
                segs,
                t0,
                t1,
            });
        }

        if all_tiles.is_empty() {
            return Ok(());
        }

        let m_tot = all_tiles.len();
        let inv255 = 1.0f32 / 255.0f32;
        let mut x_in = Vec::with_capacity(m_tot * 24 * 24);
        for t in &all_tiles {
            for &px in t {
                x_in.push((px as f32) * inv255);
            }
        }
        let out_t = &self.sess.run_f32(&x_in, &[m_tot as i64, 1, 24, 24])?[0];
        let nc = out_t.shape[1] as usize;
        let logits = &out_t.data;

        let mut peaks_all = vec![0usize; m_tot];
        let mut top_p_all = vec![0.0f32; m_tot];
        let mut unk_p_all = vec![0.0f32; m_tot];
        let mut gap_u_all = vec![0.0f32; m_tot];
        for r in 0..m_tot {
            let row = &logits[r * nc..(r + 1) * nc];
            let mut best_k = 0usize;
            let mut mx = f32::NEG_INFINITY;
            for (k, &v) in row.iter().enumerate() {
                if v > mx {
                    mx = v;
                    best_k = k;
                }
            }
            let mut sum_e = 0.0f32;
            for &v in row {
                sum_e += (v - mx).exp();
            }
            peaks_all[r] = best_k;
            top_p_all[r] = 1.0 / sum_e;
            unk_p_all[r] = (row[0] - mx).exp() / sum_e;
            gap_u_all[r] = mx - row[0];
        }

        for job in jobs {
            let n = job.chars.len();
            let m = job.segs.len();
            let crop = crops[job.idx];
            let cnn_chars: Vec<char> = (job.t0..job.t1)
                .map(|t| {
                    let k = peaks_all[t];
                    if k == 0 {
                        '□'
                    } else {
                        self.chars.get(k - 1).copied().unwrap_or('□')
                    }
                })
                .collect();
            let cnn_top_p = &top_p_all[job.t0..job.t1];
            let cnn_unk_p = &unk_p_all[job.t0..job.t1];
            let gap_u = &gap_u_all[job.t0..job.t1];
            let sws: Vec<f32> = job.segs.iter().map(|s| (s.x1 - s.x0) as f32).collect();
            let med_sw = median_f32(&sws);

            if n == m {
                let anchors: Vec<bool> = (0..n)
                    .map(|i| anchor_match(job.chars[i], job.cprobs[i], cnn_chars[i], cnn_top_p[i], crop, &job.segs[i]))
                    .collect();
                if anchors.iter().filter(|&&b| b).count() < 2usize.max((n + 1) / 2) {
                    continue;
                }
                let mut mut_c = job.chars.clone();
                let mut changed = false;
                for i in 0..n {
                    if is_protected_char(&job.chars, i, job.cprobs[i]) {
                        continue;
                    }
                    let ch = job.chars[i];
                    let seg_w = (job.segs[i].x1 - job.segs[i].x0) as f32;
                    if job.segs[i].h < 10 || (('\u{4e00}'..='\u{9fff}').contains(&ch) && seg_w < 0.52 * med_sw) {
                        continue;
                    }
                    let dis_i = job
                        .sec_chars
                        .as_ref()
                        .is_some_and(|sc| sc.len() != n || sc[i] != ch);
                    if job.sec_chars.is_some() && !dis_i && job.cprobs[i] >= 0.85 {
                        continue;
                    }
                    let left_ok = i == 0 || anchors[i - 1] || cnn_unk_p[i - 1] >= 0.95;
                    let right_ok = i + 1 == n || anchors[i + 1] || cnn_unk_p[i + 1] >= 0.95;
                    if !(left_ok && right_ok) {
                        continue;
                    }
                    let sim = if glyph_shapes::has_reference(ch) {
                        glyph_shapes::signature_slice(crop, job.segs[i].x0, job.segs[i].x1)
                            .and_then(|sig| glyph_shapes::similarity(ch, &sig))
                            .unwrap_or(-1.0)
                    } else {
                        -1.0
                    };
                    if cnn_unk_p[i] >= 0.95
                        && (dis_i
                            || job.cprobs[i] < 0.92
                            || (job.cprobs[i] < 0.975 && (0.0..0.68).contains(&sim)))
                    {
                        if !(job.cprobs[i] >= 0.990 && sim >= 0.78) {
                            mut_c[i] = '□';
                            changed = true;
                            continue;
                        }
                    }
                    if cnn_chars[i] != ch
                        && cnn_chars[i] != '□'
                        && cnn_top_p[i] < 0.90
                        && gap_u[i] < 3.0
                        && job.cprobs[i] < 0.94
                        && (dis_i || (0.0..0.74).contains(&sim))
                    {
                        mut_c[i] = '□';
                        changed = true;
                    }
                }
                if changed {
                    texts[job.idx] = mut_c.into_iter().collect();
                }
            } else {
                let mut p_len = 0usize;
                while p_len < n.min(m)
                    && anchor_match(
                        job.chars[p_len],
                        job.cprobs[p_len],
                        cnn_chars[p_len],
                        cnn_top_p[p_len],
                        crop,
                        &job.segs[p_len],
                    )
                {
                    p_len += 1;
                }
                let mut s_len = 0usize;
                while s_len < n.min(m).saturating_sub(p_len)
                    && anchor_match(
                        job.chars[n - 1 - s_len],
                        job.cprobs[n - 1 - s_len],
                        cnn_chars[m - 1 - s_len],
                        cnn_top_p[m - 1 - s_len],
                        crop,
                        &job.segs[m - 1 - s_len],
                    )
                {
                    s_len += 1;
                }
                let mut s_off = 0usize;
                if s_len == 0
                    && p_len >= 4
                    && m >= p_len + 2
                    && n >= p_len + 1
                    && anchor_match(
                        job.chars[n - 1],
                        job.cprobs[n - 1],
                        cnn_chars[m - 2],
                        cnn_top_p[m - 2],
                        crop,
                        &job.segs[m - 2],
                    )
                {
                    s_len = 1;
                    s_off = 1;
                }
                if p_len >= 2 && s_len >= 1 && (p_len + s_len) >= 3usize.max(n.min(m).saturating_sub(6)) {
                    let (mid_t0, mid_t1) = (p_len, n - s_len);
                    let (mid_s0, mid_s1) = (p_len, m.saturating_sub(s_len + s_off));
                    if mid_t1 > mid_t0 && mid_s1 > mid_s0 {
                        let unk_segs: Vec<usize> = (mid_s0..mid_s1)
                            .filter(|&j| {
                                cnn_unk_p[j] >= 0.95
                                    && job.segs[j].h >= 10
                                    && ((job.segs[j].x1 - job.segs[j].x0) as f32) >= 0.52 * med_sw
                            })
                            .collect();
                        let min_mid = job.cprobs[mid_t0..mid_t1].iter().copied().fold(1.0f32, f32::min);
                        if !unk_segs.is_empty() && min_mid < 0.96 {
                            let mut mut_c = job.chars.clone();
                            let mut changed = false;
                            for ti in mid_t0..mid_t1 {
                                if is_protected_char(&job.chars, ti, job.cprobs[ti]) {
                                    continue;
                                }
                                if let Some(sc) = &job.sec_chars {
                                    if sc.len() == n && sc[ti] == job.chars[ti] && job.cprobs[ti] >= 0.85 {
                                        continue;
                                    }
                                }
                                let rel = ((ti - mid_t0) as f32 + 0.5) / ((mid_t1 - mid_t0) as f32);
                                let sj = (mid_s0 + (rel * ((mid_s1 - mid_s0) as f32)) as usize).min(mid_s1 - 1);
                                if unk_segs.contains(&sj) && job.cprobs[ti] < 0.95 {
                                    mut_c[ti] = '□';
                                    changed = true;
                                }
                            }
                            if changed {
                                texts[job.idx] = mut_c.into_iter().collect();
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_glyph_tiles_merges_radicals_and_keeps_distinct_glyphs() {
        let mut crop = GrayImage::new(110, 32, 255);
        // Glyph 1: split left/right radical (x=8..14 and x=16..26, combined 18 <= 24)
        for y in 6..26 {
            crop.data[y * 110 + 8..y * 110 + 14].fill(20);
            crop.data[y * 110 + 16..y * 110 + 26].fill(20);
            // Glyph 2: x=36..54
            crop.data[y * 110 + 36..y * 110 + 54].fill(20);
            // Glyph 3: x=64..82
            crop.data[y * 110 + 64..y * 110 + 82].fill(20);
        }
        let segs = segment_glyph_tiles(&crop).expect("segments");
        assert_eq!(segs.len(), 3);
        assert_eq!((segs[0].x0, segs[0].x1), (8, 26));
    }
}
