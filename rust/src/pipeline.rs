use crate::det::{
    coalesce_inline_boxes, crop_has_real_contrast, detect_giant_and_spaced_headings, merge_scales,
    merge_vertical_fragments, need_second, order, quad_w_h, split_stuck_with_limit,
    LineDet, Quad,
};
use crate::imgproc::{
    adaptive_threshold_mean_inv, connected_components_8, dilate_rect_bin, fill_convex_or_poly,
    median_f32, morph_open_bin, prepare_active_view, resize_area_u8, rot180_u8, rot90_rgb,
    rot90_u8, GrayImage, RgbImage,
};
use crate::ort_api::{OrtRuntime, Session};
use crate::profile::{load_profile, resolve_model_path, Profile};
use crate::reader::{
    crop_restack_with_rgb, crop_with_rgb, extract_icon_spans, fix_vertical, is_tall,
    resolve_icon_line, CTCRescorer, CodeSpecialist, IconResolveResult, LineChecker, LineReader,
};
use serde::Serialize;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
#[cfg(feature = "table")]
use std::sync::OnceLock;
use std::time::Instant;
use unicode_normalization::UnicodeNormalization;

#[cfg(feature = "seal")]
use crate::seal::{SealJson, SealPlus};

#[cfg(feature = "table")]
use crate::det::quad_center;
#[cfg(feature = "table")]
use crate::imgproc::{resize_bicubic_rgb, resize_bicubic_u8};
#[cfg(feature = "table")]
use crate::table::{finish_tables, rot_pts_flat, TableFinder};

#[inline]
fn loose_char(c: char) -> char {
    match c {
        'O' | '○' => '0',
        '×' => 'X',
        '~' => '-',
        '□' => '口',
        '▲' => 'A',
        '【' => '[',
        '】' => ']',
        _ => c,
    }
}

fn norm_nz(s: &str, loose: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.nfkc() {
        for u in c.to_uppercase() {
            if u.is_whitespace() {
                continue;
            }
            out.push(if loose { loose_char(u) } else { u });
        }
    }
    out
}

#[inline]
fn wn_dash_char(c: char) -> char {
    match c {
        '‐' | '‑' | '‒' | '–' | '—' | '―' | '−' | '─' | '━' => '-',
        '〇' => '○',
        '〜' | '∼' => '~',
        '’' | '‘' => '\'',
        '“' | '”' => '"',
        '\\' => '¥',
        _ => c,
    }
}

fn norm_wn_chars(s: &str, loose: bool) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.nfkc() {
        let m = wn_dash_char(c);
        for u in m.to_uppercase() {
            if u.is_whitespace() {
                continue;
            }
            out.push(if loose { loose_char(u) } else { u });
        }
    }
    out
}

fn text_sim_wn(a: &str, b: &str) -> f32 {
    let ca = norm_wn_chars(a, false);
    let cb = norm_wn_chars(b, false);
    let m = ca.len();
    let n = cb.len();
    if m == 0 && n == 0 {
        return 1.0;
    }
    if ca == cb {
        return 1.0;
    }
    let mut prev = vec![0usize; n + 1];
    let mut cur = vec![0usize; n + 1];
    for &x in &ca {
        cur[0] = 0;
        for (j, &y) in cb.iter().enumerate() {
            cur[j + 1] = if x == y { prev[j] + 1 } else { prev[j + 1].max(cur[j]) };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    ((2.0f64 * prev[n] as f64 / (m + n) as f64) * 1000.0).round() as f32 / 1000.0
}

fn diff_spans(a: &str, b: &str, loose: bool) -> Vec<[usize; 2]> {
    let mut ca = Vec::new();
    let mut idx = Vec::new();
    let mut buf = [0u8; 4];
    for (i, ch) in a.chars().enumerate() {
        let ch_s = ch.encode_utf8(&mut buf);
        for c in norm_wn_chars(ch_s, loose) {
            ca.push(c);
            idx.push(i);
        }
    }
    let sb = norm_wn_chars(b, loose);
    if ca == sb || idx.is_empty() {
        return Vec::new();
    }
    let m = ca.len();
    let n = sb.len();
    // Suffix LCS DP table on char vectors; fallback marks whole line if unexpectedly huge.
    if m.saturating_mul(n) > 1_000_000 {
        return vec![[0, a.chars().count()]];
    }
    let stride = n + 1;
    let mut dp = vec![0u32; (m + 1) * stride];
    for i in (0..m).rev() {
        let row = i * stride;
        let next_row = (i + 1) * stride;
        for j in (0..n).rev() {
            dp[row + j] = if ca[i] == sb[j] {
                dp[next_row + j + 1] + 1
            } else {
                dp[next_row + j].max(dp[row + j + 1])
            };
        }
    }
    let mut matched = Vec::with_capacity(dp[0] as usize);
    let mut i = 0usize;
    let mut j = 0usize;
    while i < m && j < n {
        if ca[i] == sb[j] {
            matched.push((i, j));
            i += 1;
            j += 1;
        } else if dp[(i + 1) * stride + j] >= dp[i * stride + j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    let mut hit = vec![false; idx.iter().copied().max().unwrap_or(0) + 1];
    let mut pi = 0usize;
    let mut pj = 0usize;
    for &(qi, qj) in matched.iter().chain(std::iter::once(&(m, n))) {
        if qi > pi {
            for &pos in &idx[pi..qi] {
                hit[pos] = true;
            }
        } else if qj > pj {
            let pos = idx[pi.saturating_sub(1).min(idx.len() - 1)];
            hit[pos] = true;
        }
        pi = qi + 1;
        pj = qj + 1;
    }
    let mut out: Vec<[usize; 2]> = Vec::new();
    for (pos, &h) in hit.iter().enumerate() {
        if !h {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last[1] == pos {
                last[1] = pos + 1;
                continue;
            }
        }
        out.push([pos, pos + 1]);
    }
    out
}

fn eval_second_agreement(
    final_text: &str,
    sec_text: Option<&str>,
    pre_sim: Option<f32>,
    loose: bool,
    flag_sim: Option<f32>,
) -> (Option<bool>, Option<f32>, Option<Vec<[usize; 2]>>, bool) {
    let Some(b) = sec_text else {
        return (None, None, None, false);
    };
    let ag = norm_nz(final_text, loose) == norm_nz(b, loose);
    let differ = match flag_sim {
        None => !ag,
        Some(th) => pre_sim.map_or(false, |s| s < th),
    };
    let df = diff_spans(final_text, b, loose);
    (Some(ag), pre_sim, Some(df), differ)
}

fn code_full_line_allowed(cspec: &CodeSpecialist, base_txt: &str, code_txt: &str, code_cf: f32) -> bool {
    let base_s = base_txt.trim();
    let code_s = code_txt.trim();
    if code_s.is_empty() {
        return false;
    }
    if base_s.chars().count() <= 2 || code_s.chars().count() <= 2 {
        if code_cf < 0.82 || !code_s.chars().any(|c| c.is_alphanumeric()) {
            return false;
        }
        if !code_s.chars().all(|c| {
            cspec.char_set.contains(&c)
                && ((c.is_ascii()
                    && (c.is_ascii_alphanumeric()
                        || matches!(c, '-' | '_' | '#' | '.' | '/' | ':' | '%' | '$' | '+' | ',')))
                    || base_s.contains(c))
        }) {
            return false;
        }
    }
    true
}

#[derive(Clone, Debug, Serialize)]
pub struct IconJson {
    #[serde(rename = "box")]
    pub box_quad: Quad,
    pub p_icon: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct LineJson {
    #[serde(rename = "box")]
    pub box_quad: Quad,
    pub text: String,
    pub conf: f32,
    pub p_text: f32,
    pub src: &'static str,
    pub kind: &'static str,
    pub script: &'static str,
    pub check: bool,
    pub has_unknown: bool,
    pub unknown_spans: Vec<[usize; 2]>,
    pub p_ok: Option<f32>,
    pub reader: &'static str,
    pub agree: Option<bool>,
    pub sim: Option<f32>,
    pub min_conf: Option<f32>,
    pub diff: Option<Vec<[usize; 2]>>,
    pub vert: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub check_before_merge: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctc: Option<crate::evidence::Trace>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<LineJson>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PageResultJson {
    pub tables: serde_json::Value,
    pub table_info: serde_json::Value,
    pub w: usize,
    pub h: usize,
    pub lines: Vec<LineJson>,
    pub icons: Vec<IconJson>,
    pub side: bool,
    pub up: bool,
    pub profile: String,
    pub route: RouteTagJson,
    pub models_used: BTreeMap<String, String>,
    pub workers: usize,
    pub seals: serde_json::Value,
    pub ms: BTreeMap<String, u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RouteTagJson {
    pub picked: String,
    pub mode: &'static str,
}

#[allow(dead_code)]
pub struct ProfileBundle {
    pub name: String,
    pub profile: Profile,
    pub det: Arc<LineDet>,
    pub read: Arc<LineReader>,
    pub second: Option<Arc<LineReader>>,
    pub second_skip: f32,
    pub chk: Arc<LineChecker>,
    pub code: Option<Arc<CodeSpecialist>>,
    pub rescore: Option<Arc<CTCRescorer>>,
    pub glyph: Option<Arc<crate::glyph_verifier::GlyphVerifier>>,
    pub models_map: BTreeMap<String, String>,
}

#[allow(dead_code)]
pub struct OcrEngine {
    pub ocr_dir: std::path::PathBuf,
    pub rt: Arc<OrtRuntime>,
    pub bundles: HashMap<String, ProfileBundle>,
    #[cfg(feature = "seal")]
    pub seal: Option<Arc<SealPlus>>,
    #[cfg(feature = "table")]
    table_onnx_path: std::path::PathBuf,
    #[cfg(feature = "table")]
    table_finder: OnceLock<Result<Arc<TableFinder>, String>>,
    pub table_enabled_at_boot: bool,
    capture_evidence: bool,
}

fn rel_str(ocr_dir: &Path, p: &Path) -> String {
    p.strip_prefix(ocr_dir)
        .unwrap_or(p)
        .to_string_lossy()
        .replace('\\', "/")
}

fn filter_line_overlap_icons(icons: Vec<IconJson>, lines: &[LineJson]) -> Vec<IconJson> {
    if icons.is_empty() || lines.is_empty() {
        return icons;
    }
    let l_boxes: Vec<[f32; 5]> = lines
        .iter()
        .filter(|o| !o.text.trim().is_empty())
        .map(|o| {
            let lx0 = o.box_quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            let ly0 = o.box_quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
            let lx1 = o.box_quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
            let ly1 = o.box_quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
            let la = ((lx1 - lx0) * (ly1 - ly0)).max(1.0);
            [lx0, ly0, lx1, ly1, la]
        })
        .collect();
    if l_boxes.is_empty() {
        return icons;
    }
    let mut kept = Vec::with_capacity(icons.len());
    for ic in icons {
        let ix0 = ic.box_quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let iy0 = ic.box_quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let ix1 = ic.box_quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let iy1 = ic.box_quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        let ia = ((ix1 - ix0) * (iy1 - iy0)).max(1.0);
        let hit = l_boxes.iter().any(|&[lx0, ly0, lx1, ly1, la]| {
            let iw = (ix1.min(lx1) - ix0.max(lx0)).max(0.0);
            let ih = (iy1.min(ly1) - iy0.max(ly0)).max(0.0);
            (iw * ih) / ia.min(la) >= 0.55
        });
        if !hit {
            kept.push(ic);
        }
    }
    kept
}

#[cfg(feature = "seal")]
fn filter_seal_noise_lines(lines: Vec<LineJson>, seals: &[SealJson]) -> Vec<LineJson> {
    let sure_boxes: Vec<[f32; 4]> = seals
        .iter()
        .filter(|s| s.sure)
        .map(|s| [s.box_px[0] as f32, s.box_px[1] as f32, s.box_px[2] as f32, s.box_px[3] as f32])
        .collect();
    if sure_boxes.is_empty() || lines.is_empty() {
        return lines;
    }
    let mut kept = Vec::with_capacity(lines.len());
    for o in lines {
        if o.text.trim().chars().count() <= 2 && o.conf < 0.86 {
            let lx0 = o.box_quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            let ly0 = o.box_quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
            let lx1 = o.box_quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
            let ly1 = o.box_quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
            let la = ((lx1 - lx0) * (ly1 - ly0)).max(1.0);
            let in_seal = sure_boxes.iter().any(|&[sx0, sy0, sx1, sy1]| {
                let iw = (lx1.min(sx1) - lx0.max(sx0)).max(0.0);
                let ih = (ly1.min(sy1) - ly0.max(sy0)).max(0.0);
                (iw * ih) / la >= 0.85
            });
            if in_seal {
                continue;
            }
        }
        kept.push(o);
    }
    kept
}

#[cfg(feature = "seal")]
fn filter_seal_overlap_icons(icons: Vec<IconJson>, seals: &[SealJson]) -> Vec<IconJson> {
    let sure_boxes: Vec<[f32; 4]> = seals
        .iter()
        .filter(|s| s.sure)
        .map(|s| [s.box_px[0] as f32, s.box_px[1] as f32, s.box_px[2] as f32, s.box_px[3] as f32])
        .collect();
    if sure_boxes.is_empty() || icons.is_empty() {
        return icons;
    }
    let mut kept = Vec::with_capacity(icons.len());
    for ic in icons {
        let lx0 = ic.box_quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let ly0 = ic.box_quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let lx1 = ic.box_quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let ly1 = ic.box_quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        let la = ((lx1 - lx0) * (ly1 - ly0)).max(1.0);
        let in_seal = sure_boxes.iter().any(|&[sx0, sy0, sx1, sy1]| {
            let sa = ((sx1 - sx0) * (sy1 - sy0)).max(1.0);
            let iw = (lx1.min(sx1) - lx0.max(sx0)).max(0.0);
            let ih = (ly1.min(sy1) - ly0.max(sy0)).max(0.0);
            let inter = iw * ih;
            (inter / la >= 0.80) || (inter / sa >= 0.65)
        });
        if !in_seal {
            kept.push(ic);
        }
    }
    kept
}

impl OcrEngine {
    pub fn new(ocr_dir: &Path, profile_names: &[&str], table_flag: bool) -> Result<Self, String> {
        Self::new_with_threads(ocr_dir, profile_names, table_flag, 1)
    }

    pub fn new_with_threads(ocr_dir: &Path, profile_names: &[&str], table_flag: bool, ort_threads: i32) -> Result<Self, String> {
        Self::new_for_run(ocr_dir, profile_names, table_flag, ort_threads, false)
    }

    pub fn new_for_run(ocr_dir: &Path, profile_names: &[&str], table_flag: bool, ort_threads: i32, field_source: bool) -> Result<Self, String> {
        let rt = OrtRuntime::new(None)?;
        let th = ort_threads.max(1);
        let mut sess_cache: HashMap<(String, bool), Arc<Session>> = HashMap::new();
        let mut get_sess = |rel_or_abs: &Path, arena: bool| -> Result<Arc<Session>, String> {
            let key = (rel_or_abs.to_string_lossy().into_owned(), arena);
            if let Some(s) = sess_cache.get(&key) {
                return Ok(s.clone());
            }
            let s = Arc::new(Session::load(rt.clone(), rel_or_abs, th, arena)?);
            sess_cache.insert(key, s.clone());
            Ok(s)
        };

        let mut bundles = HashMap::new();
        let mut default_prof: Option<Profile> = None;
        for &pn in profile_names {
            let prof = load_profile(ocr_dir, pn)?;
            if default_prof.is_none() {
                default_prof = Some(prof.clone());
            }
            let det_rel = prof.detect.model.as_deref().unwrap_or("models/d4_clean/det.onnx");
            let det_p = resolve_model_path(ocr_dir, det_rel);
            let main_rel = prof.read.model_str("main").unwrap_or("models/g4_clean/line_body.onnx");
            let main_p = resolve_model_path(ocr_dir, main_rel);
            let chk_rel = prof.check.model.as_deref().unwrap_or("models/c2_clean/check.onnx");
            let chk_p = resolve_model_path(ocr_dir, chk_rel);

            let det = Arc::new(LineDet::new(get_sess(&det_p, false)?, prof.detect.limit, prof.detect.th));
            let read = Arc::new(LineReader::load(get_sess(&main_p, true)?, &main_p)?);
            let chk = Arc::new(LineChecker { sess: get_sess(&chk_p, true)? });

            let second = if matches!(pn, "commercial" | "commercial_int8") {
                let s_rel = prof.read.model_str("second").unwrap_or("models/comp_clean/line_body.onnx");
                let sp = resolve_model_path(ocr_dir, s_rel);
                if sp.exists() {
                    Some(Arc::new(LineReader::load(get_sess(&sp, true)?, &sp)?))
                } else {
                    None
                }
            } else {
                None
            };

            let code = if let Some(c_rel) = prof.read.model_str("code") {
                let cp = resolve_model_path(ocr_dir, c_rel);
                Some(Arc::new(CodeSpecialist::load(get_sess(&cp, true)?, &cp, 0.985)?))
            } else {
                None
            };
            let rescore = if let Some(r_rel) = prof.read.model_str("rescore") {
                let rp = resolve_model_path(ocr_dir, r_rel);
                let cp = rp.parent().unwrap().join("chars.txt");
                eprintln!("[{pn}] rescore_alpha={} ctc_temp={}", prof.read.rescore_alpha, prof.read.ctc_temp);
                Some(Arc::new(CTCRescorer::load(
                    get_sess(&rp, true)?,
                    &cp,
                    read.chars.clone(),
                    prof.read.rescore_alpha,
                    prof.read.ctc_temp,
                )?))
            } else {
                None
            };

            let glyph = if let Some(g_rel) = prof.read.model_str("glyph") {
                let gp = resolve_model_path(ocr_dir, g_rel);
                if gp.exists() {
                    Some(Arc::new(crate::glyph_verifier::GlyphVerifier::new(
                        get_sess(&gp, true)?,
                        read.chars.clone(),
                    )))
                } else {
                    None
                }
            } else {
                None
            };

            let mut models_map = BTreeMap::new();
            models_map.insert("det".into(), rel_str(ocr_dir, &det_p));
            models_map.insert("main".into(), rel_str(ocr_dir, &main_p));
            models_map.insert("check".into(), rel_str(ocr_dir, &chk_p));
            if second.is_some() {
                if let Some(s_rel) = prof.read.model_str("second") {
                    models_map.insert("second".into(), rel_str(ocr_dir, &resolve_model_path(ocr_dir, s_rel)));
                }
            }
            if let Some(c_rel) = prof.read.model_str("code") {
                models_map.insert("code".into(), rel_str(ocr_dir, &resolve_model_path(ocr_dir, c_rel)));
            }
            if let Some(r_rel) = prof.read.model_str("rescore") {
                models_map.insert("rescore".into(), rel_str(ocr_dir, &resolve_model_path(ocr_dir, r_rel)));
            }
            if glyph.is_some() {
                if let Some(g_rel) = prof.read.model_str("glyph") {
                    models_map.insert("glyph".into(), rel_str(ocr_dir, &resolve_model_path(ocr_dir, g_rel)));
                }
            }

            bundles.insert(
                pn.to_string(),
                ProfileBundle {
                    name: pn.to_string(),
                    profile: prof,
                    det,
                    read,
                    second,
                    second_skip: 0.72,
                    chk,
                    code,
                    rescore,
                    glyph,
                    models_map,
                },
            );
        }

        let dprof = default_prof.ok_or("No profiles loaded")?;
        #[cfg(not(any(feature = "seal", feature = "table")))]
        let _ = dprof;

        #[cfg(feature = "seal")]
        let seal = {
            let s1_p = resolve_model_path(ocr_dir, "models/s1v4/s1.onnx");
            let s2_p = resolve_model_path(ocr_dir, "models/s1v4/s2.onnx");
            if !field_source && s1_p.exists() && s2_p.exists() {
                let s3_rels: Vec<String> = match &dprof.seal.models {
                    Some(serde_json::Value::Array(arr)) => arr
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect(),
                    Some(serde_json::Value::String(s)) => vec![s.clone()],
                    _ => vec![
                        "models/s3_clean/s3.onnx".into(),
                        "models/s3_clean_s1/s3.onnx".into(),
                        "models/s3_clean_border/s3.onnx".into(),
                    ],
                };
                let mut s3_sess = Vec::new();
                let mut s3_desc = Vec::new();
                for rel in &s3_rels {
                    let p = resolve_model_path(ocr_dir, rel);
                    s3_sess.push(get_sess(&p, true)?);
                    s3_desc.push(rel_str(ocr_dir, &p));
                }
                Some(Arc::new(SealPlus::new(
                    get_sess(&s1_p, false)?,
                    get_sess(&s2_p, true)?,
                    s3_sess,
                    dprof.seal.long_side,
                    dprof.seal.p_sure,
                    dprof.seal.p_cand,
                    s3_desc.join(", "),
                )))
            } else {
                None
            }
        };

        #[cfg(feature = "table")]
        let table_onnx_path = {
            let t_rel = dprof
                .table
                .as_ref()
                .and_then(|t| t.model.as_deref())
                .unwrap_or("models/t2/t2.onnx");
            resolve_model_path(ocr_dir, if field_source { "models/field_clean/grid.onnx" } else { t_rel })
        };

        Ok(Self {
            ocr_dir: ocr_dir.to_path_buf(),
            rt,
            bundles,
            #[cfg(feature = "seal")]
            seal,
            #[cfg(feature = "table")]
            table_onnx_path,
            #[cfg(feature = "table")]
            table_finder: OnceLock::new(),
            table_enabled_at_boot: table_flag,
            capture_evidence: field_source || std::env::var("OCR_EVIDENCE").as_deref() == Ok("1"),
        })
    }

    #[cfg(feature = "table")]
    fn get_table_finder(&self) -> Result<&Arc<TableFinder>, String> {
        let res = self.table_finder.get_or_init(|| {
            let s = Arc::new(Session::load(self.rt.clone(), &self.table_onnx_path, 1, false)?);
            Ok(Arc::new(TableFinder::new(s)))
        });
        match res {
            Ok(tf) => Ok(tf),
            Err(e) => Err(e.clone()),
        }
    }

    pub fn run_rgb(
        &self,
        rgb: &RgbImage,
        profile_name: &str,
        do_seal: bool,
        do_table: bool,
        workers_tag: usize,
        default_profile: &str,
    ) -> Result<PageResultJson, String> {
        let b = self
            .bundles
            .get(profile_name)
            .or_else(|| self.bundles.get("commercial"))
            .ok_or("Requested profile not loaded")?;
        let prof = &b.profile;
        let pol = if prof.read.polarity.is_empty() {
            "median"
        } else {
            prof.read.polarity.as_str()
        };

        let t_all = Instant::now();
        let base_tf_long = 1024usize;
        let view = prepare_active_view(rgb, pol, prof.detect.limit.max(1) as usize, base_tf_long);
        let g = &view.work_g;

        let t0 = Instant::now();
        let (mut q, _) = b.det.detect_with_limit(g, prof.detect.up, view.det_limit)?;
        match &prof.detect.two_scale {
            serde_json::Value::String(s) if s == "stuck" => {
                if let Some(sp) = split_stuck_with_limit(&b.det, g, &q, view.det_limit)? {
                    q = sp;
                }
            }
            serde_json::Value::String(s) if s == "auto" => {
                if need_second(g, &q).is_some() {
                    let (q2, _) = b.det.detect_with_limit(g, 2.0, view.det_limit)?;
                    q = merge_scales(&q, &q2);
                }
            }
            serde_json::Value::Bool(true) => {
                let (q2, _) = b.det.detect_with_limit(g, 2.0, view.det_limit)?;
                q = merge_scales(&q, &q2);
            }
            _ => {}
        }
        let allow_vert = !matches!(prof.read.vertical.as_str(), "off" | "none" | "false");
        if !q.is_empty() {
            q = coalesce_inline_boxes(g, &q);
            if allow_vert {
                q = merge_vertical_fragments(g, &q);
            }
        }
        q = detect_giant_and_spaced_headings(&b.det, g, &q)?;
        if !q.is_empty() {
            q.retain(|qq| crop_has_real_contrast(g, qq, 25.0));
        }
        if q.len() >= 2 {
            q = crate::det::dedup_detected_boxes(&q);
        }
        let color_cells_all = if !q.is_empty() && pol == "color" && view.work_rgb.w == g.w && view.work_rgb.h == g.h {
            crate::recognition::refine_color_cells(&view.work_rgb, &mut q)
        } else {
            vec![false; q.len()]
        };
        let ms_det = t0.elapsed().as_secs_f64();

        let empty_page = |ms_det: f64| -> Result<PageResultJson, String> {
            #[cfg(feature = "seal")]
            let (seals_json, ms_seal) = if do_seal {
                if let Some(sp) = &self.seal {
                    let ts = Instant::now();
                    let mut sr: Vec<SealJson> = sp.detect(&view.persp_rgb)?.into_iter().map(Into::into).collect();
                    if view.h_inv.is_some() {
                        for s_it in &mut sr {
                            s_it.box_px = view.map_box_persp_to_orig(s_it.box_px);
                        }
                    }
                    (serde_json::to_value(sr).unwrap(), ts.elapsed().as_secs_f64())
                } else {
                    (serde_json::json!([]), 0.0)
                }
            } else {
                (serde_json::json!([]), 0.0)
            };
            #[cfg(not(feature = "seal"))]
            let (seals_json, ms_seal) = (serde_json::json!([]), 0.0_f64);

            let mut ms = BTreeMap::new();
            ms.insert("OCR 合計".into(), (t_all.elapsed().as_secs_f64() * 1000.0).round() as u64);
            ms.insert("行の検出".into(), (ms_det * 1000.0).round() as u64);
            ms.insert("切り抜き".into(), 0);
            ms.insert("向き・行確認".into(), 0);
            ms.insert("読み取り".into(), 0);
            ms.insert("抽出漏れ補完".into(), 0);
            ms.insert("押印 合計".into(), (ms_seal * 1000.0).round() as u64);
            ms.insert("表の構造".into(), 0);

            let mut models_used = b.models_map.clone();
            #[cfg(feature = "seal")]
            if do_seal {
                if let Some(sp) = &self.seal {
                    models_used.insert("seal".into(), sp.models_desc.clone());
                }
            }
            Ok(PageResultJson {
                tables: serde_json::json!([]),
                table_info: if do_table && self.table_enabled_at_boot && cfg!(feature = "table") {
                    serde_json::json!({"skipped": "no_detections"})
                } else {
                    serde_json::json!({})
                },
                w: rgb.w,
                h: rgb.h,
                lines: Vec::new(),
                icons: Vec::new(),
                side: false,
                up: false,
                profile: profile_name.to_string(),
                route: RouteTagJson {
                    picked: profile_name.to_string(),
                    mode: if profile_name != default_profile { "forced" } else { "fixed" },
                },
                models_used,
                workers: workers_tag,
                seals: seals_json,
                ms,
            })
        };

        if q.is_empty() {
            return empty_page(ms_det);
        }

        let t1 = Instant::now();
        let mut sum_tall = 0.0f32;
        let mut sum_all = 0.0f32;
        for qq in &q {
            let (bw, bh) = quad_w_h(qq);
            let m = bw.max(bh);
            sum_all += m;
            if bh > 1.5 * bw {
                sum_tall += m;
            }
        }
        let rgb_view = &view.work_rgb;
        let mut side = sum_tall > 0.6 * sum_all;
        let w0 = g.w as f32;
        if side && (q.len() <= 4 || (g.h as f32) >= 1.8 * (g.w as f32)) {
            let gr_probe = rot90_u8(g, 1);
            let rr_probe = rot90_rgb(rgb_view, 1);
            let mut c_rot = Vec::new();
            let mut c_upr = Vec::new();
            for qq in q.iter().take(8) {
                let rq = order([
                    [qq[0][1], w0 - 1.0 - qq[0][0]],
                    [qq[1][1], w0 - 1.0 - qq[1][0]],
                    [qq[2][1], w0 - 1.0 - qq[2][0]],
                    [qq[3][1], w0 - 1.0 - qq[3][0]],
                ]);
                if let Some(cr) = crop_with_rgb(&gr_probe, &rq, pol, true, Some(&rr_probe)) {
                    c_rot.push(cr);
                }
                if let Some(cu) = crop_restack_with_rgb(g, qq, pol, Some(rgb_view))
                    .or_else(|| crop_with_rgb(g, qq, pol, true, Some(rgb_view)))
                {
                    c_upr.push(cu);
                }
            }
            if !c_rot.is_empty() && !c_upr.is_empty() {
                let rr = b.read.run(&c_rot, false, 0)?;
                let ru = b.read.run(&c_upr, false, 0)?;
                let mr = rr.iter().map(|o| o.conf).sum::<f32>() / rr.len() as f32;
                let mu = ru.iter().map(|o| o.conf).sum::<f32>() / ru.len() as f32;
                if mu >= mr + 0.04 {
                    side = false;
                }
            }
        }

        let (g_or, rgb_or, r_quads): (Cow<'_, GrayImage>, Cow<'_, RgbImage>, Vec<Quad>) = if side {
            let gr = rot90_u8(g, 1);
            let rrgb = rot90_rgb(rgb_view, 1);
            let rq = q
                .iter()
                .map(|qq| {
                    order([
                        [qq[0][1], w0 - 1.0 - qq[0][0]],
                        [qq[1][1], w0 - 1.0 - qq[1][0]],
                        [qq[2][1], w0 - 1.0 - qq[2][0]],
                        [qq[3][1], w0 - 1.0 - qq[3][0]],
                    ])
                })
                .collect();
            (Cow::Owned(gr), Cow::Owned(rrgb), rq)
        } else {
            (Cow::Borrowed(g), Cow::Borrowed(rgb_view), q.clone())
        };
        let sp = prof.read.vertical == "restack";
        let mut keep = Vec::new();
        let mut cs = Vec::new();
        let mut color_cells = Vec::new();
        for (idx, qq) in r_quads.iter().enumerate() {
            if let Some(mut c) = crop_with_rgb(&g_or, qq, pol, sp, Some(&rgb_or)) {
                if pol == "color" {
                    if let Some(uf) = crate::recognition::unframe_cell(&c) {
                        c = uf;
                    }
                }
                keep.push(idx);
                cs.push(c);
                color_cells.push(color_cells_all.get(idx).copied().unwrap_or(false));
            }
        }
        let ms_crop = t1.elapsed().as_secs_f64();

        if cs.is_empty() {
            return empty_page(ms_det);
        }

        let t2 = Instant::now();
        let (mut p_chk, mut ex_chk, mut ic_probs) = b.chk.check_with_icons(&cs)?;
        let wt: Vec<f32> = cs.iter().map(|c| c.w as f32).collect();
        let tall_flags: Vec<bool> = (0..cs.len()).map(|k| is_tall(&r_quads[keep[k]])).collect();
        let any_horiz = tall_flags.iter().any(|&t| !t);
        let vote_m: Vec<bool> = if any_horiz {
            tall_flags.iter().map(|&t| !t).collect()
        } else {
            vec![true; cs.len()]
        };
        let mut sum_dn = 0.0f32;
        let mut sum_up = 0.0f32;
        let mut n_vote = 0usize;
        for k in 0..cs.len() {
            if vote_m[k] {
                sum_dn += p_chk[k][1] * wt[k];
                sum_up += p_chk[k][0] * wt[k];
                n_vote += 1;
            }
        }
        let mut up = sum_dn > sum_up;
        if up && n_vote <= 4 && n_vote > 0 {
            let c0: Vec<GrayImage> = (0..cs.len()).filter(|&k| vote_m[k]).map(|k| cs[k].clone()).collect();
            let c1: Vec<GrayImage> = c0.iter().map(rot180_u8).collect();
            let r0 = b.read.run(&c0, false, 0)?;
            let r1 = b.read.run(&c1, false, 0)?;
            let m0 = r0.iter().map(|o| o.conf).sum::<f32>() / r0.len() as f32;
            let m1 = r1.iter().map(|o| o.conf).sum::<f32>() / r1.len() as f32;
            if m0 >= m1 {
                up = false;
            }
        }
        if up {
            cs = cs.into_iter().map(|c| rot180_u8(&c)).collect();
            for p in &mut p_chk {
                p.swap(0, 1);
            }
        }

        let mut fl = vec![false; cs.len()];
        let horiz_idx: Vec<usize> = (0..cs.len()).filter(|&k| !tall_flags[k]).collect();
        if prof.check.flip <= 1.0 && horiz_idx.len() >= 2 {
            let cy: Vec<f32> = horiz_idx
                .iter()
                .map(|&k| {
                    let qq = &r_quads[keep[k]];
                    0.25 * (qq[0][1] + qq[1][1] + qq[2][1] + qq[3][1])
                })
                .collect();
            let hs: Vec<f32> = horiz_idx.iter().map(|&k| quad_w_h(&r_quads[keep[k]]).1).collect();
            let hh = median_f32(&hs).max(8.0);
            let denom = 2.0 * (4.0 * hh) * (4.0 * hh);
            let d: Vec<f32> = horiz_idx
                .iter()
                .map(|&k| (p_chk[k][1] - p_chk[k][0]) * wt[k].sqrt())
                .collect();
            for (li, &k) in horiz_idx.iter().enumerate() {
                let mut vote = 0.0f32;
                for lj in 0..horiz_idx.len() {
                    let dy = cy[li] - cy[lj];
                    vote += (-dy * dy / denom).exp() * d[lj];
                }
                if vote > 0.0 && p_chk[k][0] < prof.check.flip && p_chk[k][1] > p_chk[k][0] {
                    cs[k] = rot180_u8(&cs[k]);
                    p_chk[k].swap(0, 1);
                    fl[k] = true;
                }
            }
        }

        // Independent orientation selection & spurious vertical noise suppression for tall boxes
        let mut vert = vec![false; cs.len()];
        if !allow_vert && horiz_idx.len() >= 2 {
            for k in 0..cs.len() {
                if tall_flags[k] {
                    p_chk[k][2] = 1.0;
                }
            }
        }
        let mut tall_idx: Vec<usize> = if allow_vert {
            (0..cs.len()).filter(|&k| tall_flags[k]).collect()
        } else {
            Vec::new()
        };
        if !tall_idx.is_empty() && horiz_idx.len() >= 2 {
            let mut valid_tall = Vec::with_capacity(tall_idx.len());
            for &k in &tall_idx {
                let (tw_k, th_k) = quad_w_h(&r_quads[keep[k]]);
                if tw_k < 11.0 || th_k > 14.0 * tw_k.max(1.0) {
                    p_chk[k][2] = 1.0;
                    continue;
                }
                valid_tall.push(k);
            }
            tall_idx = valid_tall;
        }
        if !tall_idx.is_empty() {
            let rot_orig: Vec<GrayImage> = tall_idx.iter().map(|&k| cs[k].clone()).collect();
            let o_orig = b.read.run(&rot_orig, false, 0)?;
            let mut rot_flip_map: HashMap<usize, (GrayImage, String, f32)> = HashMap::new();
            let mut flip_sub_i = Vec::new();
            let mut flip_sub_im = Vec::new();
            for (i_t, &k) in tall_idx.iter().enumerate() {
                if p_chk[k][1] > p_chk[k][0] - 0.10 || o_orig[i_t].conf < 0.86 || o_orig[i_t].text.is_empty() {
                    flip_sub_i.push(i_t);
                    flip_sub_im.push(rot180_u8(&cs[k]));
                }
            }
            if !flip_sub_im.is_empty() {
                let o_flip = b.read.run(&flip_sub_im, false, 0)?;
                for ((i_t, im_f), fo) in flip_sub_i.into_iter().zip(flip_sub_im.into_iter()).zip(o_flip.into_iter()) {
                    rot_flip_map.insert(i_t, (im_f, fo.text, fo.conf));
                }
            }

            let mut rst_map: HashMap<usize, (GrayImage, [f32; 3], [f32; 4], Vec<f32>, String, f32)> = HashMap::new();
            if sp {
                let mut rst_k = Vec::new();
                let mut rst_im = Vec::new();
                for &k in &tall_idx {
                    if let Some(mut ar) = crop_restack_with_rgb(&g_or, &r_quads[keep[k]], pol, Some(&rgb_or)) {
                        if up {
                            ar = rot180_u8(&ar);
                        }
                        rst_k.push(k);
                        rst_im.push(ar);
                    }
                }
                if !rst_im.is_empty() {
                    let (p_rst, ex_rst, ic_rst) = b.chk.check_with_icons(&rst_im)?;
                    let r_rst = b.read.run(&rst_im, false, 0)?;
                    for (((k, ar), pr), ((er, icr), ro)) in rst_k
                        .into_iter()
                        .zip(rst_im.into_iter())
                        .zip(p_rst.into_iter())
                        .zip(ex_rst.into_iter().zip(ic_rst.into_iter()).zip(r_rst.into_iter()))
                    {
                        rst_map.insert(k, (ar, pr, er, icr, ro.text, ro.conf));
                    }
                }
            }

            let is_serial_like = |s: &str| -> bool {
                let ns: Vec<char> = s.chars().filter(|c| !c.is_whitespace()).collect();
                if ns.is_empty() {
                    return false;
                }
                let ok = ns
                    .iter()
                    .filter(|&&c| c.is_ascii() && (c.is_ascii_alphanumeric() || "-_#./:".contains(c)))
                    .count();
                ok >= (6 * ns.len()) / 10
            };

            for (i_t, &k) in tall_idx.iter().enumerate() {
                let sc_orig = if !o_orig[i_t].text.is_empty() {
                    o_orig[i_t].conf + 0.28 * (p_chk[k][0] - p_chk[k][1])
                } else {
                    -1.0
                };
                let mut best_rot_cf = o_orig[i_t].conf;
                let mut best_rot_txt = o_orig[i_t].text.clone();
                if let Some((im_f, tx_f, cf_f)) = rot_flip_map.remove(&i_t) {
                    let sc_flip = if !tx_f.is_empty() {
                        cf_f + 0.28 * (p_chk[k][1] - p_chk[k][0])
                    } else {
                        -1.0
                    };
                    if sc_flip > sc_orig && (p_chk[k][1] > p_chk[k][0] || cf_f > o_orig[i_t].conf + 0.08) {
                        cs[k] = im_f;
                        p_chk[k].swap(0, 1);
                        fl[k] = !fl[k];
                        best_rot_cf = cf_f;
                        best_rot_txt = tx_f;
                    }
                }
                if let Some((r_img, r_p, r_ex, r_ic, r_txt, r_cf)) = rst_map.remove(&k) {
                    let rot_serial = is_serial_like(&best_rot_txt);
                    let eff_rot_cf = if rot_serial || (best_rot_cf >= 0.86 && p_chk[k][0] >= 0.55) || horiz_idx.len() < 2 {
                        best_rot_cf
                    } else {
                        best_rot_cf - 0.14
                    };
                    if !r_txt.is_empty() && r_cf > eff_rot_cf {
                        cs[k] = r_img;
                        p_chk[k] = r_p;
                        ex_chk[k] = r_ex;
                        ic_probs[k] = r_ic;
                        vert[k] = true;
                    }
                }
                if horiz_idx.len() >= 2 && !vert[k] {
                    let rot_serial = is_serial_like(&best_rot_txt);
                    if !((rot_serial && best_rot_cf >= 0.76) || (best_rot_cf >= 0.86 && p_chk[k][0] >= 0.55)) {
                        p_chk[k][2] = p_chk[k][2].max(0.96);
                    }
                }
            }
        }
        for k in 0..cs.len() {
            if !vert[k] && (up ^ fl[k]) && !ic_probs[k].is_empty() {
                ic_probs[k].reverse();
            }
        }
        let ms_orient = t2.elapsed().as_secs_f64();

        let kept_quads: Vec<Quad> = keep.iter().map(|&k| r_quads[k]).collect();
        let back_pt = |pt: [f32; 2]| -> [f32; 2] {
            if side {
                [w0 - 1.0 - pt[1], pt[0]]
            } else {
                pt
            }
        };
        let want_topk = if b.rescore.is_some() { 4 } else { 0 };

        let (mres, (rec_res, seal_res)) = rayon::join(
            || {
                let tm = Instant::now();
                let r = b.read.run(&cs, false, want_topk);
                (r, tm.elapsed().as_secs_f64())
            },
            || {
                rayon::join(
                    || {
                        let tr = Instant::now();
                        let res = recover_residual(
                            &g_or,
                            Some(&rgb_or),
                            &kept_quads,
                            up,
                            pol,
                            sp,
                            &back_pt,
                            &b.chk,
                            &b.read,
                            prof.check.accept,
                            prof.check.p_hand,
                            prof.check.drop,
                            prof.check.drop_conf,
                            self.capture_evidence,
                        );
                        (res, tr.elapsed().as_secs_f64())
                    },
                    || {
                        #[cfg(feature = "seal")]
                        {
                            if do_seal {
                                if let Some(sp_m) = &self.seal {
                                    let ts = Instant::now();
                                    let sr = sp_m.oriented(&view.persp_rgb, side, up).map(|v| {
                                        v.into_iter()
                                            .map(|mut s| {
                                                if view.h_inv.is_some() {
                                                    s.box_px = view.map_box_persp_to_orig(s.box_px);
                                                }
                                                SealJson::from(s)
                                            })
                                            .collect::<Vec<_>>()
                                    });
                                    return (Some(sr), ts.elapsed().as_secs_f64());
                                }
                            }
                            (None::<Result<Vec<SealJson>, String>>, 0.0)
                        }
                        #[cfg(not(feature = "seal"))]
                        {
                            let _ = (do_seal, rgb, side, up);
                            (None::<Result<Vec<serde_json::Value>, String>>, 0.0)
                        }
                    },
                )
            },
        );
        let (main_outs, ms_read) = (mres.0?, mres.1);
        let ((rec_raw, mut rec_icons), ms_rec) = (rec_res.0?, rec_res.1);
        #[cfg(feature = "seal")]
        let (seals_vec, ms_seal) = match seal_res.0 {
            Some(sr) => (sr?, seal_res.1),
            None => (Vec::new(), 0.0),
        };
        #[cfg(feature = "seal")]
        let seals_json = serde_json::to_value(&seals_vec).unwrap();
        #[cfg(not(feature = "seal"))]
        let (seals_json, ms_seal) = {
            let _ = seal_res;
            (serde_json::json!([]), 0.0_f64)
        };

        let mut good = Vec::new();
        let mut rd: Vec<String> = Vec::new();
        let mut cf: Vec<f32> = Vec::new();
        let mut mc: Vec<f32> = Vec::new();
        let mut who: Vec<&'static str> = Vec::new();
        let mut topks = Vec::new();
        let mut raw_ids_cur: Vec<Vec<usize>> = Vec::new();
        let mut raw_probs_cur: Vec<Vec<f32>> = Vec::new();

        let mut bad_m = vec![false; main_outs.len()];
        for (k, mo) in main_outs.iter().enumerate() {
            if (p_chk[k][2] >= prof.check.drop && mo.conf < prof.check.drop_conf)
                || (!ic_probs[k].is_empty() && p_chk[k][2] >= 0.62 && mo.text.trim().chars().count() <= 2 && mo.conf < 0.85)
            {
                bad_m[k] = true;
            }
        }
        if main_outs.len() >= 4 {
            let b_k: Vec<[f32; 4]> = (0..main_outs.len()).map(|k| crate::det::quad_bbox(&q[keep[k]])).collect();
            let hs_k: Vec<f32> = b_k.iter().map(|bb| bb[3] - bb[1]).collect();
            let areas_k: Vec<f32> = b_k.iter().map(|bb| ((bb[2] - bb[0]) * (bb[3] - bb[1])).max(1.0)).collect();
            let med_hk = median_f32(&hs_k);
            let hi_idx: Vec<usize> = (0..main_outs.len())
                .filter(|&m| !bad_m[m] && main_outs[m].conf >= 0.85)
                .collect();
            if hi_idx.len() >= 2 {
                for k in 0..main_outs.len() {
                    if bad_m[k] || vert[k] || main_outs[k].conf >= 0.62 || hs_k[k] < 1.75 * med_hk {
                        continue;
                    }
                    let [bx0, by0, bx1, by1] = b_k[k];
                    let mut n_in = 0usize;
                    for &m in &hi_idx {
                        if m == k || areas_k[m] >= 0.55 * areas_k[k] {
                            continue;
                        }
                        let iw = (bx1.min(b_k[m][2]) - bx0.max(b_k[m][0])).max(0.0);
                        let ih = (by1.min(b_k[m][3]) - by0.max(b_k[m][1])).max(0.0);
                        if iw * ih >= 0.75 * areas_k[m] {
                            n_in += 1;
                            if n_in >= 2 {
                                bad_m[k] = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        let dup_m = dedup_after_main(&q, &keep, &p_chk, &main_outs, &vert, &bad_m);

        for (k, mo) in main_outs.iter().enumerate() {
            if bad_m[k] || dup_m[k] {
                continue;
            }
            let text = if vert[k] && !mo.text.is_empty() {
                fix_vertical(&mo.text)
            } else {
                mo.text.clone()
            };
            let mut min_c = 1.0f32;
            let mut any_nb = false;
            for (&cid, &pr) in mo.raw_ids.iter().zip(mo.raw_probs.iter()) {
                if cid > 0 {
                    any_nb = true;
                    if pr < min_c {
                        min_c = pr;
                    }
                }
            }
            good.push(k);
            rd.push(text);
            cf.push(mo.conf);
            mc.push(if any_nb { (min_c * 1000.0).round() / 1000.0 } else { 0.0 });
            who.push("main");
            topks.push(mo.topk.clone());
            raw_ids_cur.push(mo.raw_ids.clone());
            raw_probs_cur.push(mo.raw_probs.clone());
        }

        // Selective FP32 complementary-reader pure neural confidence arbitration (retaining r2 & pre-merge sim for agree/diff/check)
        let mut r2: Vec<Option<String>> = vec![None; good.len()];
        let mut r2_raw: Vec<Option<(Vec<usize>, Vec<f32>)>> = vec![None; good.len()];
        let mut r2_conf: Vec<f32> = vec![0.0; good.len()];
        let mut sm: Vec<Option<f32>> = vec![None; good.len()];
        if let Some(sec_reader) = &b.second {
            let mut need_j = Vec::new();
            let mut need_crops = Vec::new();
            for (j, &k) in good.iter().enumerate() {
                let want_gap = pol == "color" && !vert[k] && crate::recognition::ink_gap(&rd[j], &raw_ids_cur[j], &cs[k]).is_some();
                if want_gap
                    || crate::reader::want_fp32_second(
                        &rd[j],
                        cf[j],
                        mc[j],
                        b.second_skip,
                        Some((&raw_ids_cur[j], &raw_probs_cur[j])),
                    )
                {
                    need_j.push(j);
                    need_crops.push(cs[k].clone());
                }
            }
            if !need_crops.is_empty() {
                let sec_outs = sec_reader.run(&need_crops, false, 0)?;
                for (j, so) in need_j.into_iter().zip(sec_outs) {
                    let k = good[j];
                    let sec_text = if vert[k] && !so.text.is_empty() {
                        fix_vertical(&so.text)
                    } else {
                        so.text
                    };
                    let s_val = text_sim_wn(&rd[j], &sec_text);
                    r2[j] = Some(sec_text);
                    r2_conf[j] = so.conf;
                    r2_raw[j] = Some((so.raw_ids, so.raw_probs));
                    sm[j] = Some(s_val);
                }
            }
        }

        if let Some(rs) = &b.rescore {
            if !good.is_empty() {
                let tk_use: Vec<Option<Vec<crate::reader::TopKItem>>> = (0..good.len())
                    .map(|j| if who[j] == "main" { topks[j].clone() } else { None })
                    .collect();
                rd = rs.rescore_lines(&rd, &tk_use)?;
            }
        }

        if b.second.is_some() {
            for (j, &k) in good.iter().enumerate() {
                let (Some(ref sec_text), Some((ref s_ids, ref s_prs))) = (&r2[j], &r2_raw[j]) else {
                    continue;
                };
                if sec_text.is_empty() {
                    continue;
                }
                let mut min_s = 1.0f32;
                let mut any_s = false;
                for (&cid, &pr) in s_ids.iter().zip(s_prs.iter()) {
                    if cid > 0 {
                        any_s = true;
                        if pr < min_s {
                            min_s = pr;
                        }
                    }
                }
                let mc_sec = if any_s { min_s } else { 0.0 };
                let recovered = if pol == "color" && !vert[k] {
                    crate::recognition::recover_gap(&rd[j], &raw_ids_cur[j], &cs[k], sec_text, s_ids, s_prs)
                } else {
                    None
                };
                if let Some(rec_txt) = recovered {
                    rd[j] = rec_txt;
                    cf[j] = r2_conf[j];
                    mc[j] = (mc_sec * 1000.0).round() / 1000.0;
                    who[j] = "second";
                    topks[j] = None;
                    raw_ids_cur[j] = s_ids.clone();
                    raw_probs_cur[j] = s_prs.clone();
                } else if let Some((new_txt, new_cf, new_mc, used_full_sec)) = crate::reader::arbitrate_fp32_second(
                    &rd[j],
                    cf[j],
                    mc[j],
                    Some((&raw_ids_cur[j], &raw_probs_cur[j])),
                    sec_text,
                    r2_conf[j],
                    mc_sec,
                    Some((s_ids, s_prs)),
                ) {
                    rd[j] = new_txt;
                    cf[j] = new_cf;
                    mc[j] = (new_mc * 1000.0).round() / 1000.0;
                    who[j] = "second";
                    topks[j] = None;
                    if used_full_sec {
                        raw_ids_cur[j] = s_ids.clone();
                        raw_probs_cur[j] = s_prs.clone();
                    }
                }
            }
        }

        if let Some(cspec) = &b.code {
            let mut code_idx = Vec::new();
            let mut span_jobs: Vec<(usize, usize, usize, Vec<char>, Vec<f32>, GrayImage)> = Vec::new();
            for (j, &k) in good.iter().enumerate() {
                if !matches!(who[j], "main" | "hard" | "second") || vert[k] {
                    continue;
                }
                if cspec.eligible(&rd[j], mc[j]) && !rd[j].contains('/') && !rd[j].contains(':') {
                    code_idx.push(j);
                } else if !rd[j].chars().all(|c| cspec.span_set.contains(&c)) {
                    for (a_i, b_i, sub_c, probs_c, pad_im) in
                        cspec.extract_subspans(&rd[j], &raw_ids_cur[j], &raw_probs_cur[j], &cs[k])
                    {
                        span_jobs.push((j, a_i, b_i, sub_c, probs_c, pad_im));
                    }
                }
            }
            let n_full = code_idx.len();
            if n_full > 0 || !span_jobs.is_empty() {
                let mut all_crops = Vec::with_capacity(n_full + span_jobs.len());
                for &j in &code_idx {
                    all_crops.push(cs[good[j]].clone());
                }
                for job in &span_jobs {
                    all_crops.push(job.5.clone());
                }
                let c_outs = cspec.read.run(&all_crops, false, 0)?;
                for (&j, co) in code_idx.iter().zip(c_outs.iter().take(n_full)) {
                    if !code_full_line_allowed(cspec, &rd[j], &co.text, co.conf) {
                        continue;
                    }
                    let has_a = rd[j].chars().any(|c| c.is_ascii_alphabetic());
                    let thr_cf = if has_a { cf[j] - 0.02 } else { cf[j] + 0.005 };
                    if co.conf >= thr_cf {
                        if rd[j].contains(',') && co.text.contains('.') && rd[j].replace(',', ".") == co.text {
                            continue;
                        }
                        if rd[j].contains('¥')
                            && !co.text.contains('¥')
                            && co.text.chars().count() == rd[j].chars().count()
                        {
                            continue;
                        }
                        rd[j] = co.text.clone();
                        cf[j] = co.conf;
                        who[j] = "code";
                        raw_ids_cur[j] = co.raw_ids.clone();
                        raw_probs_cur[j] = co.raw_probs.clone();
                    }
                }
                if !span_jobs.is_empty() {
                    let mut by_line: HashMap<usize, Vec<(usize, usize, Vec<char>)>> = HashMap::new();
                    for ((j, a_i, b_i, sub_c, probs_c, _), co) in
                        span_jobs.into_iter().zip(c_outs.into_iter().skip(n_full))
                    {
                        let l_txt = rd[j].chars().count();
                        let rep = CodeSpecialist::apply_subspan(
                            &sub_c,
                            &probs_c,
                            &co.text,
                            co.conf,
                            a_i > 0,
                            b_i < l_txt,
                        );
                        if rep != sub_c {
                            by_line.entry(j).or_default().push((a_i, b_i, rep));
                        }
                    }
                    for (j, mut edits) in by_line {
                        let mut cur_chars: Vec<char> = rd[j].chars().collect();
                        edits.sort_by_key(|e| e.0);
                        for (a_i, b_i, rep) in edits.into_iter().rev() {
                            cur_chars.splice(a_i..b_i, rep);
                        }
                        rd[j] = cur_chars.into_iter().collect();
                        who[j] = "code";
                    }
                }
            }
        }

        let mut det_icons: Vec<IconJson> = Vec::new();
        for k in 0..main_outs.len() {
            if !bad_m[k] || vert[k] || cs[k].w > 240 || ic_probs[k].is_empty() {
                continue;
            }
            let qb = q[keep[k]];
            let min_x = qb.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            let max_x = qb.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
            let min_y = qb.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
            let max_y = qb.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
            let bw_b = max_x - min_x;
            let bh_b = max_y - min_y;
            let asp_b = bw_b / bh_b.max(1.0);
            if bh_b < 10.0 || !(0.35..=6.5).contains(&asp_b) {
                continue;
            }
            let sp_b = extract_icon_spans(&cs[k], &ic_probs[k]);
            let span_sum: usize = sp_b.iter().map(|&(a, b_px, _, _)| b_px.saturating_sub(a)).sum();
            let peak = sp_b.iter().map(|s| s.2).fold(0.0f32, f32::max);
            if !sp_b.is_empty()
                && peak >= 0.92
                && crop_has_real_contrast(&g_or, &r_quads[keep[k]], 48.0)
                && (span_sum as f32) >= 0.50 * (cs[k].w as f32)
            {
                let rbox = [
                    [(qb[0][0] * 10.0).round() / 10.0, (qb[0][1] * 10.0).round() / 10.0],
                    [(qb[1][0] * 10.0).round() / 10.0, (qb[1][1] * 10.0).round() / 10.0],
                    [(qb[2][0] * 10.0).round() / 10.0, (qb[2][1] * 10.0).round() / 10.0],
                    [(qb[3][0] * 10.0).round() / 10.0, (qb[3][1] * 10.0).round() / 10.0],
                ];
                det_icons.push(IconJson {
                    box_quad: rbox,
                    p_icon: (peak * 1000.0).round() / 1000.0,
                });
            }
        }

        if let Some(gv) = &b.glyph {
            if !good.is_empty() {
                let crops_g: Vec<&GrayImage> = good.iter().map(|&k| &cs[k]).collect();
                let sec_g: Vec<Option<&str>> = r2.iter().map(|o| o.as_deref()).collect();
                let vert_g: Vec<bool> = good.iter().map(|&k| vert[k]).collect();
                let bhs_g: Vec<f32> = good.iter().map(|&k| quad_w_h(&r_quads[keep[k]]).1).collect();
                gv.verify_page_lines(&mut rd, &raw_ids_cur, &raw_probs_cur, &crops_g, &sec_g, &vert_g, &bhs_g)?;
            }
        }

        let mut det_lines = Vec::new();
        for (j, &k) in good.iter().enumerate() {
            let qb = q[keep[k]];
            let rbox = [
                [(qb[0][0] * 10.0).round() / 10.0, (qb[0][1] * 10.0).round() / 10.0],
                [(qb[1][0] * 10.0).round() / 10.0, (qb[1][1] * 10.0).round() / 10.0],
                [(qb[2][0] * 10.0).round() / 10.0, (qb[2][1] * 10.0).round() / 10.0],
                [(qb[3][0] * 10.0).round() / 10.0, (qb[3][1] * 10.0).round() / 10.0],
            ];
            if pol == "color" && who[j] == "main" && !vert[k] {
                if let (Some(sec_txt), Some((s_ids, s_prs))) = (r2[j].as_deref(), r2_raw[j].as_ref()) {
                    crate::recognition::mask_disagreement(
                        &mut rd[j],
                        &raw_ids_cur[j],
                        &raw_probs_cur[j],
                        sec_txt,
                        s_ids,
                        s_prs,
                    );
                }
            }
            let is_hand = ex_chk[k][0] >= prof.check.p_hand;
            let cell_txt = crate::recognition::is_protected_color_cell_text(
                color_cells.get(k).copied().unwrap_or(false),
                &rd[j],
                cf[j],
            );
            let ic_slice: &[f32] = if cell_txt { &[] } else { &ic_probs[k] };
            let (final_text, has_unknown, unknown_spans) = match resolve_icon_line(&rd[j], &raw_ids_cur[j], &raw_probs_cur[j], &cs[k], ic_slice, is_hand, Some(b.chk.as_ref())) {
                IconResolveResult::IconOnly { p_icon } => {
                    det_icons.push(IconJson {
                        box_quad: rbox,
                        p_icon: (p_icon * 1000.0).round() / 1000.0,
                    });
                    continue;
                }
                IconResolveResult::Line {
                    text,
                    has_unknown,
                    unknown_spans,
                } => (text, has_unknown, unknown_spans),
            };
            if vert[k] && vert.iter().filter(|&&vf| !vf).count() >= 2 {
                let min_v_cf = if final_text.trim().chars().count() <= 2 { 0.85 } else { 0.76 };
                if cf[j] < min_v_cf || (1.0 - p_chk[k][2]) < 0.45 {
                    continue;
                }
            }
            if final_text.is_empty()
                || !LineChecker::filter(
                    &final_text,
                    cf[j],
                    1.0 - p_chk[k][2],
                    has_unknown,
                    prof.check.drop,
                    prof.check.drop_conf,
                    !ic_probs[k].is_empty(),
                )
            {
                continue;
            }
            let script = if ex_chk[k][1] >= ex_chk[k][2] && ex_chk[k][1] >= ex_chk[k][3] {
                "日本語"
            } else if ex_chk[k][2] >= ex_chk[k][3] {
                "英数字"
            } else {
                "その他"
            };
            let (agree, sim, diff, is_differ) = eval_second_agreement(
                &final_text,
                r2[j].as_deref(),
                sm[j],
                prof.check.loose,
                prof.check.flag_sim,
            );
            det_lines.push(LineJson {
                box_quad: rbox,
                text: final_text,
                conf: (cf[j] * 1000.0).round() / 1000.0,
                p_text: ((1.0 - p_chk[k][2]) * 1000.0).round() / 1000.0,
                src: "det",
                kind: if is_hand { "手書き" } else { "印字" },
                script,
                check: cf[j] < prof.check.flag_conf || is_differ || is_hand || ex_chk[k][3] >= 0.5 || has_unknown,
                has_unknown,
                unknown_spans,
                p_ok: None,
                reader: who[j],
                agree,
                sim,
                min_conf: Some(mc[j]),
                diff,
                vert: vert[k],
                check_before_merge: None,
                ctc: self.capture_evidence.then(|| {
                    crate::evidence::trace(&main_outs[k], &b.read.chars, r2[j].as_deref())
                }),
                alternatives: Vec::new(),
            });
        }

        let filtered_rec = filter_dup_rec(&det_lines, rec_raw);
        let ms_ocr = t_all.elapsed().as_secs_f64();

        let mut all_lines = det_lines;
        all_lines.extend(filtered_rec);
        all_lines = dedup_output_lines(all_lines);
        let mut all_icons = det_icons;
        all_icons.append(&mut rec_icons);

        let use_table = do_table && self.table_enabled_at_boot;
        let tab_use_full = view.is_active && (view.ys_scale - 1.0).abs() < 1e-3 && view.up_s <= 1.12;
        if tab_use_full {
            for o in &mut all_lines {
                o.box_quad = view.map_quad_to_persp(&o.box_quad);
            }
            for ic in &mut all_icons {
                ic.box_quad = view.map_quad_to_persp(&ic.box_quad);
            }
        }

        #[cfg(feature = "table")]
        let (mut tabs_vec, table_info_json, ms_tab) = if use_table {
            let tt = Instant::now();
            let tf = self.get_table_finder()?;
            let k_rot = usize::from(side) + if up { 2 } else { 0 };
            let (raw_tables, g_tab, tinfo, g_read, c_or, cur_w, cur_h, cur_ys) = if tab_use_full {
                let g_page = view.persp_rgb.to_gray();
                let (rt, gt, ti) = tf.oriented_with_long(&g_page, side, up, base_tf_long.max(1024))?;
                let gr = if k_rot > 0 { rot90_u8(&view.persp_g, k_rot) } else { view.persp_g.clone() };
                let cr = if k_rot > 0 { rot90_rgb(&view.persp_rgb, k_rot) } else { view.persp_rgb.clone() };
                (rt, gt, ti, gr, cr, view.persp_g.w, view.persp_g.h, 1.0f32)
            } else {
                let g_page = view.work_rgb.to_gray();
                let (rt, gt, ti) = tf.oriented_with_long(&g_page, side, up, view.tf_long)?;
                let gr = if k_rot > 0 { rot90_u8(g, k_rot) } else { g.clone() };
                let cr = if k_rot > 0 { rot90_rgb(&view.work_rgb, k_rot) } else { view.work_rgb.clone() };
                (rt, gt, ti, gr, cr, g.w, g.h, view.ys_scale)
            };

            let ol_input: Vec<(Quad, String, f32)> = reading_order_oriented(&all_lines, side, up, cur_w, cur_h)
                .iter()
                .map(|o| {
                    let rpts = rot_pts_flat(&o.box_quad, k_rot, cur_w, cur_h);
                    ([rpts[0], rpts[1], rpts[2], rpts[3]], o.text.clone(), o.conf)
                })
                .collect();
            let (mut tabs, rec_tab) = finish_tables(
                &raw_tables,
                &g_tab,
                &g_read,
                cur_w,
                cur_h,
                &ol_input,
                side,
                up,
                Some(&b.read),
                pol,
                b.code.as_deref(),
                cur_ys,
                Some(&c_or),
                b.second.as_deref(),
                b.rescore.as_deref(),
                self.capture_evidence,
            )?;
            for (q_back, txt, cval, trace) in rec_tab {
                let txt_u = txt.replace('□', "■");
                let unk_sp: Vec<[usize; 2]> = txt_u
                    .chars()
                    .enumerate()
                    .filter_map(|(ci, ch)| if ch == '■' { Some([ci, ci + 1]) } else { None })
                    .collect();
                let has_unk = !unk_sp.is_empty();
                all_lines.push(LineJson {
                    box_quad: q_back,
                    text: txt_u,
                    conf: cval,
                    p_text: 1.0,
                    src: "tab",
                    kind: "印字",
                    script: "その他",
                    check: has_unk,
                    has_unknown: has_unk,
                    unknown_spans: unk_sp,
                    p_ok: None,
                    reader: "main",
                    agree: None,
                    sim: None,
                    min_conf: Some(cval),
                    diff: None,
                    vert: false,
                    check_before_merge: None,
                    ctc: trace,
                    alternatives: Vec::new(),
                });
            }

            // Mixed-page local squashed-table de-squash (M2-local)
            if !tab_use_full && (view.ys_scale - 1.0).abs() < 1e-3 && !raw_tables.is_empty() {
                for (ti, rt) in raw_tables.iter().enumerate() {
                    if ti >= tabs.len() {
                        break;
                    }
                    let tw = rt.box_rect[2] - rt.box_rect[0];
                    let th = rt.box_rect[3] - rt.box_rect[1];
                    let row_hs: Vec<f32> = rt.rows.windows(2).map(|w| w[1] - w[0]).collect();
                    let med_rh = median_f32(&row_hs);
                    if rt.n_rows >= 4
                        && rt.n_cols >= 6
                        && tw / th.max(1.0) >= 2.35
                        && med_rh > 0.0
                        && med_rh < 26.0
                    {
                        let pad = 16isize;
                        let sx0 = (rt.box_rect[0].floor() as isize - pad).clamp(0, g_tab.w as isize) as usize;
                        let sy0 = (rt.box_rect[1].floor() as isize - pad).clamp(0, g_tab.h as isize) as usize;
                        let sx1 = (rt.box_rect[2].ceil() as isize + pad).clamp(0, g_tab.w as isize) as usize;
                        let sy1 = (rt.box_rect[3].ceil() as isize + pad).clamp(0, g_tab.h as isize) as usize;
                        let sw = sx1.saturating_sub(sx0);
                        let sh = sy1.saturating_sub(sy0);
                        if sw >= 120 && sh >= 32 {
                            let ys_loc = (34.0 / med_rh.max(10.0)).clamp(1.35, 1.75);
                            let sh_up = ((sh as f32 * ys_loc).round() as usize).max(32);
                            let g_sub_tab = resize_bicubic_u8(&g_tab.crop_rect(sx0, sy0, sx1, sy1), sw, sh_up);
                            let g_sub_read = resize_bicubic_u8(&g_read.crop_rect(sx0, sy0, sx1, sy1), sw, sh_up);
                            let c_sub_read = resize_bicubic_rgb(&c_or.crop_rect(sx0, sy0, sx1, sy1), sw, sh_up);
                            let max_px_det = (prof.detect.limit as f64) * (prof.detect.limit as f64 * 0.72);
                            let short_w_lim = ((sh_up.min(1568) as f64 * sw as f64) / (sh_up as f64).max(1.0)).round() as usize;
                            let loc_det_lim = ((max_px_det * sw as f64 / (sh_up as f64).max(1.0)).sqrt().round() as usize)
                                .max(prof.detect.limit.max(1) as usize)
                                .max(short_w_lim)
                                .min(4480);
                            let max_px_tf = 1024.0f64 * (1024.0 * 0.72);
                            let loc_tf_long = ((max_px_tf * sw as f64 / (sh_up as f64).max(1.0)).sqrt().round() as usize)
                                .max(1024)
                                .min(2880);

                            if let Ok((loc_raw, _)) = tf.find_tables_with_long(&g_sub_tab, loc_tf_long) {
                                let (mut lq, _) = b.det.detect_with_limit(&g_sub_read, prof.detect.up, loc_det_lim)?;
                                if let serde_json::Value::String(s) = &prof.detect.two_scale {
                                    if s == "stuck" {
                                        if let Some(lsp) = split_stuck_with_limit(&b.det, &g_sub_read, &lq, loc_det_lim)? {
                                            lq = lsp;
                                        }
                                    }
                                }
                                let mut l_keep = Vec::new();
                                let mut l_cs = Vec::new();
                                for (idx, qq) in lq.iter().enumerate() {
                                    if let Some(c) = crop_with_rgb(&g_sub_read, qq, pol, false, Some(&c_sub_read)) {
                                        l_keep.push(idx);
                                        l_cs.push(c);
                                    }
                                }
                                let mut loc_ol: Vec<(Quad, String, f32)> = Vec::new();
                                let mut loc_line_jsons: Vec<LineJson> = Vec::new();
                                let mut loc_icons: Vec<IconJson> = Vec::new();
                                let unmap_loc = |qp: &Quad| -> Quad {
                                    let mapped: Vec<[f32; 2]> = qp
                                        .iter()
                                        .map(|&[lx, ly]| [sx0 as f32 + lx, sy0 as f32 + ly / ys_loc])
                                        .collect();
                                    let back_pts = rot_pts_flat(&mapped, (4 - k_rot) % 4, g_tab.w, g_tab.h);
                                    [
                                        [(back_pts[0][0] * 10.0).round() / 10.0, (back_pts[0][1] * 10.0).round() / 10.0],
                                        [(back_pts[1][0] * 10.0).round() / 10.0, (back_pts[1][1] * 10.0).round() / 10.0],
                                        [(back_pts[2][0] * 10.0).round() / 10.0, (back_pts[2][1] * 10.0).round() / 10.0],
                                        [(back_pts[3][0] * 10.0).round() / 10.0, (back_pts[3][1] * 10.0).round() / 10.0],
                                    ]
                                };
                                if !l_cs.is_empty() {
                                    let (lp_chk, lex_chk, lic_probs) = b.chk.check_with_icons(&l_cs)?;
                                    let lm_outs = b.read.run(&l_cs, false, want_topk)?;
                                    let mut l_good = Vec::new();
                                    let mut l_rd = Vec::new();
                                    let mut l_cf = Vec::new();
                                    let mut l_mc = Vec::new();
                                    let mut l_who: Vec<&'static str> = Vec::new();
                                    let mut l_topks = Vec::new();
                                    let mut l_raw_ids = Vec::new();
                                    let mut l_raw_probs = Vec::new();
                                    for (k_i, mo) in lm_outs.iter().enumerate() {
                                        if lp_chk[k_i][2] >= prof.check.drop && mo.conf < prof.check.drop_conf {
                                            continue;
                                        }
                                        let mut min_c = 1.0f32;
                                        let mut any_nb = false;
                                        for (&cid, &pr) in mo.raw_ids.iter().zip(mo.raw_probs.iter()) {
                                            if cid > 0 {
                                                any_nb = true;
                                                if pr < min_c {
                                                    min_c = pr;
                                                }
                                            }
                                        }
                                        l_good.push(k_i);
                                        l_rd.push(mo.text.clone());
                                        l_cf.push(mo.conf);
                                        l_mc.push(if any_nb { (min_c * 1000.0).round() / 1000.0 } else { 0.0 });
                                        l_who.push("main");
                                        l_topks.push(mo.topk.clone());
                                        l_raw_ids.push(mo.raw_ids.clone());
                                        l_raw_probs.push(mo.raw_probs.clone());
                                    }
                                    if let Some(rs) = &b.rescore {
                                        if !l_good.is_empty() {
                                            l_rd = rs.rescore_lines(&l_rd, &l_topks)?;
                                        }
                                    }
                                    if let Some(cspec) = &b.code {
                                        let mut c_idx = Vec::new();
                                        let mut c_cr = Vec::new();
                                        for (j, _) in l_good.iter().enumerate() {
                                            if l_who[j] == "main" && cspec.eligible(&l_rd[j], l_mc[j]) {
                                                c_idx.push(j);
                                                c_cr.push(l_cs[l_good[j]].clone());
                                            }
                                        }
                                        if !c_cr.is_empty() {
                                            let co = cspec.read.run(&c_cr, false, 0)?;
                                            for (j, o) in c_idx.into_iter().zip(co) {
                                                if code_full_line_allowed(cspec, &l_rd[j], &o.text, o.conf)
                                                    && o.conf >= l_cf[j] - 0.02
                                                {
                                                    l_rd[j] = o.text;
                                                    l_cf[j] = o.conf;
                                                    l_who[j] = "code";
                                                    l_raw_ids[j] = o.raw_ids;
                                                    l_raw_probs[j] = o.raw_probs;
                                                }
                                            }
                                        }
                                    }
                                    for (j, &k_i) in l_good.iter().enumerate() {
                                        let qb = lq[l_keep[k_i]];
                                        let is_hand = lex_chk[k_i][0] >= prof.check.p_hand;
                                        let (l_txt, has_unknown, unknown_spans) = match resolve_icon_line(&l_rd[j], &l_raw_ids[j], &l_raw_probs[j], &l_cs[k_i], &lic_probs[k_i], is_hand, Some(b.chk.as_ref())) {
                                            IconResolveResult::IconOnly { p_icon } => {
                                                loc_icons.push(IconJson {
                                                    box_quad: unmap_loc(&qb),
                                                    p_icon: (p_icon * 1000.0).round() / 1000.0,
                                                });
                                                continue;
                                            }
                                            IconResolveResult::Line { text, has_unknown, unknown_spans } => (text, has_unknown, unknown_spans),
                                        };
                                        if l_txt.is_empty()
                                            || !LineChecker::filter(
                                                &l_txt,
                                                l_cf[j],
                                                1.0 - lp_chk[k_i][2],
                                                has_unknown,
                                                prof.check.drop,
                                                prof.check.drop_conf,
                                                !lic_probs[k_i].is_empty(),
                                            )
                                        {
                                            continue;
                                        }
                                        loc_ol.push((qb, l_txt.clone(), l_cf[j]));
                                        let script = if lex_chk[k_i][1] >= lex_chk[k_i][2] && lex_chk[k_i][1] >= lex_chk[k_i][3] {
                                            "日本語"
                                        } else if lex_chk[k_i][2] >= lex_chk[k_i][3] {
                                            "英数字"
                                        } else {
                                            "その他"
                                        };
                                        loc_line_jsons.push(LineJson {
                                            box_quad: unmap_loc(&qb),
                                            text: l_txt,
                                            conf: (l_cf[j] * 1000.0).round() / 1000.0,
                                            p_text: ((1.0 - lp_chk[k_i][2]) * 1000.0).round() / 1000.0,
                                            src: "det",
                                            kind: if is_hand { "手書き" } else { "印字" },
                                            script,
                                            check: l_cf[j] < prof.check.flag_conf || is_hand || lex_chk[k_i][3] >= 0.5 || has_unknown,
                                            has_unknown,
                                            unknown_spans,
                                            p_ok: None,
                                            reader: l_who[j],
                                            agree: None,
                                            sim: None,
                                            min_conf: Some(l_mc[j]),
                                            diff: None,
                                            vert: false,
                                            check_before_merge: None,
                                            ctc: None,
                                            alternatives: Vec::new(),
                                        });
                                    }
                                }
                                let (loc_tabs, loc_rec) = finish_tables(
                                    &loc_raw,
                                    &g_sub_tab,
                                    &g_sub_read,
                                    sw,
                                    sh_up,
                                    &loc_ol,
                                    false,
                                    false,
                                    Some(&b.read),
                                    pol,
                                    b.code.as_deref(),
                                    ys_loc,
                                    Some(&c_sub_read),
                                    b.second.as_deref(),
                                    b.rescore.as_deref(),
                                    self.capture_evidence,
                                )?;
                                if let Some(best_loc) = loc_tabs
                                    .into_iter()
                                    .filter(|lt| lt.n_cols >= rt.n_cols && lt.n_rows * lt.n_cols > rt.n_rows * rt.n_cols)
                                    .max_by_key(|lt| lt.n_rows * lt.n_cols)
                                {
                                    let mut rep = best_loc;
                                    rep.box_poly = unmap_loc(&rep.box_poly);
                                    for c in &mut rep.cells {
                                        c.poly = unmap_loc(&c.poly);
                                    }
                                    tabs[ti] = rep;

                                    let bx0 = rt.box_rect[0] - 4.0;
                                    let by0 = rt.box_rect[1] - 4.0;
                                    let bx1 = rt.box_rect[2] + 4.0;
                                    let by1 = rt.box_rect[3] + 4.0;
                                    all_lines.retain(|o| {
                                        let rpts = rot_pts_flat(&o.box_quad, k_rot, cur_w, cur_h);
                                        let q4 = [rpts[0], rpts[1], rpts[2], rpts[3]];
                                        let [cx, cy] = quad_center(&q4);
                                        !(cx >= bx0 && cx <= bx1 && cy >= by0 && cy <= by1)
                                    });
                                    all_icons.retain(|ic| {
                                        let rpts = rot_pts_flat(&ic.box_quad, k_rot, cur_w, cur_h);
                                        let q4 = [rpts[0], rpts[1], rpts[2], rpts[3]];
                                        let [cx, cy] = quad_center(&q4);
                                        !(cx >= bx0 && cx <= bx1 && cy >= by0 && cy <= by1)
                                    });
                                    all_lines.extend(loc_line_jsons);
                                    all_icons.extend(loc_icons);
                                    for (lq_b, l_txt, l_cf, trace) in loc_rec {
                                        let txt_u = l_txt.replace('□', "■");
                                        let unk_sp: Vec<[usize; 2]> = txt_u
                                            .chars()
                                            .enumerate()
                                            .filter_map(|(ci, ch)| if ch == '■' { Some([ci, ci + 1]) } else { None })
                                            .collect();
                                        let has_unk = !unk_sp.is_empty();
                                        all_lines.push(LineJson {
                                            box_quad: unmap_loc(&lq_b),
                                            text: txt_u,
                                            conf: l_cf,
                                            p_text: 1.0,
                                            src: "tab",
                                            kind: "印字",
                                            script: "その他",
                                            check: has_unk,
                                            has_unknown: has_unk,
                                            unknown_spans: unk_sp,
                                            p_ok: None,
                                            reader: "main",
                                            agree: None,
                                            sim: None,
                                            min_conf: Some(l_cf),
                                            diff: None,
                                            vert: false,
                                            check_before_merge: None,
                                            ctc: trace,
                                            alternatives: Vec::new(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }

            (
                tabs,
                serde_json::to_value(tinfo).unwrap(),
                tt.elapsed().as_secs_f64(),
            )
        } else {
            (Vec::new(), serde_json::json!({}), 0.0f64)
        };

        if view.is_active {
            if tab_use_full {
                if view.h_inv.is_some() {
                    for o in &mut all_lines {
                        o.box_quad = view.map_quad_persp_to_orig(&o.box_quad);
                    }
                    for ic in &mut all_icons {
                        ic.box_quad = view.map_quad_persp_to_orig(&ic.box_quad);
                    }
                    #[cfg(feature = "table")]
                    for t in &mut tabs_vec {
                        t.box_poly = view.map_quad_persp_to_orig(&t.box_poly);
                        for c in &mut t.cells {
                            c.poly = view.map_quad_persp_to_orig(&c.poly);
                        }
                    }
                }
            } else {
                for o in &mut all_lines {
                    o.box_quad = view.map_quad(&o.box_quad);
                }
                for ic in &mut all_icons {
                    ic.box_quad = view.map_quad(&ic.box_quad);
                }
                #[cfg(feature = "table")]
                for t in &mut tabs_vec {
                    t.box_poly = view.map_quad(&t.box_poly);
                    for c in &mut t.cells {
                        c.poly = view.map_quad(&c.poly);
                    }
                }
            }
        }

        #[cfg(feature = "seal")]
        if !seals_vec.is_empty() {
            all_lines = filter_seal_noise_lines(all_lines, &seals_vec);
            all_icons = filter_seal_overlap_icons(all_icons, &seals_vec);
        }
        // Archived hits need a field inventory for safe reassignment.
        if use_table && self.capture_evidence {
            all_lines = crate::evidence::reconcile_lines(all_lines, side);
        }
        all_icons = filter_line_overlap_icons(all_icons, &all_lines);

        #[cfg(feature = "table")]
        let tables_json = if use_table {
            serde_json::to_value(tabs_vec).unwrap()
        } else {
            serde_json::json!([])
        };
        #[cfg(not(feature = "table"))]
        let (tables_json, table_info_json, ms_tab) = {
            let _ = use_table;
            (serde_json::json!([]), serde_json::json!({}), 0.0f64)
        };

        let ordered_lines = reading_order_oriented(&all_lines, side, up, rgb.w, rgb.h);
        let mut models_used = b.models_map.clone();
        #[cfg(feature = "seal")]
        if do_seal {
            if let Some(sp_m) = &self.seal {
                models_used.insert("seal".into(), sp_m.models_desc.clone());
            }
        }
        #[cfg(feature = "table")]
        if use_table {
            models_used.insert("table".into(), rel_str(&self.ocr_dir, &self.table_onnx_path));
        }

        let mut ms = BTreeMap::new();
        ms.insert("OCR 合計".into(), (ms_ocr * 1000.0).round() as u64);
        ms.insert("行の検出".into(), (ms_det * 1000.0).round() as u64);
        ms.insert("切り抜き".into(), (ms_crop * 1000.0).round() as u64);
        ms.insert("向き・行確認".into(), (ms_orient * 1000.0).round() as u64);
        ms.insert("読み取り".into(), (ms_read * 1000.0).round() as u64);
        ms.insert("抽出漏れ補完".into(), (ms_rec * 1000.0).round() as u64);
        ms.insert("押印 合計".into(), (ms_seal * 1000.0).round() as u64);
        ms.insert("表の構造".into(), (ms_tab * 1000.0).round() as u64);

        Ok(PageResultJson {
            tables: tables_json,
            table_info: table_info_json,
            w: rgb.w,
            h: rgb.h,
            lines: ordered_lines,
            icons: all_icons,
            side,
            up,
            profile: profile_name.to_string(),
            route: RouteTagJson {
                picked: profile_name.to_string(),
                mode: if profile_name != default_profile { "forced" } else { "fixed" },
            },
            models_used,
            workers: workers_tag,
            seals: seals_json,
            ms,
        })
    }
}

fn find_residual(g_in: &GrayImage, boxes: &[Quad], max_cand: usize, max_side: usize) -> Vec<Quad> {
    let h0 = g_in.h;
    let w0 = g_in.w;
    let s = (1.0f32).min(max_side as f32 / h0.max(w0).max(1) as f32);
    let (g, scaled_boxes): (GrayImage, Vec<Quad>) = if s < 0.92 {
        let nw = ((w0 as f32 * s).round() as usize).max(16);
        let nh = ((h0 as f32 * s).round() as usize).max(16);
        let sb = boxes
            .iter()
            .map(|q| {
                [
                    [q[0][0] * s, q[0][1] * s],
                    [q[1][0] * s, q[1][1] * s],
                    [q[2][0] * s, q[2][1] * s],
                    [q[3][0] * s, q[3][1] * s],
                ]
            })
            .collect();
        (resize_area_u8(g_in, nw, nh), sb)
    } else {
        (g_in.clone(), boxes.to_vec())
    };
    let mut g_min = 255u8;
    let mut g_max = 0u8;
    for &v in &g.data {
        g_min = g_min.min(v);
        g_max = g_max.max(v);
    }
    if g_max.saturating_sub(g_min) < 26 {
        return Vec::new();
    }
    let w = g.w;
    let h = g.h;
    let mut ink = adaptive_threshold_mean_inv(&g, 31, 18);
    let mins: Vec<f32> = scaled_boxes
        .iter()
        .map(|q| {
            let (bw, bh) = quad_w_h(q);
            bw.min(bh)
        })
        .collect();
    let th = if mins.is_empty() {
        24.0
    } else {
        median_f32(&mins).clamp(12.0, 60.0)
    };
    let l_len = (2.5 * th).max(40.0) as usize;
    let lh = morph_open_bin(&ink, w, h, l_len, 1);
    let lv = morph_open_bin(&ink, w, h, 1, l_len);
    let lines: Vec<u8> = lh.iter().zip(lv.iter()).map(|(&a, &b)| a | b).collect();
    let lines_d = dilate_rect_bin(&lines, w, h, 3, 3);
    for (p, &d) in ink.iter_mut().zip(lines_d.iter()) {
        if d > 0 {
            *p = 0;
        }
    }
    if !scaled_boxes.is_empty() {
        let mut mask = vec![0u8; w * h];
        for q in &scaled_boxes {
            let cx = 0.25 * (q[0][0] + q[1][0] + q[2][0] + q[3][0]);
            let cy = 0.25 * (q[0][1] + q[1][1] + q[2][1] + q[3][1]);
            let exp_q = [
                [cx + (q[0][0] - cx) * 1.12, cy + (q[0][1] - cy) * 1.12],
                [cx + (q[1][0] - cx) * 1.12, cy + (q[1][1] - cy) * 1.12],
                [cx + (q[2][0] - cx) * 1.12, cy + (q[2][1] - cy) * 1.12],
                [cx + (q[3][0] - cx) * 1.12, cy + (q[3][1] - cy) * 1.12],
            ];
            fill_convex_or_poly(&mut mask, w, h, &exp_q, 1);
        }
        for (p, &m) in ink.iter_mut().zip(mask.iter()) {
            if m > 0 {
                *p = 0;
            }
        }
    }
    let (_, lab, st) = connected_components_8(&ink, w, h);
    let mut nz_after = 0usize;
    for (p, &l) in ink.iter_mut().zip(lab.iter()) {
        if l > 0 && st[l as usize][4] < 5 {
            *p = 0;
        } else if *p > 0 {
            nz_after += 1;
        }
    }
    if (nz_after as f64) / ((w * h).max(1) as f64) > 0.02 {
        return Vec::new();
    }
    let grp = dilate_rect_bin(&ink, w, h, ((0.9 * th) as usize).max(3), 3);
    let (n2, _, st2) = connected_components_8(&grp, w, h);
    let mut cands_npx: Vec<(usize, Quad)> = Vec::new();
    let inv_s = if s < 0.92 { 1.0 / s } else { 1.0 };
    let min_npx = ((0.045 * th * th) as usize).clamp(14, 26);
    for k in 1..n2 {
        let [x, y, bw, bh, _] = st2[k];
        if (bh as f32) > 2.2 * th || bw < 4 || (bw as f32) > 30.0 * th {
            continue;
        }
        let mut npx = 0usize;
        let mut x0 = usize::MAX;
        let mut x1 = 0usize;
        let mut y0 = usize::MAX;
        let mut y1 = 0usize;
        for dy in 0..bh as usize {
            for dx in 0..bw as usize {
                let px = x as usize + dx;
                let py = y as usize + dy;
                if ink[py * w + px] > 0 {
                    npx += 1;
                    x0 = x0.min(px);
                    x1 = x1.max(px + 1);
                    y0 = y0.min(py);
                    y1 = y1.max(py + 1);
                }
            }
        }
        if npx < min_npx || (x1 - x0) < 5 || (y1 - y0) < 5 {
            continue;
        }
        let hh = ((y1 - y0) as f32).max(0.7 * th);
        let cy = 0.5 * (y0 + y1) as f32;
        let px = 0.25 * hh;
        cands_npx.push((
            npx,
            [
                [(x0 as f32 - px) * inv_s, (cy - hh * 0.6) * inv_s],
                [(x1 as f32 + px) * inv_s, (cy - hh * 0.6) * inv_s],
                [(x1 as f32 + px) * inv_s, (cy + hh * 0.6) * inv_s],
                [(x0 as f32 - px) * inv_s, (cy + hh * 0.6) * inv_s],
            ],
        ));
    }
    cands_npx.sort_by(|a, b| b.0.cmp(&a.0));
    cands_npx.into_iter().take(max_cand).map(|(_, q)| q).collect()
}

fn recover_residual<F: Fn([f32; 2]) -> [f32; 2]>(
    g_or: &GrayImage,
    rgb_or: Option<&RgbImage>,
    kept_quads: &[Quad],
    up: bool,
    pol: &str,
    sp: bool,
    back_pt: &F,
    chk: &LineChecker,
    read: &LineReader,
    accept: f32,
    p_hand: f32,
    drop: f32,
    drop_conf: f32,
    capture_evidence: bool,
) -> Result<(Vec<LineJson>, Vec<IconJson>), String> {
    let mut cands = find_residual(g_or, kept_quads, 48, 1400);
    cands.retain(|q| crop_has_real_contrast(g_or, q, 28.0));
    if cands.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut ok_idx = Vec::new();
    let mut cc = Vec::new();
    for (k, q) in cands.iter().enumerate() {
        if let Some(im) = crop_with_rgb(g_or, q, pol, sp, rgb_or) {
            ok_idx.push(k);
            cc.push(if up { rot180_u8(&im) } else { im });
        }
    }
    if cc.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let (p2, e2, ic2) = chk.check_with_icons(&cc)?;
    let mut sel = Vec::new();
    let mut sel_set = HashSet::new();
    let mut sel_crops = Vec::new();
    for k in 0..cc.len() {
        if p2[k][0] >= accept {
            sel.push(k);
            sel_set.insert(k);
            sel_crops.push(cc[k].clone());
        }
    }
    let mut out = Vec::new();
    let mut rec_icons = Vec::new();
    if !sel.is_empty() {
        let r3 = read.run(&sel_crops, false, 0)?;
        for (k, mo) in sel.into_iter().zip(r3) {
            let q = cands[ok_idx[k]];
            let qb = [back_pt(q[0]), back_pt(q[1]), back_pt(q[2]), back_pt(q[3])];
            let rbox = [
                [(qb[0][0] * 10.0).round() / 10.0, (qb[0][1] * 10.0).round() / 10.0],
                [(qb[1][0] * 10.0).round() / 10.0, (qb[1][1] * 10.0).round() / 10.0],
                [(qb[2][0] * 10.0).round() / 10.0, (qb[2][1] * 10.0).round() / 10.0],
                [(qb[3][0] * 10.0).round() / 10.0, (qb[3][1] * 10.0).round() / 10.0],
            ];
            let is_hand = e2[k][0] >= p_hand;
            let (final_text, has_unknown, unknown_spans) = match resolve_icon_line(&mo.text, &mo.raw_ids, &mo.raw_probs, &cc[k], &ic2[k], is_hand, Some(chk)) {
                IconResolveResult::IconOnly { p_icon } => {
                    rec_icons.push(IconJson {
                        box_quad: rbox,
                        p_icon: (p_icon * 1000.0).round() / 1000.0,
                    });
                    continue;
                }
                IconResolveResult::Line {
                    text,
                    has_unknown,
                    unknown_spans,
                } => (text, has_unknown, unknown_spans),
            };
            if final_text.is_empty()
                || mo.conf < 0.5
                || !LineChecker::filter(&final_text, mo.conf, p2[k][0], has_unknown, drop, drop_conf, !ic2[k].is_empty())
            {
                continue;
            }
            let script = if e2[k][1] >= e2[k][2] && e2[k][1] >= e2[k][3] {
                "日本語"
            } else if e2[k][2] >= e2[k][3] {
                "英数字"
            } else {
                "その他"
            };
            out.push(LineJson {
                box_quad: rbox,
                text: final_text,
                conf: (mo.conf * 1000.0).round() / 1000.0,
                p_text: (p2[k][0] * 1000.0).round() / 1000.0,
                src: "rec",
                kind: if is_hand { "手書き" } else { "印字" },
                script,
                check: true,
                has_unknown,
                unknown_spans,
                p_ok: None,
                reader: "main",
                agree: None,
                sim: None,
                min_conf: None,
                diff: None,
                vert: false,
                check_before_merge: None,
                ctc: capture_evidence.then(|| crate::evidence::trace(&mo, &read.chars, None)),
                alternatives: Vec::new(),
            });
        }
    }
    for k in 0..cc.len() {
        if sel_set.contains(&k) || cc[k].w > 240 || ic2[k].is_empty() {
            continue;
        }
        let q = cands[ok_idx[k]];
        let qb = [back_pt(q[0]), back_pt(q[1]), back_pt(q[2]), back_pt(q[3])];
        let bw_r = qb.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max)
            - qb.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let bh_r = qb.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max)
            - qb.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let asp_r = bw_r / bh_r.max(1.0);
        if bh_r < 10.0 || !(0.35..=6.5).contains(&asp_r) {
            continue;
        }
        let sp_r = extract_icon_spans(&cc[k], &ic2[k]);
        let span_sum: usize = sp_r.iter().map(|&(a, b_px, _, _)| b_px.saturating_sub(a)).sum();
        let peak = sp_r.iter().map(|s| s.2).fold(0.0f32, f32::max);
        if !sp_r.is_empty() && peak >= 0.92 && crop_has_real_contrast(g_or, &q, 48.0) && (span_sum as f32) >= 0.50 * (cc[k].w as f32) {
            let rbox = [
                [(qb[0][0] * 10.0).round() / 10.0, (qb[0][1] * 10.0).round() / 10.0],
                [(qb[1][0] * 10.0).round() / 10.0, (qb[1][1] * 10.0).round() / 10.0],
                [(qb[2][0] * 10.0).round() / 10.0, (qb[2][1] * 10.0).round() / 10.0],
                [(qb[3][0] * 10.0).round() / 10.0, (qb[3][1] * 10.0).round() / 10.0],
            ];
            rec_icons.push(IconJson {
                box_quad: rbox,
                p_icon: (peak * 1000.0).round() / 1000.0,
            });
        }
    }
    Ok((out, rec_icons))
}

fn is_same_or_sub_text(tx_a: &str, len_a: usize, tx_b: &str, len_b: usize, cov_min: f32) -> bool {
    if tx_a.is_empty() || tx_b.is_empty() {
        return false;
    }
    if tx_a == tx_b {
        return cov_min >= 0.54;
    }
    let (short, s_len, long) = if len_a <= len_b {
        (tx_a, len_a, tx_b)
    } else {
        (tx_b, len_b, tx_a)
    };
    if !long.contains(short) {
        return false;
    }
    cov_min >= if s_len == 1 { 0.74 } else { 0.58 }
}

fn dedup_after_main(
    q: &[Quad],
    keep: &[usize],
    p_chk: &[[f32; 3]],
    main_outs: &[crate::reader::LineOutput],
    vert: &[bool],
    bad: &[bool],
) -> Vec<bool> {
    let n = keep.len();
    let mut dup = vec![false; n];
    if n < 2 {
        return dup;
    }
    let quads: Vec<Quad> = keep.iter().map(|&k| q[k]).collect();
    let bboxes: Vec<[f32; 4]> = quads.iter().map(crate::det::quad_bbox).collect();
    let norm_txts: Vec<String> = main_outs
        .iter()
        .map(|mo| norm_wn_chars(&mo.text, false).into_iter().collect())
        .collect();
    let norm_lens: Vec<usize> = norm_txts.iter().map(|s| s.chars().count()).collect();
    let scores: Vec<f32> = (0..n)
        .map(|i| main_outs[i].conf + 0.08 * (1.0 - p_chk[i][2]) + 0.003 * (norm_lens[i].min(24) as f32))
        .collect();
    let mut order_idx: Vec<usize> = (0..n).filter(|&i| !bad[i]).collect();
    order_idx.sort_by(|&a, &c| scores[c].total_cmp(&scores[a]).then_with(|| a.cmp(&c)));
    let mut kept: Vec<usize> = Vec::with_capacity(n);
    for i in order_idx {
        let ti = vert[i];
        let [bx0, by0, bx1, by1] = bboxes[i];
        let tx_i = &norm_txts[i];
        let cf_i = main_outs[i].conf;
        let mut is_dup = false;
        for idx_pos in 0..kept.len() {
            let k = kept[idx_pos];
            if vert[k] != ti {
                continue;
            }
            let [kx0, ky0, kx1, ky1] = bboxes[k];
            if bx1 <= kx0 || kx1 <= bx0 || by1 <= ky0 || ky1 <= by0 {
                continue;
            }
            let Some((iw, ih, inter, ai, ak, thi, thk, d_center)) =
                crate::det::quad_overlap_metrics(&quads[i], &quads[k], ti)
            else {
                continue;
            };
            let cf_k = main_outs[k].conf;
            if cf_i < 0.58 && cf_k >= cf_i + 0.18 && (inter / ai) >= 0.72 {
                is_dup = true;
                break;
            }
            if cf_i < 0.62 && cf_k >= 0.82 && (inter / ak) >= 0.78 && thi <= 2.6 * thk && ai <= 4.5 * ak {
                is_dup = true;
                break;
            }
            if thk >= 52.0 && cf_k >= 0.88 && norm_lens[k] >= 3 && thi <= 0.68 * thk && cf_i < 0.86 {
                let pad_g = 0.18 * thk;
                let iw_g = bx1.min(kx1 + 6.0) - bx0.max(kx0 - 6.0);
                let ih_g = by1.min(ky1 + pad_g) - by0.max(ky0 - pad_g);
                if iw_g > 0.0 && ih_g > 0.0 && (iw_g * ih_g) / ai >= 0.60 {
                    is_dup = true;
                    break;
                }
            }
            if thi.max(thk) > 1.80 * thi.min(thk) {
                continue;
            }
            let cross_ov = if ti { iw } else { ih };
            if cross_ov < 0.56 * thi.min(thk) || d_center > 0.38 * thi.max(thk) {
                continue;
            }
            let iou = inter / (ai + ak - inter).max(1.0);
            let cov_min = inter / ai.min(ak);
            let tx_k = &norm_txts[k];
            let same_or_sub = is_same_or_sub_text(tx_i, norm_lens[i], tx_k, norm_lens[k], cov_min);
            let sim_ik = if !tx_i.is_empty() && !tx_k.is_empty() {
                text_sim_wn(&main_outs[i].text, &main_outs[k].text)
            } else {
                0.0
            };
            if cf_i >= 0.78 && cf_k >= 0.78 && !tx_i.is_empty() && !tx_k.is_empty() && !same_or_sub && sim_ik < 0.48 && iou < 0.82 {
                continue;
            }
            let fuzzy_same = norm_lens[i] >= 4 && norm_lens[k] >= 4 && cov_min >= 0.48 && sim_ik >= 0.55;
            if iou >= 0.70 || (ai <= 1.35 * ak && (same_or_sub || fuzzy_same || iou >= 0.58 || cov_min >= 0.78)) {
                if !tx_i.is_empty()
                    && !tx_k.is_empty()
                    && norm_lens[i] > norm_lens[k]
                    && tx_i.contains(tx_k.as_str())
                    && ai > 1.15 * ak
                    && cf_i >= (cf_k - 0.10).max(0.70)
                {
                    dup[k] = true;
                    kept[idx_pos] = i;
                } else {
                    is_dup = true;
                }
                break;
            }
        }
        if is_dup {
            dup[i] = true;
        } else {
            kept.push(i);
        }
    }
    dup
}

fn dedup_output_lines(lines: Vec<LineJson>) -> Vec<LineJson> {
    let n = lines.len();
    if n < 2 {
        return lines;
    }
    let bboxes: Vec<[f32; 4]> = lines.iter().map(|o| crate::det::quad_bbox(&o.box_quad)).collect();
    let areas_bb: Vec<f32> = bboxes
        .iter()
        .map(|b| ((b[2] - b[0]).max(1.0)) * ((b[3] - b[1]).max(1.0)))
        .collect();
    let talls: Vec<bool> = lines
        .iter()
        .map(|o| {
            if o.vert {
                return true;
            }
            let (bw, bh) = quad_w_h(&o.box_quad);
            bh > 1.6 * bw && bh > 48.0
        })
        .collect();
    let norm_txts: Vec<String> = lines
        .iter()
        .map(|o| norm_wn_chars(&o.text, false).into_iter().collect())
        .collect();
    let norm_lens: Vec<usize> = norm_txts.iter().map(|s| s.chars().count()).collect();

    let mut drop = vec![false; n];
    let horiz_ids: Vec<usize> = (0..n).filter(|&i| !talls[i]).collect();
    if horiz_ids.len() >= 2 {
        for i in 0..n {
            if !talls[i] {
                continue;
            }
            let [vx0, vy0, vx1, vy1] = bboxes[i];
            let va = areas_bb[i];
            let mut ov_sum = 0.0f32;
            let mut hit_strong_h = false;
            for &h in &horiz_ids {
                let [hx0, hy0, hx1, hy1] = bboxes[h];
                let iw = vx1.min(hx1) - vx0.max(hx0);
                if iw <= 0.0 {
                    continue;
                }
                let ih = vy1.min(hy1) - vy0.max(hy0);
                if ih <= 0.0 {
                    continue;
                }
                let inter = iw * ih;
                if lines[h].conf >= lines[i].conf - 0.08 {
                    ov_sum += inter;
                }
                if inter / va.min(areas_bb[h]) >= 0.48 && lines[h].conf >= lines[i].conf - 0.05 {
                    hit_strong_h = true;
                    break;
                }
            }
            let ov_th = if lines[i].conf >= 0.86 { 0.60 } else { 0.40 };
            if (hit_strong_h && lines[i].conf < 0.88) || (ov_sum / va) >= ov_th {
                drop[i] = true;
            }
        }
    }

    let scores: Vec<f32> = (0..n)
        .map(|i| {
            lines[i].conf
                + if lines[i].src == "det" { 0.04 } else { 0.0 }
                + 0.004 * (norm_lens[i].min(24) as f32)
        })
        .collect();
    let mut order_idx: Vec<usize> = (0..n).filter(|&i| !drop[i]).collect();
    order_idx.sort_by(|&a, &c| scores[c].total_cmp(&scores[a]).then_with(|| a.cmp(&c)));

    let mut kept: Vec<usize> = Vec::with_capacity(n);
    for i in order_idx {
        let ti = talls[i];
        let [bx0, by0, bx1, by1] = bboxes[i];
        let tx_i = &norm_txts[i];
        let cf_i = lines[i].conf;
        let mut is_dup = false;
        for idx_pos in 0..kept.len() {
            let k = kept[idx_pos];
            if talls[k] != ti {
                continue;
            }
            let [kx0, ky0, kx1, ky1] = bboxes[k];
            if bx1 <= kx0 || kx1 <= bx0 || by1 <= ky0 || ky1 <= by0 {
                continue;
            }
            let Some((iw, ih, inter, ai, ak, thi, thk, d_center)) =
                crate::det::quad_overlap_metrics(&lines[i].box_quad, &lines[k].box_quad, ti)
            else {
                continue;
            };
            let cov_min = inter / ai.min(ak);
            let cf_k = lines[k].conf;
            if cf_i < 0.58 && cf_k >= cf_i + 0.15 && (inter / ai) >= 0.72 {
                is_dup = true;
                break;
            }
            if cf_i < 0.62 && cf_k >= 0.82 && (inter / ak) >= 0.78 && thi <= 2.6 * thk && ai <= 4.5 * ak {
                is_dup = true;
                break;
            }
            if thk >= 52.0
                && cf_k >= 0.88
                && norm_lens[k] >= 3
                && thi <= 0.68 * thk
                && (cf_i < 0.86 || lines[i].src == "rec")
            {
                let pad_g = 0.18 * thk;
                let iw_g = bx1.min(kx1 + 6.0) - bx0.max(kx0 - 6.0);
                let ih_g = by1.min(ky1 + pad_g) - by0.max(ky0 - pad_g);
                if iw_g > 0.0 && ih_g > 0.0 && (iw_g * ih_g) / ai >= 0.60 {
                    is_dup = true;
                    break;
                }
            }
            if thi.max(thk) > 1.80 * thi.min(thk) {
                continue;
            }
            let cross_ov = if ti { iw } else { ih };
            if cross_ov < 0.54 * thi.min(thk) || d_center > 0.40 * thi.max(thk) {
                continue;
            }
            let iou = inter / (ai + ak - inter).max(1.0);
            let tx_k = &norm_txts[k];
            let same_or_sub = is_same_or_sub_text(tx_i, norm_lens[i], tx_k, norm_lens[k], cov_min);
            let sim_ik = if !tx_i.is_empty() && !tx_k.is_empty() {
                text_sim_wn(&lines[i].text, &lines[k].text)
            } else {
                0.0
            };
            if cf_i >= 0.78 && cf_k >= 0.78 && !tx_i.is_empty() && !tx_k.is_empty() && !same_or_sub && sim_ik < 0.48 && iou < 0.82 {
                continue;
            }
            let fuzzy_same = norm_lens[i] >= 4
                && norm_lens[k] >= 4
                && cov_min >= 0.48
                && sim_ik >= 0.55;
            if same_or_sub || fuzzy_same || iou >= 0.55 || cov_min >= 0.76 {
                if !tx_i.is_empty()
                    && !tx_k.is_empty()
                    && norm_lens[i] > norm_lens[k]
                    && tx_i.contains(tx_k.as_str())
                    && ai > 1.15 * ak
                    && cf_i >= (lines[k].conf - 0.12).max(0.68)
                {
                    kept[idx_pos] = i;
                }
                is_dup = true;
                break;
            }
        }
        if !is_dup {
            kept.push(i);
        }
    }
    let kept_set: HashSet<usize> = kept.into_iter().collect();
    lines
        .into_iter()
        .enumerate()
        .filter_map(|(i, o)| if kept_set.contains(&i) { Some(o) } else { None })
        .collect()
}

fn filter_dup_rec(det_lines: &[LineJson], rec_lines: Vec<LineJson>) -> Vec<LineJson> {
    const COV_TH: f32 = 0.68;
    if det_lines.is_empty() || rec_lines.is_empty() {
        return rec_lines;
    }
    let mut db: Vec<[f32; 4]> = Vec::new();
    let mut dtx: Vec<String> = Vec::new();
    for o in det_lines.iter().filter(|o| o.conf >= 0.65) {
        db.push([
            o.box_quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min),
            o.box_quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min),
            o.box_quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max),
            o.box_quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max),
        ]);
        dtx.push(o.text.chars().filter(|c| !c.is_whitespace()).collect());
    }
    if db.is_empty() {
        return rec_lines;
    }
    let mut kept = Vec::new();
    for r in rec_lines {
        let rx0 = r.box_quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let ry0 = r.box_quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let rx1 = r.box_quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let ry1 = r.box_quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        let rw = rx1 - rx0;
        let rh = ry1 - ry0;
        if rw <= 1e-3 || rh <= 1e-3 {
            continue;
        }
        let ov: Vec<usize> = db
            .iter()
            .enumerate()
            .filter(|(_, b)| rx1.min(b[2]) > rx0.max(b[0]) && ry1.min(b[3]) > ry0.max(b[1]))
            .map(|(i, _)| i)
            .collect();
        if ov.is_empty() {
            kept.push(r);
            continue;
        }
        let rcy = 0.5 * (ry0 + ry1);
        let rt: String = r.text.chars().filter(|c| !c.is_whitespace()).collect();
        if !rt.is_empty()
            && ov.iter().any(|&k| {
                let [dx0, dy0, dx1, dy1] = db[k];
                let dh = dy1 - dy0;
                let iw_k = (rx1.min(dx1) - rx0.max(dx0)).max(0.0);
                let ih_k = (ry1.min(dy1) - ry0.max(dy0)).max(0.0);
                iw_k >= 0.6 * rw
                    && ih_k >= 0.6 * dh
                    && (rcy - 0.5 * (dy0 + dy1)).abs() <= 0.42 * rh.max(dh)
                    && dtx[k].contains(&rt)
            })
        {
            continue;
        }
        let mut cov_cnt = 0usize;
        for yi in 0..10 {
            let gy = ry0 + (yi as f32 + 0.5) * (rh / 10.0);
            for xi in 0..20 {
                let gx = rx0 + (xi as f32 + 0.5) * (rw / 20.0);
                if ov.iter().any(|&k| gx >= db[k][0] && gx <= db[k][2] && gy >= db[k][1] && gy <= db[k][3]) {
                    cov_cnt += 1;
                }
            }
        }
        let rcy = 0.5 * (ry0 + ry1);
        let mut xcov = [false; 20];
        let mut band_y0 = ry1;
        let mut band_y1 = ry0;
        for &k in &ov {
            let [dx0, dy0, dx1, dy1] = db[k];
            let dh = dy1 - dy0;
            let dcy = 0.5 * (dy0 + dy1);
            let ih_k = (ry1.min(dy1) - ry0.max(dy0)).max(0.0);
            if dh > 1e-3 && ih_k >= 0.75 * rh.min(dh) && (rcy - dcy).abs() <= 0.35 * rh.max(dh) {
                for xi in 0..20 {
                    let gx = rx0 + (xi as f32 + 0.5) * (rw / 20.0);
                    if gx >= dx0 && gx <= dx1 {
                        xcov[xi] = true;
                    }
                }
                band_y0 = band_y0.min(ry0.max(dy0));
                band_y1 = band_y1.max(ry1.min(dy1));
            }
        }
        let xcov_mean = xcov.iter().filter(|&&b| b).count() as f32 / 20.0;
        if (cov_cnt as f32 / 200.0) < COV_TH
            && !(band_y1 > band_y0 && (band_y1 - band_y0) >= 0.35 * rh && xcov_mean >= COV_TH)
        {
            kept.push(r);
        }
    }
    kept
}

// ---------- Multi-column & 4-in-1 aware recursive XY-Cut reading order ----------
#[derive(Clone, Copy)]
struct OrdItem {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    xc: f32,
    yc: f32,
    w: f32,
    h: f32,
    vert: bool,
    idx: usize,
}

fn leaf_row_order(sub: &[OrdItem]) -> Vec<usize> {
    if sub.is_empty() {
        return Vec::new();
    }
    let mut verts: Vec<OrdItem> = sub.iter().copied().filter(|z| z.vert).collect();
    let mut horiz: Vec<OrdItem> = sub.iter().copied().filter(|z| !z.vert).collect();
    let mut out = Vec::with_capacity(sub.len());
    if !horiz.is_empty() {
        horiz.sort_by(|a, b| a.yc.total_cmp(&b.yc));
        let hs: Vec<f32> = horiz.iter().map(|z| z.h).collect();
        let tol = 7.0f32.max(0.38 * median_f32(&hs));
        let mut rows: Vec<(f32, f32, Vec<(f32, f32, usize)>)> = Vec::new();
        for z in &horiz {
            let mut placed = false;
            if let Some(last) = rows.last_mut() {
                let x_ov = last
                    .2
                    .iter()
                    .any(|&(rx0, rx1, _)| z.x1.min(rx1) - z.x0.max(rx0) > 0.45 * z.w.min(rx1 - rx0));
                let lim = if x_ov {
                    0.18 * z.h.min(last.1)
                } else {
                    tol.min(0.46 * z.h.min(last.1))
                };
                if (z.yc - last.0).abs() <= lim {
                    last.2.push((z.x0, z.x1, z.idx));
                    last.1 = last.1.min(z.h);
                    placed = true;
                }
            }
            if !placed {
                rows.push((z.yc, z.h, vec![(z.x0, z.x1, z.idx)]));
            }
        }
        for (_, _, mut ritems) in rows {
            ritems.sort_by(|a, b| a.0.total_cmp(&b.0));
            out.extend(ritems.into_iter().map(|(_, _, idx)| idx));
        }
    }
    if !verts.is_empty() {
        verts.sort_by(|a, b| b.xc.total_cmp(&a.xc).then_with(|| a.y0.total_cmp(&b.y0)));
        if out.is_empty() {
            return verts.into_iter().map(|z| z.idx).collect();
        }
        let max_hx = horiz.iter().map(|z| z.x1).fold(f32::NEG_INFINITY, f32::max);
        let mut v_right = Vec::new();
        let mut v_other = Vec::new();
        for z in verts {
            if z.x0 > max_hx - 12.0 {
                v_right.push(z.idx);
            } else {
                v_other.push(z.idx);
            }
        }
        v_right.extend(out);
        v_right.extend(v_other);
        return v_right;
    }
    out
}

fn find_col_gutters(sub: &[OrdItem], page_w: f32, med_h: f32) -> Option<Vec<Vec<OrdItem>>> {
    if sub.len() < 4 || sub.iter().filter(|z| !z.vert).count() < 4 {
        return None;
    }
    let min_x = sub.iter().map(|z| z.x0).fold(f32::INFINITY, f32::min);
    let max_x = sub.iter().map(|z| z.x1).fold(f32::NEG_INFINITY, f32::max);
    let bw = max_x - min_x;
    let min_col_w = (5.0 * med_h).max(0.145 * page_w);
    if bw < 2.0 * min_col_w {
        return None;
    }
    let min_gutter = (1.65 * med_h).max(0.020 * page_w);
    let mut ivs: Vec<[f32; 2]> = sub
        .iter()
        .map(|z| {
            let a = z.x0 + 0.06 * z.h;
            let b = (z.x1 - 0.06 * z.h).max(a + 1.0);
            [a, b]
        })
        .collect();
    ivs.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut merged: Vec<[f32; 2]> = vec![ivs[0]];
    for &[a, b] in &ivs[1..] {
        let last = merged.last_mut().unwrap();
        if a <= last[1] {
            last[1] = last[1].max(b);
        } else {
            merged.push([a, b]);
        }
    }
    if merged.len() < 2 {
        return None;
    }
    let cuts: Vec<f32> = merged
        .windows(2)
        .filter_map(|w| if w[1][0] - w[0][1] >= min_gutter { Some(0.5 * (w[0][1] + w[1][0])) } else { None })
        .collect();
    if cuts.is_empty() {
        return None;
    }
    let mut bounds = Vec::with_capacity(cuts.len() + 2);
    bounds.push(-1e9f32);
    bounds.extend(cuts);
    bounds.push(1e9f32);
    let mut cols: Vec<Vec<OrdItem>> = vec![Vec::new(); bounds.len() - 1];
    for &z in sub {
        for ci in 0..cols.len() {
            if z.xc >= bounds[ci] && z.xc < bounds[ci + 1] {
                cols[ci].push(z);
                break;
            }
        }
    }
    cols.retain(|c| !c.is_empty());
    if cols.len() < 2 {
        return None;
    }
    let prose_w = (4.0 * med_h).max(0.12 * page_w);
    for c in &cols {
        let cw = c.iter().map(|z| z.x1).fold(f32::NEG_INFINITY, f32::max)
            - c.iter().map(|z| z.x0).fold(f32::INFINITY, f32::min);
        let max_lw = c.iter().map(|z| z.w).fold(0.0f32, f32::max);
        if cw < min_col_w || max_lw < prose_w || c.len() < 2 {
            return None;
        }
    }
    Some(cols)
}

fn split_y_bands(
    sub: &[OrdItem],
    min_gap: f32,
    allow_spanning: bool,
    bw: f32,
    page_w: f32,
) -> Option<Vec<Vec<OrdItem>>> {
    if sub.len() < 3 {
        return None;
    }
    let min_x = sub.iter().map(|z| z.x0).fold(f32::INFINITY, f32::min);
    let mut ordered = sub.to_vec();
    ordered.sort_by(|a, b| a.y0.total_cmp(&b.y0));
    if allow_spanning && bw >= 0.45 * page_w {
        for (idx, z) in ordered.iter().enumerate() {
            if !z.vert && z.w >= (0.54 * bw).max(0.42 * page_w) {
                let rel_l = (z.x0 - min_x) / bw.max(1.0);
                let rel_r = (z.x1 - min_x) / bw.max(1.0);
                if rel_l <= 0.34 && rel_r >= 0.66 {
                    let ov_other = ordered.iter().enumerate().any(|(k, ok)| {
                        k != idx && (z.y1.min(ok.y1) - z.y0.max(ok.y0)) > 0.25 * z.h.min(ok.h)
                    });
                    if !ov_other {
                        let mut top_b = Vec::new();
                        let mut bot_b = Vec::new();
                        for (k, &ok) in ordered.iter().enumerate() {
                            if k == idx {
                                continue;
                            }
                            if ok.yc < z.y0 {
                                top_b.push(ok);
                            } else {
                                bot_b.push(ok);
                            }
                        }
                        let mut res = Vec::new();
                        if !top_b.is_empty() {
                            res.push(top_b);
                        }
                        res.push(vec![*z]);
                        if !bot_b.is_empty() {
                            res.push(bot_b);
                        }
                        if res.len() >= 2 {
                            return Some(res);
                        }
                    }
                }
            }
        }
    }

    let mut ivs: Vec<[f32; 2]> = ordered
        .iter()
        .map(|z| {
            let a = z.y0 + 0.05 * z.h;
            let b = (z.y1 - 0.05 * z.h).max(a + 1.0);
            [a, b]
        })
        .collect();
    ivs.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut merged: Vec<[f32; 2]> = vec![ivs[0]];
    for &[a, b] in &ivs[1..] {
        let last = merged.last_mut().unwrap();
        if a <= last[1] {
            last[1] = last[1].max(b);
        } else {
            merged.push([a, b]);
        }
    }
    if merged.len() < 2 {
        return None;
    }
    let cuts: Vec<f32> = merged
        .windows(2)
        .filter_map(|w| if w[1][0] - w[0][1] >= min_gap { Some(0.5 * (w[0][1] + w[1][0])) } else { None })
        .collect();
    if cuts.is_empty() {
        return None;
    }
    let mut bounds = Vec::with_capacity(cuts.len() + 2);
    bounds.push(-1e9f32);
    bounds.extend(cuts);
    bounds.push(1e9f32);
    let mut bands: Vec<Vec<OrdItem>> = vec![Vec::new(); bounds.len() - 1];
    for z in ordered {
        for bi in 0..bands.len() {
            if z.yc >= bounds[bi] && z.yc < bounds[bi + 1] {
                bands[bi].push(z);
                break;
            }
        }
    }
    bands.retain(|b| !b.is_empty());
    if bands.len() >= 2 { Some(bands) } else { None }
}

fn xy_order_rec(sub: &[OrdItem], page_w: f32, depth: usize) -> Vec<usize> {
    if sub.len() <= 1 || depth > 10 {
        return leaf_row_order(sub);
    }
    let horiz_h: Vec<f32> = sub.iter().filter(|z| !z.vert).map(|z| z.h).collect();
    let med_h = if !horiz_h.is_empty() {
        median_f32(&horiz_h)
    } else {
        let ws: Vec<f32> = sub.iter().map(|z| z.w).collect();
        median_f32(&ws)
    };
    let bw = sub.iter().map(|z| z.x1).fold(f32::NEG_INFINITY, f32::max)
        - sub.iter().map(|z| z.x0).fold(f32::INFINITY, f32::min);

    if let Some(bands) = split_y_bands(sub, 2.25 * med_h, true, bw, page_w) {
        return bands.into_iter().flat_map(|b| xy_order_rec(&b, page_w, depth + 1)).collect();
    }
    if let Some(cols) = find_col_gutters(sub, page_w, med_h) {
        return cols.into_iter().flat_map(|c| xy_order_rec(&c, page_w, depth + 1)).collect();
    }
    if let Some(sub_bands) = split_y_bands(sub, 1.02 * med_h, false, bw, page_w) {
        let any_multi = sub_bands.iter().any(|b| {
            if b.len() < 4 {
                return false;
            }
            let hs: Vec<f32> = b.iter().map(|z| z.h).collect();
            find_col_gutters(b, page_w, median_f32(&hs)).is_some()
        });
        if any_multi {
            return sub_bands.into_iter().flat_map(|b| xy_order_rec(&b, page_w, depth + 1)).collect();
        }
    }
    leaf_row_order(sub)
}

fn rotate_quad_ccw(q: &Quad, k: usize, mut w: usize, mut h: usize) -> Quad {
    let mut out = *q;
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

pub fn reading_order_oriented(lines: &[LineJson], side: bool, up: bool, page_w0: usize, page_h0: usize) -> Vec<LineJson> {
    if lines.is_empty() {
        return Vec::new();
    }
    let rot_k = usize::from(side) + if up { 2 } else { 0 };
    let mut items = Vec::with_capacity(lines.len());
    let mut max_x = 1.0f32;
    let mut min_x = f32::INFINITY;
    for (idx, o) in lines.iter().enumerate() {
        let q = if rot_k == 0 {
            o.box_quad
        } else {
            rotate_quad_ccw(&o.box_quad, rot_k, page_w0.max(1), page_h0.max(1))
        };
        let x0 = q.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let x1 = q.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let y0 = q.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let y1 = q.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        max_x = max_x.max(x1);
        min_x = min_x.min(x0);
        items.push(OrdItem {
            x0,
            y0,
            x1,
            y1,
            xc: 0.5 * (x0 + x1),
            yc: 0.5 * (y0 + y1),
            w: (x1 - x0).max(1.0),
            h: (y1 - y0).max(1.0),
            vert: o.vert,
            idx,
        });
    }
    let eff_pw = max_x.max(max_x - min_x);
    let ord = xy_order_rec(&items, eff_pw, 0);
    ord.into_iter().map(|i| lines[i].clone()).collect()
}

#[allow(dead_code)]
pub fn reading_order(lines: &[LineJson]) -> Vec<LineJson> {
    reading_order_oriented(lines, false, false, 1, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_second_reader_agreement_oov_disagree_and_agree() {
        // When primary (high conf, no unknown) and rejected second-opinion disagree on an OOV glyph,
        // agree=Some(false), sim<1.0, diff points to differing char span, and differ flags check=true.
        let main_txt = "確認事項:K山中完了";
        let sec_txt = "確認事項:K山中X完了";
        let sim_val = text_sim_wn(main_txt, sec_txt);
        assert!(sim_val < 1.0 && sim_val > 0.85, "unexpected sim {sim_val}");

        let (agree, sim, diff, differ) = eval_second_agreement(main_txt, Some(sec_txt), Some(sim_val), false, None);
        assert_eq!(agree, Some(false));
        assert_eq!(sim, Some(sim_val));
        assert_eq!(diff, Some(vec![[7, 8]]));
        assert!(differ);

        // With flag_sim threshold (e.g. general profile 0.95): triggers differ when sim < threshold
        let (_, _, _, differ_sim_hit) = eval_second_agreement(main_txt, Some(sec_txt), Some(0.94), false, Some(0.95));
        assert!(differ_sim_hit);
        let (_, _, _, differ_sim_ok) = eval_second_agreement(main_txt, Some(sec_txt), Some(sim_val), false, Some(0.95));
        assert!(!differ_sim_ok);

        // Replacement diff span check on OOV character mismatch ("分類稟要対応" vs "分類?要対応")
        let oov_sim = text_sim_wn("分類稟要対応", "分類?要対応");
        let (oov_ag, oov_s, oov_df, oov_differ) =
            eval_second_agreement("分類稟要対応", Some("分類?要対応"), Some(oov_sim), false, None);
        assert_eq!(oov_ag, Some(false));
        assert!(oov_s.unwrap() < 1.0);
        assert_eq!(oov_df, Some(vec![[2, 3]]));
        assert!(oov_differ);

        // Clean agreement when primary and second match (even across full-width NFKC space/case normalization)
        let (ag_ok, s_ok, df_ok, diff_ok) = eval_second_agreement(
            "分類稟要対応",
            Some("分類 稟要対応"),
            Some(text_sim_wn("分類稟要対応", "分類 稟要対応")),
            false,
            None,
        );
        assert_eq!(ag_ok, Some(true));
        assert_eq!(s_ok, Some(1.0));
        assert_eq!(df_ok, Some(vec![]));
        assert!(!diff_ok);

        // Loose equivalence ('O' vs '0', '〜' vs '-')
        let (ag_loose, _, df_loose, diff_loose) = eval_second_agreement("O-1", Some("0~1"), Some(0.5), true, None);
        assert_eq!(ag_loose, Some(true));
        assert_eq!(df_loose, Some(vec![]));
        assert!(!diff_loose);

        // No second reader run -> all None, differ=false
        assert_eq!(eval_second_agreement("確認", None, None, false, None), (None, None, None, false));
    }
}
