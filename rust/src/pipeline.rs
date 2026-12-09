use crate::det::{merge_scales, need_second, order, quad_center, quad_w_h, split_stuck_with_limit, LineDet, Quad};
use crate::imgproc::{
    adaptive_threshold_mean_inv, connected_components_8, dilate_rect_bin, fill_convex_or_poly,
    median_f32, morph_open_bin, ocr_to_gray, prepare_active_view, resize_area_u8, resize_bicubic_u8,
    rot180_u8, rot90_u8, GrayImage, RgbImage,
};
use crate::ort_api::{OrtRuntime, Session};
use crate::profile::{load_profile, resolve_model_path, Profile};
use crate::reader::{crop, crop_restack, fix_vertical, is_tall, CTCRescorer, CodeSpecialist, LineChecker, LineReader};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
#[cfg(feature = "table")]
use std::sync::OnceLock;
use std::time::Instant;

#[cfg(feature = "seal")]
use crate::seal::{SealJson, SealPlus};

#[cfg(feature = "table")]
use crate::table::{finish_tables, rot_pts_flat, TableFinder};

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
    pub p_ok: Option<f32>,
    pub reader: &'static str,
    pub agree: Option<bool>,
    pub sim: Option<f32>,
    pub min_conf: Option<f32>,
    pub diff: Option<Vec<[usize; 2]>>,
    pub vert: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PageResultJson {
    pub tables: serde_json::Value,
    pub table_info: serde_json::Value,
    pub w: usize,
    pub h: usize,
    pub lines: Vec<LineJson>,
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
    pub chk: Arc<LineChecker>,
    pub code: Option<Arc<CodeSpecialist>>,
    pub rescore: Option<Arc<CTCRescorer>>,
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
}

fn rel_str(ocr_dir: &Path, p: &Path) -> String {
    p.strip_prefix(ocr_dir)
        .unwrap_or(p)
        .to_string_lossy()
        .replace('\\', "/")
}

impl OcrEngine {
    pub fn new(ocr_dir: &Path, profile_names: &[&str], table_flag: bool) -> Result<Self, String> {
        let rt = OrtRuntime::new(None)?;
        let mut sess_cache: HashMap<(String, bool), Arc<Session>> = HashMap::new();
        let mut get_sess = |rel_or_abs: &Path, arena: bool| -> Result<Arc<Session>, String> {
            let key = (rel_or_abs.to_string_lossy().into_owned(), arena);
            if let Some(s) = sess_cache.get(&key) {
                return Ok(s.clone());
            }
            let s = Arc::new(Session::load(rt.clone(), rel_or_abs, 1, arena)?);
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

            let code = if let Some(c_rel) = prof.read.model_str("code") {
                let cp = resolve_model_path(ocr_dir, c_rel);
                Some(Arc::new(CodeSpecialist::load(get_sess(&cp, true)?, &cp, 0.985)?))
            } else {
                None
            };
            let rescore = if let Some(r_rel) = prof.read.model_str("rescore") {
                let rp = resolve_model_path(ocr_dir, r_rel);
                let cp = rp.parent().unwrap().join("chars.txt");
                Some(Arc::new(CTCRescorer::load(
                    get_sess(&rp, true)?,
                    &cp,
                    read.chars.clone(),
                    prof.read.rescore_alpha,
                )?))
            } else {
                None
            };

            let mut models_map = BTreeMap::new();
            models_map.insert("det".into(), rel_str(ocr_dir, &det_p));
            models_map.insert("main".into(), rel_str(ocr_dir, &main_p));
            models_map.insert("check".into(), rel_str(ocr_dir, &chk_p));
            if let Some(c_rel) = prof.read.model_str("code") {
                models_map.insert("code".into(), rel_str(ocr_dir, &resolve_model_path(ocr_dir, c_rel)));
            }
            if let Some(r_rel) = prof.read.model_str("rescore") {
                models_map.insert("rescore".into(), rel_str(ocr_dir, &resolve_model_path(ocr_dir, r_rel)));
            }

            bundles.insert(
                pn.to_string(),
                ProfileBundle {
                    name: pn.to_string(),
                    profile: prof,
                    det,
                    read,
                    chk,
                    code,
                    rescore,
                    models_map,
                },
            );
        }

        let dprof = default_prof.ok_or("No profiles loaded")?;

        #[cfg(feature = "seal")]
        let seal = {
            let s1_p = resolve_model_path(ocr_dir, "models/s1v4/s1.onnx");
            let s2_p = resolve_model_path(ocr_dir, "models/s1v4/s2.onnx");
            if s1_p.exists() && s2_p.exists() {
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
            resolve_model_path(ocr_dir, t_rel)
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
        let g_full = ocr_to_gray(rgb, pol);
        #[cfg(feature = "table")]
        let base_tf_long = 1024usize;
        #[cfg(not(feature = "table"))]
        let base_tf_long = 1024usize;
        let view = prepare_active_view(&g_full, prof.detect.limit.max(1) as usize, base_tf_long);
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
        let ms_det = t0.elapsed().as_secs_f64();

        let empty_page = |ms_det: f64| -> Result<PageResultJson, String> {
            #[cfg(feature = "seal")]
            let (seals_json, ms_seal) = if do_seal {
                if let Some(sp) = &self.seal {
                    let ts = Instant::now();
                    let sr: Vec<SealJson> = sp.detect(rgb)?.into_iter().map(Into::into).collect();
                    (serde_json::to_value(sr).unwrap(), ts.elapsed().as_secs_f64())
                } else {
                    (serde_json::json!([]), 0.0)
                }
            } else {
                (serde_json::json!([]), 0.0)
            };
            #[cfg(not(feature = "seal"))]
            let (seals_json, ms_seal) = (serde_json::json!([]), 0.0);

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
                table_info: serde_json::json!({}),
                w: rgb.w,
                h: rgb.h,
                lines: Vec::new(),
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
        let side = sum_tall > 0.6 * sum_all;
        let w0 = g.w as f32;
        let (g_or, r_quads): (GrayImage, Vec<Quad>) = if side {
            let gr = rot90_u8(g, 1);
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
            (gr, rq)
        } else {
            (g.clone(), q.clone())
        };
        let sp = prof.read.vertical == "restack";
        let mut keep = Vec::new();
        let mut cs = Vec::new();
        for (idx, qq) in r_quads.iter().enumerate() {
            if let Some(c) = crop(&g_or, qq, pol, sp) {
                keep.push(idx);
                cs.push(c);
            }
        }
        let ms_crop = t1.elapsed().as_secs_f64();

        if cs.is_empty() {
            return empty_page(ms_det);
        }

        let t2 = Instant::now();
        let (mut p_chk, ex_chk) = b.chk.check(&cs)?;
        let wt: Vec<f32> = cs.iter().map(|c| c.w as f32).collect();
        let sum_dn: f32 = p_chk.iter().zip(wt.iter()).map(|(p, &w)| p[1] * w).sum();
        let sum_up: f32 = p_chk.iter().zip(wt.iter()).map(|(p, &w)| p[0] * w).sum();
        let up = sum_dn > sum_up;
        if up {
            cs = cs.into_iter().map(|c| rot180_u8(&c)).collect();
            for p in &mut p_chk {
                p.swap(0, 1);
            }
        }
        let mut fl = vec![false; cs.len()];
        if prof.check.flip <= 1.0 && cs.len() >= 2 {
            let cy: Vec<f32> = (0..cs.len())
                .map(|k| {
                    let qq = &r_quads[keep[k]];
                    0.25 * (qq[0][1] + qq[1][1] + qq[2][1] + qq[3][1])
                })
                .collect();
            let hs: Vec<f32> = (0..cs.len()).map(|k| quad_w_h(&r_quads[keep[k]]).1).collect();
            let hh = median_f32(&hs).max(8.0);
            let denom = 2.0 * (4.0 * hh) * (4.0 * hh);
            let d: Vec<f32> = p_chk
                .iter()
                .zip(wt.iter())
                .map(|(p, &w)| (p[1] - p[0]) * w.sqrt())
                .collect();
            for k in 0..cs.len() {
                let mut vote = 0.0f32;
                for j in 0..cs.len() {
                    let dy = cy[k] - cy[j];
                    vote += (-dy * dy / denom).exp() * d[j];
                }
                if vote > 0.0 && p_chk[k][0] < prof.check.flip {
                    cs[k] = rot180_u8(&cs[k]);
                    p_chk[k].swap(0, 1);
                    fl[k] = true;
                }
            }
        }
        let mut vert = vec![false; cs.len()];
        if sp {
            let mut tall_idx = Vec::new();
            let mut tall_cur = Vec::new();
            let mut tall_alt = Vec::new();
            for k in 0..cs.len() {
                let qq = &r_quads[keep[k]];
                if is_tall(qq) {
                    if let Some(a) = crop_restack(&g_or, qq, pol) {
                        let a_or = if up != fl[k] { rot180_u8(&a) } else { a };
                        tall_idx.push(k);
                        tall_cur.push(cs[k].clone());
                        tall_alt.push(a_or);
                    }
                }
            }
            if !tall_idx.is_empty() {
                let r0 = b.read.run(&tall_cur, false, 0)?;
                let r1 = b.read.run(&tall_alt, false, 0)?;
                for ((k, alt), (o0, o1)) in tall_idx
                    .into_iter()
                    .zip(tall_alt.into_iter())
                    .zip(r0.into_iter().zip(r1.into_iter()))
                {
                    if o1.conf > o0.conf {
                        cs[k] = alt;
                        vert[k] = true;
                    }
                }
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

        // Run main line reading, residual recovery, and seal detection in parallel via rayon::join
        let t_par = Instant::now();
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
                        let res = recover_residual(&g_or, &kept_quads, up, pol, sp, &back_pt, &b.chk, &b.read, prof.check.accept, prof.check.p_hand);
                        (res, tr.elapsed().as_secs_f64())
                    },
                    || {
                        #[cfg(feature = "seal")]
                        {
                            if do_seal {
                                if let Some(sp) = &self.seal {
                                    let ts = Instant::now();
                                    let sr = sp.oriented(rgb, side, up).map(|v| v.into_iter().map(SealJson::from).collect::<Vec<_>>());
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
        let _ = t_par;
        let (main_outs, ms_read) = (mres.0?, mres.1);
        let (rec_raw, ms_rec) = (rec_res.0?, rec_res.1);
        #[cfg(feature = "seal")]
        let (seals_json, ms_seal) = match seal_res.0 {
            Some(sr) => (serde_json::to_value(sr?).unwrap(), seal_res.1),
            None => (serde_json::json!([]), 0.0),
        };
        #[cfg(not(feature = "seal"))]
        let (seals_json, ms_seal) = {
            let _ = seal_res;
            (serde_json::json!([]), 0.0)
        };

        let mut good = Vec::new();
        let mut rd: Vec<String> = Vec::new();
        let mut cf: Vec<f32> = Vec::new();
        let mut mc: Vec<f32> = Vec::new();
        let mut who: Vec<&'static str> = Vec::new();
        let mut topks = Vec::new();

        for (k, mo) in main_outs.iter().enumerate() {
            if p_chk[k][2] >= prof.check.drop && mo.conf < prof.check.drop_conf {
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
            topks.push(if !vert[k] { mo.topk.clone() } else { None });
        }

        if let Some(rs) = &b.rescore {
            if !good.is_empty() {
                rd = rs.rescore_lines(&rd, &topks)?;
            }
        }
        if let Some(cspec) = &b.code {
            let mut code_idx = Vec::new();
            let mut all_crops = Vec::new();
            let mut span_jobs: Vec<(usize, usize, usize, Vec<char>, Vec<f32>)> = Vec::new();
            for (j, &k) in good.iter().enumerate() {
                if who[j] != "main" || vert[k] {
                    continue;
                }
                if cspec.eligible(&rd[j], mc[j]) {
                    code_idx.push(j);
                    all_crops.push(cs[k].clone());
                } else if mc[j] < cspec.conf_th && !rd[j].chars().all(|c| cspec.char_set.contains(&c)) {
                    let mo = &main_outs[k];
                    for (a_i, b_i, sub_c, probs_c, pad_im) in
                        cspec.extract_subspans(&rd[j], &mo.raw_ids, &mo.raw_probs, &cs[k])
                    {
                        span_jobs.push((j, a_i, b_i, sub_c, probs_c));
                        all_crops.push(pad_im);
                    }
                }
            }
            let n_full = code_idx.len();
            if !all_crops.is_empty() {
                let mut span_crops_reordered = Vec::new();
                // Reorder all_crops so full-line crops come first, then span_jobs crops
                all_crops.clear();
                for &j in &code_idx {
                    all_crops.push(cs[good[j]].clone());
                }
                for &(j, a_i, b_i, _, _) in &span_jobs {
                    let k = good[j];
                    let mo = &main_outs[k];
                    for (sa, sb, _, _, pad_im) in
                        cspec.extract_subspans(&rd[j], &mo.raw_ids, &mo.raw_probs, &cs[k])
                    {
                        if sa == a_i && sb == b_i {
                            span_crops_reordered.push(pad_im);
                            break;
                        }
                    }
                }
                all_crops.extend(span_crops_reordered);
                let c_outs = cspec.read.run(&all_crops, false, 0)?;
                for (&j, co) in code_idx.iter().zip(c_outs.iter().take(n_full)) {
                    let has_a = rd[j].chars().any(|c| c.is_ascii_alphabetic());
                    let thr_cf = if has_a { cf[j] - 0.02 } else { cf[j] + 0.005 };
                    if !co.text.is_empty() && co.conf >= thr_cf {
                        if rd[j].contains(',') && co.text.contains('.') && rd[j].replace(',', ".") == co.text {
                            continue;
                        }
                        rd[j] = co.text.clone();
                        cf[j] = co.conf;
                        who[j] = "code";
                    }
                }
                if !span_jobs.is_empty() {
                    let mut by_line: std::collections::HashMap<usize, Vec<(usize, usize, Vec<char>)>> =
                        std::collections::HashMap::new();
                    for ((j, a_i, b_i, sub_c, probs_c), co) in
                        span_jobs.into_iter().zip(c_outs.into_iter().skip(n_full))
                    {
                        let l_txt = rd[j].chars().count();
                        let rep = crate::reader::CodeSpecialist::apply_subspan(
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

        let mut det_lines = Vec::new();
        for (j, &k) in good.iter().enumerate() {
            if rd[j].is_empty() {
                continue;
            }
            let qb = q[keep[k]];
            let rbox = [
                [(qb[0][0] * 10.0).round() / 10.0, (qb[0][1] * 10.0).round() / 10.0],
                [(qb[1][0] * 10.0).round() / 10.0, (qb[1][1] * 10.0).round() / 10.0],
                [(qb[2][0] * 10.0).round() / 10.0, (qb[2][1] * 10.0).round() / 10.0],
                [(qb[3][0] * 10.0).round() / 10.0, (qb[3][1] * 10.0).round() / 10.0],
            ];
            let script = if ex_chk[k][1] >= ex_chk[k][2] && ex_chk[k][1] >= ex_chk[k][3] {
                "日本語"
            } else if ex_chk[k][2] >= ex_chk[k][3] {
                "英数字"
            } else {
                "その他"
            };
            let is_hand = ex_chk[k][0] >= prof.check.p_hand;
            det_lines.push(LineJson {
                box_quad: rbox,
                text: rd[j].clone(),
                conf: (cf[j] * 1000.0).round() / 1000.0,
                p_text: ((1.0 - p_chk[k][2]) * 1000.0).round() / 1000.0,
                src: "det",
                kind: if is_hand { "手書き" } else { "印字" },
                script,
                check: cf[j] < prof.check.flag_conf || is_hand || ex_chk[k][3] >= 0.5,
                p_ok: None,
                reader: who[j],
                agree: None,
                sim: None,
                min_conf: Some(mc[j]),
                diff: None,
                vert: vert[k],
            });
        }

        let filtered_rec = filter_dup_rec(&det_lines, rec_raw);
        let ms_ocr = t_all.elapsed().as_secs_f64();

        let mut all_lines = det_lines;
        all_lines.extend(filtered_rec);

        let use_table = do_table && self.table_enabled_at_boot;
        #[cfg(feature = "table")]
        let (mut tabs_vec, table_info_json, ms_tab) = if use_table {
            let tt = Instant::now();
            let tf = self.get_table_finder()?;
            let g_page = if view.is_active {
                let gw = rgb.crop_rect(view.rx0, view.ry0, view.rx1, view.ry1).to_gray();
                if g.w != view.rw || g.h != view.rh {
                    resize_bicubic_u8(&gw, g.w, g.h)
                } else {
                    gw
                }
            } else {
                rgb.to_gray()
            };
            let (raw_tables, g_tab, tinfo) = tf.oriented_with_long(&g_page, side, up, view.tf_long)?;
            let k_rot = usize::from(side) + if up { 2 } else { 0 };
            let g_read_owned = if k_rot > 0 { Some(rot90_u8(g, k_rot)) } else { None };
            let g_read: &GrayImage = g_read_owned.as_ref().unwrap_or(g);
            let ol_input: Vec<(Quad, String, f32)> = reading_order(&all_lines)
                .iter()
                .map(|o| {
                    let rpts = rot_pts_flat(&o.box_quad, k_rot, g.w, g.h);
                    ([rpts[0], rpts[1], rpts[2], rpts[3]], o.text.clone(), o.conf)
                })
                .collect();
            let (mut tabs, rec_tab) = finish_tables(
                &raw_tables,
                &g_tab,
                g_read,
                g.w,
                g.h,
                &ol_input,
                side,
                up,
                Some(&b.read),
                pol,
                b.code.as_deref(),
                view.ys_scale,
            )?;
            for (q_back, txt, cval) in rec_tab {
                all_lines.push(LineJson {
                    box_quad: q_back,
                    text: txt,
                    conf: cval,
                    p_text: 1.0,
                    src: "tab",
                    kind: "印字",
                    script: "その他",
                    check: false,
                    p_ok: None,
                    reader: "main",
                    agree: None,
                    sim: None,
                    min_conf: Some(cval),
                    diff: None,
                    vert: false,
                });
            }

            // Mixed-page local squashed-table de-squash (M2-local)
            if (view.ys_scale - 1.0).abs() < 1e-3 && !raw_tables.is_empty() {
                for (ti, rt) in raw_tables.iter().enumerate() {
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
                            let max_px_det = (prof.detect.limit as f64) * (prof.detect.limit as f64 * 0.72);
                            let loc_det_lim = ((max_px_det * sw as f64 / (sh_up as f64).max(1.0)).sqrt().round() as usize)
                                .max(prof.detect.limit.max(1) as usize)
                                .min(2240);
                            let max_px_tf = 1024.0f64 * (1024.0 * 0.72);
                            let loc_tf_long = ((max_px_tf * sw as f64 / (sh_up as f64).max(1.0)).sqrt().round() as usize)
                                .max(1024)
                                .min(1920);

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
                                    if let Some(c) = crop(&g_sub_read, qq, pol, false) {
                                        l_keep.push(idx);
                                        l_cs.push(c);
                                    }
                                }
                                let mut loc_ol: Vec<(Quad, String, f32)> = Vec::new();
                                let mut loc_line_jsons: Vec<LineJson> = Vec::new();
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
                                    let (lp_chk, lex_chk) = b.chk.check(&l_cs)?;
                                    let lm_outs = b.read.run(&l_cs, false, want_topk)?;
                                    let mut l_good = Vec::new();
                                    let mut l_rd = Vec::new();
                                    let mut l_cf = Vec::new();
                                    let mut l_mc = Vec::new();
                                    let mut l_who: Vec<&'static str> = Vec::new();
                                    let mut l_topks = Vec::new();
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
                                                if !o.text.is_empty() && o.conf >= l_cf[j] - 0.02 {
                                                    l_rd[j] = o.text;
                                                    l_cf[j] = o.conf;
                                                    l_who[j] = "code";
                                                }
                                            }
                                        }
                                    }
                                    for (j, &k_i) in l_good.iter().enumerate() {
                                        if l_rd[j].is_empty() {
                                            continue;
                                        }
                                        let qb = lq[l_keep[k_i]];
                                        loc_ol.push((qb, l_rd[j].clone(), l_cf[j]));
                                        let script = if lex_chk[k_i][1] >= lex_chk[k_i][2] && lex_chk[k_i][1] >= lex_chk[k_i][3] {
                                            "日本語"
                                        } else if lex_chk[k_i][2] >= lex_chk[k_i][3] {
                                            "英数字"
                                        } else {
                                            "その他"
                                        };
                                        let is_hand = lex_chk[k_i][0] >= prof.check.p_hand;
                                        loc_line_jsons.push(LineJson {
                                            box_quad: unmap_loc(&qb),
                                            text: l_rd[j].clone(),
                                            conf: (l_cf[j] * 1000.0).round() / 1000.0,
                                            p_text: ((1.0 - lp_chk[k_i][2]) * 1000.0).round() / 1000.0,
                                            src: "det",
                                            kind: if is_hand { "手書き" } else { "印字" },
                                            script,
                                            check: l_cf[j] < prof.check.flag_conf || is_hand || lex_chk[k_i][3] >= 0.5,
                                            p_ok: None,
                                            reader: l_who[j],
                                            agree: None,
                                            sim: None,
                                            min_conf: Some(l_mc[j]),
                                            diff: None,
                                            vert: false,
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
                                )?;
                                if let Some(best_loc) = loc_tabs
                                    .into_iter()
                                    .filter(|lt| lt.n_cols >= rt.n_cols)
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
                                        let rpts = rot_pts_flat(&o.box_quad, k_rot, g.w, g.h);
                                        let q4 = [rpts[0], rpts[1], rpts[2], rpts[3]];
                                        let [cx, cy] = quad_center(&q4);
                                        !(cx >= bx0 && cx <= bx1 && cy >= by0 && cy <= by1)
                                    });
                                    all_lines.extend(loc_line_jsons);
                                    for (lq_b, l_txt, l_cf) in loc_rec {
                                        all_lines.push(LineJson {
                                            box_quad: unmap_loc(&lq_b),
                                            text: l_txt,
                                            conf: l_cf,
                                            p_text: 1.0,
                                            src: "tab",
                                            kind: "印字",
                                            script: "その他",
                                            check: false,
                                            p_ok: None,
                                            reader: "main",
                                            agree: None,
                                            sim: None,
                                            min_conf: Some(l_cf),
                                            diff: None,
                                            vert: false,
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
            for o in &mut all_lines {
                o.box_quad = view.map_quad(&o.box_quad);
            }
            for t in &mut tabs_vec {
                t.box_poly = view.map_quad(&t.box_poly);
                for c in &mut t.cells {
                    c.poly = view.map_quad(&c.poly);
                }
            }
        }
        let tables_json = if use_table {
            serde_json::to_value(tabs_vec).unwrap()
        } else {
            serde_json::json!([])
        };
        #[cfg(not(feature = "table"))]
        let (tables_json, table_info_json, ms_tab) = {
            if view.is_active {
                for o in &mut all_lines {
                    o.box_quad = view.map_quad(&o.box_quad);
                }
            }
            let _ = use_table;
            (serde_json::json!([]), serde_json::json!({}), 0.0f64)
        };

        let ordered_lines = reading_order(&all_lines);
        let mut models_used = b.models_map.clone();
        #[cfg(feature = "seal")]
        if do_seal {
            if let Some(sp) = &self.seal {
                models_used.insert("seal".into(), sp.models_desc.clone());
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
    let mut out = Vec::new();
    let inv_s = if s < 0.92 { 1.0 / s } else { 1.0 };
    for k in 1..n2 {
        let [x, y, bw, bh, _] = st2[k];
        if (bh as f32) > 2.2 * th || bw < 3 || (bw as f32) > 30.0 * th {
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
        if npx < 10 {
            continue;
        }
        let hh = ((y1 - y0) as f32).max(0.7 * th);
        let cy = 0.5 * (y0 + y1) as f32;
        let px = 0.25 * hh;
        out.push([
            [(x0 as f32 - px) * inv_s, (cy - hh * 0.6) * inv_s],
            [(x1 as f32 + px) * inv_s, (cy - hh * 0.6) * inv_s],
            [(x1 as f32 + px) * inv_s, (cy + hh * 0.6) * inv_s],
            [(x0 as f32 - px) * inv_s, (cy + hh * 0.6) * inv_s],
        ]);
        if out.len() >= max_cand {
            break;
        }
    }
    out
}

fn recover_residual<F: Fn([f32; 2]) -> [f32; 2]>(
    g_or: &GrayImage,
    kept_quads: &[Quad],
    up: bool,
    pol: &str,
    sp: bool,
    back_pt: &F,
    chk: &LineChecker,
    read: &LineReader,
    accept: f32,
    p_hand: f32,
) -> Result<Vec<LineJson>, String> {
    let cands = find_residual(g_or, kept_quads, 250, 1400);
    if cands.is_empty() {
        return Ok(Vec::new());
    }
    let mut ok_idx = Vec::new();
    let mut cc = Vec::new();
    for (k, q) in cands.iter().enumerate() {
        if let Some(im) = crop(g_or, q, pol, sp) {
            ok_idx.push(k);
            cc.push(if up { rot180_u8(&im) } else { im });
        }
    }
    if cc.is_empty() {
        return Ok(Vec::new());
    }
    let (p2, e2) = chk.check(&cc)?;
    let mut sel = Vec::new();
    let mut sel_crops = Vec::new();
    for k in 0..cc.len() {
        if p2[k][0] >= accept {
            sel.push(k);
            sel_crops.push(cc[k].clone());
        }
    }
    if sel.is_empty() {
        return Ok(Vec::new());
    }
    let r3 = read.run(&sel_crops, false, 0)?;
    let mut out = Vec::new();
    for (k, mo) in sel.into_iter().zip(r3) {
        if mo.text.is_empty() || mo.conf < 0.5 {
            continue;
        }
        let q = cands[ok_idx[k]];
        let qb = [back_pt(q[0]), back_pt(q[1]), back_pt(q[2]), back_pt(q[3])];
        let rbox = [
            [(qb[0][0] * 10.0).round() / 10.0, (qb[0][1] * 10.0).round() / 10.0],
            [(qb[1][0] * 10.0).round() / 10.0, (qb[1][1] * 10.0).round() / 10.0],
            [(qb[2][0] * 10.0).round() / 10.0, (qb[2][1] * 10.0).round() / 10.0],
            [(qb[3][0] * 10.0).round() / 10.0, (qb[3][1] * 10.0).round() / 10.0],
        ];
        let is_hand = e2[k][0] >= p_hand;
        let script = if e2[k][1] >= e2[k][2] && e2[k][1] >= e2[k][3] {
            "日本語"
        } else if e2[k][2] >= e2[k][3] {
            "英数字"
        } else {
            "その他"
        };
        out.push(LineJson {
            box_quad: rbox,
            text: mo.text,
            conf: (mo.conf * 1000.0).round() / 1000.0,
            p_text: (p2[k][0] * 1000.0).round() / 1000.0,
            src: "rec",
            kind: if is_hand { "手書き" } else { "印字" },
            script,
            check: true,
            p_ok: None,
            reader: "main",
            agree: None,
            sim: None,
            min_conf: None,
            diff: None,
            vert: false,
        });
    }
    Ok(out)
}

fn filter_dup_rec(det_lines: &[LineJson], rec_lines: Vec<LineJson>) -> Vec<LineJson> {
    if det_lines.is_empty() || rec_lines.is_empty() {
        return rec_lines;
    }
    let db: Vec<[f32; 4]> = det_lines
        .iter()
        .filter(|o| o.conf >= 0.65)
        .map(|o| {
            [
                o.box_quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min),
                o.box_quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min),
                o.box_quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max),
                o.box_quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max),
            ]
        })
        .collect();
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
        if (cov_cnt as f32 / 200.0) < 0.75 {
            kept.push(r);
        }
    }
    kept
}

pub fn reading_order(lines: &[LineJson]) -> Vec<LineJson> {
    if lines.is_empty() {
        return Vec::new();
    }
    let mut items: Vec<(f32, f32, f32, &LineJson)> = lines
        .iter()
        .map(|o| {
            let y0 = o.box_quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
            let y1 = o.box_quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
            let x0 = o.box_quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            (0.5 * (y0 + y1), (y1 - y0).max(1.0), x0, o)
        })
        .collect();
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let hs: Vec<f32> = items.iter().map(|z| z.1).collect();
    let tol = 8.0f32.max(0.42 * median_f32(&hs));
    let mut rows: Vec<(f32, f32, Vec<(f32, &LineJson)>)> = Vec::new();
    for (yc, h, x0, o) in items {
        if let Some(last) = rows.last_mut() {
            if (yc - last.0).abs() <= tol.min(0.50 * h.min(last.1)) {
                let n = last.2.len() as f32;
                last.0 = (last.0 * n + yc) / (n + 1.0);
                last.1 = last.1.min(h);
                last.2.push((x0, o));
                continue;
            }
        }
        rows.push((yc, h, vec![(x0, o)]));
    }
    let mut out = Vec::with_capacity(lines.len());
    for (_, _, mut ritems) in rows {
        ritems.sort_by(|a, b| a.0.total_cmp(&b.0));
        out.extend(ritems.into_iter().map(|(_, o)| o.clone()));
    }
    out
}
