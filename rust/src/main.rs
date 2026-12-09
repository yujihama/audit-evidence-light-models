mod det;
mod imgproc;
mod npz;
mod ort_api;
mod pipeline;
mod profile;
mod reader;
#[cfg(feature = "seal")]
mod seal;
#[cfg(feature = "table")]
mod table;

use axum::{
    body::Bytes,
    extract::{Query, State},
    http::{header, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use base64::Engine as _;
use imgproc::RgbImage;
use pipeline::OcrEngine;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use unicode_normalization::UnicodeNormalization;

fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, String> {
    let im = image::load_from_memory(bytes).map_err(|e| format!("Image decode failed: {e}"))?;
    let rgb = im.into_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(RgbImage {
        w: w as usize,
        h: h as usize,
        data: rgb.into_raw(),
    })
}

fn peak_rss_mb() -> f64 {
    #[cfg(windows)]
    unsafe {
        #[repr(C)]
        struct Pmc {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        if let Ok(lib) = libloading::Library::new("kernel32.dll") {
            if let (Ok(get_proc), Ok(get_mem)) = (
                lib.get::<unsafe extern "C" fn() -> isize>(b"GetCurrentProcess\0"),
                lib.get::<unsafe extern "C" fn(isize, *mut Pmc, u32) -> i32>(b"K32GetProcessMemoryInfo\0"),
            ) {
                let mut pmc = std::mem::zeroed::<Pmc>();
                pmc.cb = std::mem::size_of::<Pmc>() as u32;
                if get_mem(get_proc(), &mut pmc, pmc.cb) != 0 {
                    return pmc.peak_working_set_size as f64 / (1024.0 * 1024.0);
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(st) = std::fs::read_to_string("/proc/self/status") {
        for ln in st.lines() {
            if let Some(rest) = ln.strip_prefix("VmHWM:") {
                let kb = rest.trim().split_whitespace().next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                if kb > 0.0 {
                    return kb / 1024.0;
                }
            }
        }
    }
    0.0
}

fn eval_norm(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.nfkc() {
        let m = match ch {
            '‐' | '‑' | '‒' | '–' | '—' | '―' | '−' | '─' | '━' => '-',
            '〇' => '○',
            '〜' | '∼' => '~',
            '’' | '‘' => '\'',
            '“' | '”' => '"',
            '\\' => '¥',
            c => c,
        };
        if !m.is_whitespace() {
            for u in m.to_uppercase() {
                out.push(u);
            }
        }
    }
    out
}

#[derive(Clone)]
struct AppState {
    engine: Arc<OcrEngine>,
    pool: Arc<rayon::ThreadPool>,
    default_profile: String,
    max_workers: usize,
}

#[derive(Deserialize)]
struct RunQuery {
    profile: Option<String>,
    seal: Option<String>,
    table: Option<String>,
    workers: Option<usize>,
}

fn flag_true(v: &Option<String>, default: bool) -> bool {
    match v.as_deref() {
        Some("0") | Some("false") | Some("False") => false,
        Some(_) => true,
        None => default,
    }
}

async fn handle_info(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let b = st.engine.bundles.get(&st.default_profile);
    let mods = b.map(|x| x.models_map.clone()).unwrap_or_default();
    let table_avail = cfg!(feature = "table") && st.engine.table_enabled_at_boot;
    Json(serde_json::json!({
        "profile": st.default_profile,
        "profiles": ["commercial", "commercial_lite", "commercial_lite_int8"],
        "workers": st.max_workers.min(4),
        "max_workers": st.max_workers,
        "table_available": table_avail,
        "table_default": false,
        "engine": "rust",
        "models": mods,
    }))
}

async fn handle_run(
    State(st): State<Arc<AppState>>,
    Query(q): Query<RunQuery>,
    body: Bytes,
) -> axum::response::Response {
    let prof = q.profile.unwrap_or_else(|| st.default_profile.clone());
    let do_seal = flag_true(&q.seal, true);
    let do_table = flag_true(&q.table, false);
    let workers_tag = q.workers.unwrap_or(1).clamp(1, st.max_workers);
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || {
        let rgb = decode_image_bytes(&body)?;
        st2.pool.install(|| {
            st2.engine
                .run_rgb(&rgb, &prof, do_seal, do_table, workers_tag, &st2.default_profile)
        })
    })
    .await;
    match res {
        Ok(Ok(out)) => (StatusCode::OK, Json(out)).into_response(),
        Ok(Err(e)) => (StatusCode::OK, Json(serde_json::json!({ "error": e }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({ "error": e.to_string() }))).into_response(),
    }
}

#[derive(Deserialize)]
struct BatchB64Req {
    images_b64: Vec<String>,
    profile: Option<String>,
    workers: Option<usize>,
    seal: Option<bool>,
    table: Option<bool>,
}

#[derive(serde::Serialize)]
struct BatchLineOk<'a> {
    k: usize,
    r: &'a pipeline::PageResultJson,
}

async fn handle_batch_b64(
    State(st): State<Arc<AppState>>,
    Json(req): Json<BatchB64Req>,
) -> impl IntoResponse {
    let prof = req.profile.unwrap_or_else(|| st.default_profile.clone());
    let do_seal = req.seal.unwrap_or(true);
    let do_table = req.table.unwrap_or(false);
    let w = req.workers.unwrap_or(4).clamp(1, st.max_workers);
    let (tx, mut rx) = mpsc::unbounded_channel::<String>();

    let st2 = st.clone();
    tokio::task::spawn_blocking(move || {
        let sem = std::sync::Arc::new(std::sync::Mutex::new(()));
        let _ = &sem;
        st2.pool.install(|| {
            req.images_b64
                .into_par_iter()
                .enumerate()
                .for_each(|(idx, b64)| {
                    let mut line = match base64::engine::general_purpose::STANDARD.decode(b64.as_bytes()) {
                        Ok(bytes) => match decode_image_bytes(&bytes) {
                            Ok(rgb) => match st2.engine.run_rgb(&rgb, &prof, do_seal, do_table, w, &st2.default_profile) {
                                Ok(r) => serde_json::to_string(&BatchLineOk { k: idx, r: &r }).unwrap(),
                                Err(e) => serde_json::to_string(&serde_json::json!({ "k": idx, "r": { "error": e } })).unwrap(),
                            },
                            Err(e) => serde_json::to_string(&serde_json::json!({ "k": idx, "r": { "error": e } })).unwrap(),
                        },
                        Err(e) => serde_json::to_string(&serde_json::json!({ "k": idx, "r": { "error": e.to_string() } })).unwrap(),
                    };
                    line.push('\n');
                    let _ = tx.send(line);
                });
        });
    });

    let mut out_body = String::new();
    while let Some(line) = rx.recv().await {
        out_body.push_str(&line);
    }
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")],
        out_body,
    )
}

fn find_ocr_dir(explicit: Option<&str>) -> PathBuf {
    if let Some(p) = explicit {
        return PathBuf::from(p);
    }
    for cand in ["../ocr", "ocr", "."] {
        let p = PathBuf::from(cand);
        if p.join("profiles").is_dir() {
            return p;
        }
    }
    PathBuf::from("ocr")
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let mut ocr_dir_arg = None;
    let mut prof = "commercial".to_string();
    let mut workers = 4usize;
    let mut do_seal = false;
    let mut do_table = false;
    let mut out_json = None;
    let mut inputs = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ocr-dir" if i + 1 < args.len() => {
                ocr_dir_arg = Some(args[i + 1].as_str());
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                prof = args[i + 1].clone();
                i += 2;
            }
            "--workers" if i + 1 < args.len() => {
                workers = args[i + 1].parse::<usize>().unwrap_or(4).max(1);
                i += 2;
            }
            "--json" if i + 1 < args.len() => {
                out_json = Some(args[i + 1].clone());
                i += 2;
            }
            "--seal" => {
                do_seal = true;
                i += 1;
            }
            "--table" => {
                do_table = true;
                i += 1;
            }
            other => {
                inputs.push(other.to_string());
                i += 1;
            }
        }
    }
    if inputs.is_empty() {
        return Err("Usage: ocr-rs run <IMAGE...> [--ocr-dir DIR] [--profile NAME] [--workers N] [--seal] [--table]".into());
    }
    let t_init = Instant::now();
    let ocr_dir = find_ocr_dir(ocr_dir_arg);
    let eng = Arc::new(OcrEngine::new(&ocr_dir, &[prof.as_str()], do_table)?);
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
    let t_work = Instant::now();
    let results: Vec<(String, pipeline::PageResultJson)> = pool.install(|| {
        inputs
            .par_iter()
            .map(|p| {
                let bytes = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
                let rgb = decode_image_bytes(&bytes)?;
                let r = eng.run_rgb(&rgb, &prof, do_seal, do_table, workers, &prof)?;
                Ok::<_, String>((p.clone(), r))
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    let work_ms = t_work.elapsed().as_secs_f64() * 1000.0;
    println!(
        "init={init_ms:.1}ms work={work_ms:.1}ms pages={} workers={workers} peak_rss={:.1}MB table_compiled={}",
        results.len(),
        peak_rss_mb(),
        cfg!(feature = "table")
    );
    for (p, r) in &results {
        println!("== {p}: {} lines ({} ms OCR, {} ms seal, {} ms table)", r.lines.len(), r.ms["OCR 合計"], r.ms["押印 合計"], r.ms["表の構造"]);
    }
    if let Some(oj) = out_json {
        let s = serde_json::to_string_pretty(&results.iter().map(|(_, r)| r).collect::<Vec<_>>()).unwrap();
        std::fs::write(oj, s).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn cmd_eval_audit_c(args: &[String]) -> Result<(), String> {
    let mut ocr_dir_arg = None;
    let mut ev_root = PathBuf::from(r"C:\Users\nyham\evidence_gpu");
    let mut prof = "commercial".to_string();
    let mut workers = 4usize;
    let mut limit_pages: Option<usize> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ocr-dir" if i + 1 < args.len() => {
                ocr_dir_arg = Some(args[i + 1].as_str());
                i += 2;
            }
            "--ev-root" if i + 1 < args.len() => {
                ev_root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                prof = args[i + 1].clone();
                i += 2;
            }
            "--workers" if i + 1 < args.len() => {
                workers = args[i + 1].parse::<usize>().unwrap_or(4).max(1);
                i += 2;
            }
            "--limit" if i + 1 < args.len() => {
                limit_pages = Some(args[i + 1].parse::<usize>().unwrap_or(379));
                i += 2;
            }
            _ => i += 1,
        }
    }
    let t_init = Instant::now();
    let ocr_dir = find_ocr_dir(ocr_dir_arg);
    let eng = Arc::new(OcrEngine::new(&ocr_dir, &[prof.as_str()], false)?);
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let gt_raw: HashMap<String, serde_json::Value> = serde_json::from_str(
        &std::fs::read_to_string(ev_root.join("ocr").join("c_gt.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    let mut pages: Vec<(usize, Vec<(f32, f32, f32, f32, String)>)> = Vec::new();
    for (k, v) in gt_raw {
        let ratio = v["fit"]["倍率"].as_f64().unwrap_or(0.0);
        if ratio < 0.3 {
            continue;
        }
        let pid = k.parse::<usize>().unwrap_or(0);
        let mut ws = Vec::new();
        if let Some(arr) = v["words"].as_array() {
            for w in arr {
                if let Some(wa) = w.as_array() {
                    if wa.len() >= 5 {
                        ws.push((
                            wa[0].as_f64().unwrap_or(0.0) as f32,
                            wa[1].as_f64().unwrap_or(0.0) as f32,
                            wa[2].as_f64().unwrap_or(0.0) as f32,
                            wa[3].as_f64().unwrap_or(0.0) as f32,
                            wa[4].as_str().unwrap_or("").to_string(),
                        ));
                    }
                }
            }
        }
        pages.push((pid, ws));
    }
    pages.sort_by_key(|p| p.0);
    if let Some(lim) = limit_pages {
        pages.truncate(lim);
    }

    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
    let t0 = Instant::now();
    let page_scores: Vec<(usize, usize)> = pool.install(|| {
        pages
            .par_iter()
            .map(|(pid, words)| {
                let img_p = ev_root.join("ocr").join("cpages").join(format!("{pid:04}.jpg"));
                let bytes = std::fs::read(&img_p).map_err(|e| format!("{}: {e}", img_p.display()))?;
                let rgb = decode_image_bytes(&bytes)?;
                let res = eng.run_rgb(&rgb, &prof, false, false, workers, &prof)?;
                let l_bbs: Vec<[f32; 4]> = res
                    .lines
                    .iter()
                    .map(|o| {
                        [
                            o.box_quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min),
                            o.box_quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min),
                            o.box_quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max),
                            o.box_quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max),
                        ]
                    })
                    .collect();
                let mut hit = 0usize;
                let mut tot = 0usize;
                for (x0, y0, x1, y1, txt) in words {
                    let gw = eval_norm(txt);
                    if gw.is_empty() {
                        continue;
                    }
                    tot += 1;
                    let area = ((x1 - x0) * (y1 - y0)).max(1e-6);
                    let mut idxs: Vec<usize> = (0..l_bbs.len())
                        .filter(|&k| {
                            let iw = (l_bbs[k][2].min(*x1) - l_bbs[k][0].max(*x0)).max(0.0);
                            let ih = (l_bbs[k][3].min(*y1) - l_bbs[k][1].max(*y0)).max(0.0);
                            iw * ih / area >= 0.5
                        })
                        .collect();
                    if idxs.is_empty() {
                        idxs = (0..l_bbs.len())
                            .filter(|&k| {
                                let iw = (l_bbs[k][2].min(*x1) - l_bbs[k][0].max(*x0)).max(0.0);
                                let ih = (l_bbs[k][3].min(*y1) - l_bbs[k][1].max(*y0)).max(0.0);
                                iw * ih / area >= 0.2
                            })
                            .collect();
                    }
                    idxs.sort_by(|&a, &b| l_bbs[a][0].total_cmp(&l_bbs[b][0]));
                    let mut joined = String::new();
                    for k in idxs {
                        joined.push_str(&res.lines[k].text);
                    }
                    if eval_norm(&joined).contains(&gw) {
                        hit += 1;
                    }
                }
                Ok::<_, String>((hit, tot))
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    let wall_s = t0.elapsed().as_secs_f64();
    let tot_hit: usize = page_scores.iter().map(|x| x.0).sum();
    let tot_words: usize = page_scores.iter().map(|x| x.1).sum();
    let acc = tot_hit as f64 / tot_words.max(1) as f64 * 100.0;
    println!(
        "== Rust eval_audit_c (profile={prof}, pages={}, workers={workers}) ==\n  cold_init={init_ms:.1}ms | wall={wall_s:.2}s ({:.1} ms/pg) | peak_rss={:.1} MB\n  all: {tot_hit}/{tot_words} ({acc:.2}%)",
        pages.len(),
        wall_s * 1000.0 / pages.len().max(1) as f64,
        peak_rss_mb()
    );
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut ocr_dir_arg = None;
    let mut port: u16 = 8766;
    let mut profile = "commercial".to_string();
    let mut max_workers = 12usize;
    let mut table_flag = true;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ocr-dir" if i + 1 < args.len() => {
                ocr_dir_arg = Some(args[i + 1].as_str());
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse::<u16>().unwrap_or(8766);
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile = args[i + 1].clone();
                i += 2;
            }
            "--workers" if i + 1 < args.len() => {
                max_workers = args[i + 1].parse::<usize>().unwrap_or(12).clamp(1, 16);
                i += 2;
            }
            "--no-table" => {
                table_flag = false;
                i += 1;
            }
            _ => i += 1,
        }
    }
    let t0 = Instant::now();
    let ocr_dir = find_ocr_dir(ocr_dir_arg);
    let eng = Arc::new(OcrEngine::new(
        &ocr_dir,
        &["commercial", "commercial_lite", "commercial_lite_int8"],
        table_flag,
    )?);
    println!(
        "ocr-rs listening on http://127.0.0.1:{port} (init={:.1}ms, rss={:.1}MB, seal={}, table_compiled={}, table_enabled={})",
        t0.elapsed().as_secs_f64() * 1000.0,
        peak_rss_mb(),
        cfg!(feature = "seal"),
        cfg!(feature = "table"),
        table_flag
    );
    let shared_pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(max_workers)
            .build()
            .map_err(|e| format!("Failed building Rayon pool: {e}"))?,
    );
    let st = Arc::new(AppState {
        engine: eng,
        pool: shared_pool,
        default_profile: profile,
        max_workers,
    });
    let rt = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
    rt.block_on(async move {
        let app = Router::new()
            .route("/info", get(handle_info))
            .route("/run", post(handle_run))
            .route("/batch_b64", post(handle_batch_b64))
            .layer(axum::extract::DefaultBodyLimit::max(120 * 1024 * 1024))
            .with_state(st);
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
            .await
            .map_err(|e| e.to_string())?;
        axum::serve(listener, app).await.map_err(|e| e.to_string())
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: ocr-rs <run|eval-audit-c|serve> [args...]");
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "run" => cmd_run(&args[2..]),
        "eval-audit-c" => cmd_eval_audit_c(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        other => Err(format!("Unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
