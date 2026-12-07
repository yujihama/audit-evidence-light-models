"""Download ONLY permissive public document pools and optionally run Apache-2.0 PP-OCRv5 pseudo-labeling.

Allowed pools (verified permissive licenses; ZERO u_ir, u_rvl, u_jdoc):
  - u_tern  : Azzindani/Tern_Business_Documents (CC0 1.0)
  - u_pol   : Isamu136/Japanese-Political-Money-OCR-with-Qwen (MIT)
  - u_kat   : katanaml-org/invoices-donut-data-v1 (MIT)
  - u_ptinv : Francisco-Cruz/InvoicesReceiptsPT (Apache-2.0)
  - u_nwpo  : boussad/northwind_PurchaseOrders (Apache-2.0)
  - u_cord  : naver-clova-ix/cord-v2 (CC BY 4.0)
  - u_sroie : jsdnrs/ICDAR2019-SROIE (CC BY 4.0)
  - u_cuad  : ginntonicfun/cuad-pdf-contracts (CC BY 4.0)
  - u_invjp : raihan-js/invoice-check-jp (CC BY 4.0)
  - u_dln   : docling-project/DocLayNet-v1.2 (CDLA-Permissive-1.0, images only for s3_clean negs)

Usage:
  python colab/fetch_permissive_pools.py DATA_ROOT TEACH_DIR [--max-per-pool 600] [--label] [--with-dln]
"""
import argparse
import json
import os
import sys
import time
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OCR_DIR = os.path.abspath(os.path.join(HERE, "..", "ocr"))
if OCR_DIR not in sys.path:
    sys.path.insert(0, OCR_DIR)

import commercial_synth as CS

# (pool_name, hf_repo, split, image_col, default_limit, label_with_ppocr)
PERMISSIVE_SOURCES = [
    ("u_invjp", "raihan-js/invoice-check-jp", "train", "image", 400, True),
    ("u_cord", "naver-clova-ix/cord-v2", "train", "image", 600, True),
    ("u_sroie", "jsdnrs/ICDAR2019-SROIE", "train", "image", 600, True),
    ("u_kat", "katanaml-org/invoices-donut-data-v1", "train", "image", 200, True),
    ("u_ptinv", "Francisco-Cruz/InvoicesReceiptsPT", "train", "image", 120, True),
    ("u_nwpo", "boussad/northwind_PurchaseOrders", "train", "image", 60, True),
    ("u_cuad", "ginntonicfun/cuad-pdf-contracts", "train", "image", 295, True),
    ("u_pol", "Isamu136/Japanese-Political-Money-OCR-with-Qwen", "train", "image", 400, True),
    ("u_tern", "Azzindani/Tern_Business_Documents", "train", "image", 500, True),
    ("u_dln", "docling-project/DocLayNet-v1.2", "train", "image", 1500, False),
]


def _save_resized(pil_img, out_path, max_side=1414):
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        rgb = rgb.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), resample=2)
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(out_path)
    return bgr.shape[1], bgr.shape[0]


def _extract_pil(row, col):
    import io
    from PIL import Image
    im = row.get(col)
    if im is None:
        for alt in ("image", "img", "png", "jpg"):
            if row.get(alt) is not None:
                im = row[alt]
                break
    if im is None:
        return None
    if isinstance(im, dict) and im.get("bytes"):
        return Image.open(io.BytesIO(im["bytes"]))
    if hasattr(im, "convert"):
        return im
    return None


def _fetch_loose_tree(repo, pdir, pool, lim, deadline, start_cnt=0):
    import io, requests
    from PIL import Image
    from huggingface_hub import HfApi, hf_hub_url
    api = HfApi()
    cnt = start_cnt
    seen = 0
    for item in api.list_repo_tree(repo_id=repo, repo_type="dataset", recursive=True):
        if cnt >= lim or time.time() > deadline:
            break
        path = getattr(item, "path", "")
        if not path.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        seen += 1
        if seen <= start_cnt:
            continue
        url = hf_hub_url(repo_id=repo, filename=path, repo_type="dataset")
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            im = Image.open(io.BytesIO(resp.content))
            _save_resized(im, os.path.join(pdir, f"{pool}_{cnt:05d}.jpg"))
            cnt += 1
            if cnt % 100 == 0:
                print(f"[fetch] {pool}: {cnt}/{lim}", flush=True)
        except Exception:
            continue
    return cnt


def fetch_pools(data_root, max_per_pool=None, with_dln=False):
    from datasets import load_dataset
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "15")
    for pool, repo, split, col, def_lim, _ in PERMISSIVE_SOURCES:
        if pool == "u_dln" and not with_dln:
            print("[fetch] skipping u_dln (negatives only; pass --with-dln to fetch)", flush=True)
            continue
        assert pool in CS.ALLOWED_POOLS and pool not in CS.FORBIDDEN_POOLS
        pdir = os.path.join(data_root, pool)
        os.makedirs(pdir, exist_ok=True)
        lim = min(def_lim, max_per_pool) if max_per_pool else def_lim
        existing = len([f for f in os.listdir(pdir) if f.endswith(".jpg")])
        if existing >= lim:
            print(f"[fetch] {pool}: already has {existing} images (>= {lim}), skipping", flush=True)
            continue
        print(f"[fetch] {pool}: streaming {lim} from {repo}...", flush=True)
        deadline = time.time() + 105
        cnt = existing
        try:
            if pool in ("u_pol", "u_tern"):
                cnt = _fetch_loose_tree(repo, pdir, pool, lim, deadline, start_cnt=existing)
            else:
                ds = load_dataset(repo, split=split, streaming=True)
                for idx, row in enumerate(ds):
                    if cnt >= lim or time.time() > deadline:
                        break
                    im = _extract_pil(row, col)
                    if im is None:
                        continue
                    _save_resized(im, os.path.join(pdir, f"{pool}_{cnt:05d}.jpg"))
                    cnt += 1
                    if cnt % 100 == 0:
                        print(f"[fetch] {pool}: {cnt}/{lim}", flush=True)
        except Exception as e:
            print(f"[fetch] {pool}: skipped after error ({type(e).__name__}: {e})", flush=True)
        print(f"[fetch] {pool}: saved {cnt} images", flush=True)


def label_pools(data_root, teach_dir):
    """Run Apache-2.0 PP-OCRv5 server pseudo-labeling on permissive pools (never u_ir/u_rvl/u_jdoc)."""
    from rapidocr import RapidOCR
    from rapidocr.utils.typings import LangRec, OCRVersion, ModelType
    import onnxruntime as ort
    os.makedirs(teach_dir, exist_ok=True)
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    use_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    base_params = {
        "Global.log_level": "error",
        "Global.use_cls": False,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.SERVER,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.SERVER,
        "Rec.lang_type": LangRec.CH,
    }
    eng = None
    if use_cuda:
        try:
            eng = RapidOCR(params={**base_params, "EngineConfig.onnxruntime.use_cuda": True})
            print("[label] RapidOCR using CUDAExecutionProvider", flush=True)
        except Exception as e:
            print(f"[label] CUDA init fallback to CPU ({e})", flush=True)
            eng = None
    if eng is None:
        eng = RapidOCR(params=base_params)
        print("[label] RapidOCR using CPUExecutionProvider", flush=True)
    for pool, _, _, _, _, do_label in PERMISSIVE_SOURCES:
        if not do_label:
            continue
        out_json = os.path.join(teach_dir, f"{pool}.0.json")
        if os.path.exists(out_json):
            print(f"[label] {pool}: {out_json} exists, skipping", flush=True)
            continue
        pdir = os.path.join(data_root, pool)
        if not os.path.isdir(pdir):
            continue
        ann = {}
        t0 = time.time()
        files = sorted(f for f in os.listdir(pdir) if f.endswith(".jpg"))
        for idx, fn in enumerate(files, 1):
            im = cv2.imdecode(np.fromfile(os.path.join(pdir, fn), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            r = eng(im)
            h, w = im.shape[:2]
            ann[fn] = {
                "wh": [w, h],
                "boxes": [] if r.boxes is None else np.asarray(r.boxes, np.float32).tolist(),
                "txts": [] if r.txts is None else list(r.txts),
                "scores": [] if r.scores is None else [float(s) for s in r.scores],
            }
            if idx % 100 == 0 or idx == len(files):
                print(f"[label] {pool}: {idx}/{len(files)} ({time.time() - t0:.1f}s)", flush=True)
        json.dump(ann, open(out_json, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[label] {pool}: labeled {len(ann)} pages -> {out_json}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("teach_dir")
    ap.add_argument("--max-per-pool", type=int, default=None)
    ap.add_argument("--label", action="store_true")
    ap.add_argument("--with-dln", action="store_true")
    args = ap.parse_args()
    fetch_pools(args.data_root, args.max_per_pool, with_dln=args.with_dln)
    if args.label:
        label_pools(args.data_root, args.teach_dir)
