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
  python colab/fetch_permissive_pools.py DATA_ROOT TEACH_DIR [--max-per-pool 600] [--label]
"""
import argparse
import json
import os
import sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OCR_DIR = os.path.abspath(os.path.join(HERE, "..", "ocr"))
if OCR_DIR not in sys.path:
    sys.path.insert(0, OCR_DIR)

import commercial_synth as CS

# (pool_name, hf_repo, split, image_col, default_limit, label_with_ppocr)
PERMISSIVE_SOURCES = [
    ("u_tern", "Azzindani/Tern_Business_Documents", "train", "image", 500, True),
    ("u_pol", "Isamu136/Japanese-Political-Money-OCR-with-Qwen", "train", "image", 400, True),
    ("u_kat", "katanaml-org/invoices-donut-data-v1", "train", "image", 200, True),
    ("u_ptinv", "Francisco-Cruz/InvoicesReceiptsPT", "train", "image", 120, True),
    ("u_nwpo", "boussad/northwind_PurchaseOrders", "train", "image", 60, True),
    ("u_cord", "naver-clova-ix/cord-v2", "train", "image", 600, True),
    ("u_sroie", "jsdnrs/ICDAR2019-SROIE", "train", "image", 600, True),
    ("u_cuad", "ginntonicfun/cuad-pdf-contracts", "train", "image", 295, True),
    ("u_invjp", "raihan-js/invoice-check-jp", "train", "image", 400, True),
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


def fetch_pools(data_root, max_per_pool=None):
    from datasets import load_dataset
    for pool, repo, split, col, def_lim, _ in PERMISSIVE_SOURCES:
        assert pool in CS.ALLOWED_POOLS and pool not in CS.FORBIDDEN_POOLS
        pdir = os.path.join(data_root, pool)
        os.makedirs(pdir, exist_ok=True)
        lim = min(def_lim, max_per_pool) if max_per_pool else def_lim
        existing = len([f for f in os.listdir(pdir) if f.endswith(".jpg")])
        if existing >= lim:
            print(f"[fetch] {pool}: already has {existing} images (>= {lim}), skipping", flush=True)
            continue
        print(f"[fetch] {pool}: streaming {lim} from {repo}...", flush=True)
        ds = load_dataset(repo, split=split, streaming=True)
        cnt = 0
        for idx, row in enumerate(ds):
            if cnt >= lim:
                break
            im = row.get(col)
            if im is None:
                continue
            out_path = os.path.join(pdir, f"{pool}_{idx:05d}.jpg")
            _save_resized(im, out_path)
            cnt += 1
        print(f"[fetch] {pool}: saved {cnt} images", flush=True)


def label_pools(data_root, teach_dir):
    """Run Apache-2.0 PP-OCRv5 server pseudo-labeling on permissive pools (never u_ir/u_rvl/u_jdoc)."""
    from rapidocr import RapidOCR
    from rapidocr.utils.typings import LangRec, OCRVersion, ModelType
    os.makedirs(teach_dir, exist_ok=True)
    eng = RapidOCR(params={
        "Global.log_level": "error",
        "Global.use_cls": False,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.SERVER,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.SERVER,
        "Rec.lang_type": LangRec.CH,
    })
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
        files = sorted(f for f in os.listdir(pdir) if f.endswith(".jpg"))
        for fn in files:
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
        json.dump(ann, open(out_json, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[label] {pool}: labeled {len(ann)} pages -> {out_json}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("teach_dir")
    ap.add_argument("--max-per-pool", type=int, default=None)
    ap.add_argument("--label", action="store_true")
    args = ap.parse_args()
    fetch_pools(args.data_root, args.max_per_pool)
    if args.label:
        label_pools(args.data_root, args.teach_dir)
