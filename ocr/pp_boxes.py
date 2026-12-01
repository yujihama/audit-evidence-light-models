"""比較用: C の各ページ画像(cpages/NNNN.jpg)を PP-OCRv5(rapidocr、mobile、CPU)にかけ、行の位置・文字・時間を記録する。
usage: python pp_boxes.py PAGES_DIR OUT.json PART NPARTS THREADS   環境変数 DET_LIMIT = 検出にかける画像の長辺の上限(未指定なら元の大きさ)"""
import glob, json, os, sys, time
import numpy as np, cv2
from rapidocr import RapidOCR
from rapidocr.utils.typings import LangRec, OCRVersion, ModelType
part, n, th = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); lim = os.environ.get("DET_LIMIT")
eng = RapidOCR(params={"Global.log_level": "error", "Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": ModelType.MOBILE, "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.lang_type": LangRec.CH, "Rec.model_type": ModelType.MOBILE, "EngineConfig.onnxruntime.intra_op_num_threads": th, **({"Det.limit_side_len": int(lim), "Det.limit_type": "max"} if lim else {})})
out = {}; t0 = time.time()
for f in sorted(glob.glob(sys.argv[1] + "/*.jpg")):
    i = int(os.path.basename(f)[:4])
    if i % n != part: continue
    img = cv2.imread(f, cv2.IMREAD_COLOR); t = time.time(); r = eng(img); sec = time.time() - t
    out[i] = {"boxes": [] if r.boxes is None else np.asarray(r.boxes).round(1).tolist(), "txts": [] if r.txts is None else list(r.txts), "scores": [] if r.scores is None else [round(float(s), 3) for s in r.scores], "sec": round(sec, 3), "elapse": [round(float(e), 3) for e in (getattr(r, "elapse_list", None) or []) if e is not None]}
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("PPDONE", part, len(out), "pages", round(time.time() - t0), "s | sec/page mean", round(float(np.mean([v["sec"] for v in out.values()])), 2), "median", round(float(np.median([v["sec"] for v in out.values()])), 2), flush=True)
