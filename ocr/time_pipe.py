"""OCR 全体の時間を測る(CPU、既定 4 スレッド)。 usage: python time_pipe.py PAGES_DIR STEP LINE.onnx DET.onnx [LINE.onnx DET.onnx ...]
  PAGES_DIR の NNNN.jpg を STEP 枚ごとに1枚読み、1 ページあたりの 検出・切り抜き・読み取り の時間(ミリ秒)を出す。DET に pp と書くと PP-OCRv5 の検出(rapidocr が必要)。"""
import glob, os, sys, time
import numpy as np, cv2
from ocr_pipe import OcrPipe
fs = sorted(glob.glob(sys.argv[1] + "/*.jpg"))[::int(sys.argv[2])]; imgs = [cv2.imread(f, cv2.IMREAD_COLOR) for f in fs]; th = int(os.environ.get("THREADS", 4)); print("ページ", len(imgs), "スレッド", th, flush=True)
for line, det in zip(sys.argv[3::2], sys.argv[4::2]):
    p = OcrPipe(line, det, threads=th, det_limit=int(os.environ.get("LIMIT", 1280))); p(imgs[0]); p(imgs[1]); p.t = [0.0, 0.0, 0.0]; t = time.time(); n = 0; per = []
    for im in imgs: t1 = time.time(); n += len(p(im)); per.append(time.time() - t1)
    tot = time.time() - t; m = len(imgs); print(f"{line} + {det}: {1000 * tot / m:.0f} ms/ページ(中央値 {1000 * np.median(per):.0f}、検出 {1000 * p.t[0] / m:.0f}、切り抜き {1000 * p.t[1] / m:.0f}、読み取り {1000 * p.t[2] / m:.0f})、行 {n / m:.0f}/ページ" + (f"、字種を判定したコマ {p.read.frac:.3f}" if p.read.head is not None else ""), flush=True)
