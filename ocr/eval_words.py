"""検証データ C の全ページを OCR にかけ、対照版 D の文字層から作った正解(c_gt.json)で採点する。結果は results_w/NAME.json(全 425 ページ。関連判定の採点にも使う)。
usage: python eval_words.py NAME LINE.onnx DET [LIMIT=1280] [TH=0.3]
  DET = 自作の検出モデル(det.onnx)、または ppbox(PP-OCRv5 が元の大きさで検出した箱 c_box.*.json を使う。比較用)。"""
import glob, json, os, sys, time
import pin
import numpy as np, cv2
import wordeval as W
from ocr_pipe import read_page, LineReader, LineDet
name, line, det = sys.argv[1:4]; limit = int(sys.argv[4]) if len(sys.argv) > 4 else 1280; th = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3; boxes = {}; os.makedirs("results_w", exist_ok=True)
for f in glob.glob("c_box.*.json"): boxes.update({int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()})
rd = LineReader(line, fix=os.environ.get("FIX", "0") == "1"); D = None if det == "ppbox" else LineDet(det, limit=limit, th=th); res = {}; t = [0.0, 0.0, 0.0]; nl = 0; pages = sorted(boxes) if os.environ.get("ALL", "1") == "1" else [i for i in sorted(W.WORDS) if os.environ["ALL"] == "0" or W.is_wdev(i)]   # ALL=1 全ページ、0 正解のあるページ、dev 開発用の半分だけ
for i in pages:
    g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); t0 = time.time(); Q = np.array(boxes[i]["boxes"], np.float32).reshape(-1, 4, 2) if D is None else D(g); t[0] += time.time() - t0; res[i] = read_page(g, Q, rd, t); nl += len(Q)
json.dump(res, open(f"results_w/{name}.json", "w", encoding="utf-8"), ensure_ascii=False); n = len(pages)
print(f"== {name}: {n} ページ、行 {nl / n:.1f}/ページ | 検出 {1000 * t[0] / n:.0f} ms、切り抜き {1000 * t[1] / n:.0f} ms、読み取り {1000 * t[2] / n:.0f} ms /ページ(手元 PC、ほかの処理と同時だと遅く出る)", flush=True)
out = W.evaluate(res, set(rd.chars)); json.dump(out, open(f"results_w/{name}.score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

