"""基準を出す: C のページで、PP-OCRv5 の検出した箱(c_box)に対して、(1) PP-OCRv5 の読み (2) 自作の行モデルの読み を、文字層の正解で採点する。
usage: python base_words.py LINE.onnx [LINE.onnx ...]   結果は results_w/NAME.json にも書く(誤りの分析用)。あわせて正解の位置合わせの確認画像を peek/words_check.jpg に出す。"""
import glob, json, os, sys, time
import numpy as np, cv2
import wordeval as W
from ocr_pipe import read_page, LineReader
boxes = {}
for f in glob.glob("c_box.*.json"): boxes.update({int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()})
os.makedirs("results_w", exist_ok=True); os.makedirs("peek", exist_ok=True)
pages = sorted(W.WORDS); print("文字層のあるページ", len(pages), "語", sum(len(W.WORDS[i]["words"]) for i in pages), "dev", sum(W.is_dev(W.ROWS[i]["set"]) for i in pages))
i = pages[len(pages) // 3]; g = cv2.imread(f"cpages/{i:04d}.jpg"); print("確認ページ", i, g.shape, W.WORDS[i]["wh"])
for x0, y0, x1, y1, t, _ in W.WORDS[i]["words"]: cv2.rectangle(g, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 1)
cv2.imwrite("peek/words_check.jpg", g[:1100])
pp = {i: [{"box": b, "text": t} for b, t in zip(boxes[i]["boxes"], boxes[i]["txts"])] for i in pages}; print("== PP-OCRv5 の箱 + PP-OCRv5 の読み"); json.dump(pp, open("results_w/pp.json", "w", encoding="utf-8"), ensure_ascii=False); W.evaluate(pp)
for m in sys.argv[1:]:
    rd = LineReader(m); cs = set(rd.chars); res = {}; t0 = time.time()
    for i in pages:
        res[i] = read_page(cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE), boxes[i]["boxes"], rd)
    name = os.path.basename(os.path.dirname(m)); print(f"== PP-OCRv5 の箱 + {name} の読み ({time.time() - t0:.0f} 秒)"); json.dump(res, open(f"results_w/ppbox_{name}.json", "w", encoding="utf-8"), ensure_ascii=False); W.evaluate(res, cs)
