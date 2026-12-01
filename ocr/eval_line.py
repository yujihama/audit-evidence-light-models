"""読み手を差し替えたときの、検証データ C での読めた語の割合を出す。 usage: python eval_line.py DET.onnx LINE_FAST.onnx OUT.json"""
import json, sys
import pin
import cv2
import wordeval as W
from ocr_pipe import LineDet, LineReader, read_page
det = LineDet(sys.argv[1]); rd = LineReader(sys.argv[2]); res = {}
for i in sorted(W.WORDS): im = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); res[i] = read_page(im, det(im), rd)
json.dump(res, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False); W.evaluate(res)
