"""軽い読み手(生徒)に替えたときの、正解つきの合成の行での成績(読み直しまで含めた最終の読み)。今の構成と並べて出す。
  行ごとに 主の読み手 → 2 人目 → 振り分け v3(0.5 未満なら h1 で読み直し)→ 最終の読み、までを OcrPlus と同じ手順で行う(行の検出・行の確認は通さない)。
  指標: 行の正解率、字の誤り率、誤った行のうち「要確認」(自信 0.9 未満、または 2 人の読みが食い違う)に入った割合、h1 に回った行の割合、読み手と振り分けの CPU 時間。
  行は ocrsynth.line_sample_v3(その環境の書体で描く。wordfreq.json が要る)。検証データではないので、順位づけの目安として使う。
usage: python eval_lite_gt.py [行数=2000] [名前 ...=p80 p70 p60]"""
import os, sys, time
os.environ.setdefault("AFFINITY", "0")
import pin
import numpy as np
from rapidfuzz.distance import Levenshtein
import ocrsynth as S
from ocr_pipe import LineReader
from checks import Router, _wn, _nz
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; names = sys.argv[2:] or ["p80", "p70", "p60"]; S.set_charset("v3"); S.load_charset("models/g3f/chars.txt"); rng = np.random.default_rng(77); gt = [S.line_sample_v3(rng) for _ in range(n)]; cs = [a for a, _ in gt]; lab = [_wn(S.to_label(l)) for _, l in gt]


def run(tag, line, second):
    A = LineReader(line, 1); B = LineReader(second, 1); R = Router("models/v3/ver.onnx", "models/h1_sp/line_body.onnx", A.chars, B.chars, 1); A.run(cs[:8]); c = time.process_time(); t1, c1, r1 = A.run(cs); t2, c2, r2 = B.run(cs)
    todo = [k for k in range(n) if not (_wn(t1[k]) == _wn(t2[k]) and (r1[k][0] > 0).any() and float(r1[k][1][r1[k][0] > 0].min()) >= 0.99)]; pv = np.ones(n, np.float32); pv[todo] = R.score([cs[k] for k in todo], [r1[k] for k in todo], [r2[k] for k in todo], [t1[k] for k in todo], [t2[k] for k in todo]); use = [k for k in range(n) if pv[k] < 0.5]; out = list(t1); cf = list(c1)
    if use:
        th, ch, _ = R.hard.run([cs[k] for k in use])
        for k, a, b in zip(use, th, ch):
            if a: out[k] = a; cf[k] = b
    c = time.process_time() - c; ok = np.array([_wn(o) == l for o, l in zip(out, lab)]); chk = np.array([cf[k] < 0.9 or _nz(out[k]) != _nz(t2[k]) for k in range(n)]); cer = sum(Levenshtein.distance(_wn(o), l) for o, l in zip(out, lab)) / sum(len(l) for l in lab)
    print(f"{tag}: 行の正解率 {ok.mean():.4f} | 字の誤り率 {cer:.4f} | 誤った行のうち要確認に入った割合 {chk[~ok].mean():.4f}(要確認の行は全体の {chk.mean():.1%})| h1 に回った行 {len(use) / n:.1%} | CPU {1000 * c / n:.2f} ms/行", flush=True); return 1000 * c / n


print(f"正解つきの合成の行 {n} 本(書体 {len(S.JP_FONTS)} 種)"); base = run("今(g3f + g1)", "models/g3f_sp/line_body.onnx", "models/g1_sp/line_body.onnx")
for nm in names: v = run(f"生徒 {nm}", f"models/g3f_lite_{nm}/line_body.onnx", f"models/g1_lite_{nm}/line_body.onnx"); print(f"      → {base / v:.2f} 倍速")
