"""A(行の読み取りモデル)を検証データ C のページで動かす(CPU、onnxruntime)。行の位置は PP-OCRv5 の検出結果(c_box.N.json)を使う。
usage: python eval_a.py LINE.onnx PAGES_DIR BOX_PREFIX c_state.pkl TAG [THREADS=4]
  c_state.pkl の TXT に TAG(A の読み取りだけ)、TAG+title(A + いちばん大きい3行だけ PP-OCRv5 の文字)、ppbox(PP-OCRv5 の全文)を足す。
  参考として、PP-OCRv5 が自信を持って読んだ行について、読む字種の部分が一致する割合も出す(PP-OCRv5 は正解ではない)。"""
import glob, json, os, pickle, sys, time
import numpy as np, cv2, onnxruntime as ort
import ocrsynth as S
from rapidfuzz.distance import Levenshtein

so = ort.SessionOptions(); so.intra_op_num_threads = int(sys.argv[6]) if len(sys.argv) > 6 else 4; sess = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"])
boxes = {}
for f in glob.glob(sys.argv[3] + ".*.json"): boxes.update({int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()})
st = pickle.load(open(sys.argv[4], "rb")); tag = sys.argv[5]; assert len(boxes) == len(st["RC"]), (len(boxes), len(st["RC"]))


TIDY = os.environ.get("TIDY") == "1"


def tidy(a):
    """箱が緩いと表の罫線や上下の行が写り込み、それを字として読んでしまう。上下の端にある罫線と左右の端の縦線を消し、字の帯だけに詰める(TIDY=1 で有効)。"""
    h, w = a.shape
    if h < 10 or w < 10: return a
    thr = min(cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0], 200); b = a < thr
    if not b.any() or b.all(): return a
    bg = int(np.median(a[~b])); a = a.copy(); k = max(1, int(0.3 * h)); rows = b.mean(1) > 0.7; rows[k:h - k] = False   # 「一」などを消さないよう、上下 3 割の範囲だけ見る
    if rows.any(): rows = np.convolve(rows, np.ones(3), "same") > 0; a[rows] = bg; b[rows] = False
    k = max(1, int(0.2 * w)); cols = b.mean(0) > 0.9; cols[k:w - k] = False
    if cols.any(): cols = np.convolve(cols, np.ones(3), "same") > 0; a[:, cols] = bg; b[:, cols] = False
    r = b.sum(1); idx = np.where(r > 0)[0]
    if len(idx) == 0: return a
    gap = max(1, int(0.15 * h)); runs = []; s = p = idx[0]
    for y in idx[1:]:
        if y - p > gap: runs.append((s, p)); s = y
        p = y
    runs.append((s, p)); y0, y1 = max(runs, key=lambda q: r[q[0]:q[1] + 1].sum()); m = max(1, int(0.12 * (y1 - y0 + 1))); cx = np.where(b[y0:y1 + 1].any(0))[0]
    if len(cx) == 0 or y1 - y0 < 4: return a
    mx = max(2, int(0.25 * (y1 - y0 + 1))); out = a[max(0, y0 - m):min(h, y1 + m + 1), max(0, cx[0] - mx):min(w, cx[-1] + mx + 1)]
    return out if out.shape[0] >= 6 and out.shape[1] >= 6 else a


def crop(g, q):
    q = np.array(q, np.float32); w = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])); h = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if h < 6 or w < 6: return None
    pad = 0.08 * h; M = cv2.getPerspectiveTransform(q, np.array([[pad, pad], [w + pad, pad], [w + pad, h + pad], [pad, h + pad]], np.float32)); a = cv2.warpPerspective(g, M, (int(w + 2 * pad), int(h + 2 * pad)), flags=cv2.INTER_LINEAR, borderValue=255)
    if h > 1.6 * w and h > 48: a = cv2.rotate(a, cv2.ROTATE_90_COUNTERCLOCKWISE)   # 縦書きらしい箱は横に倒す
    if TIDY: a = tidy(a)
    return cv2.resize(a, (int(np.clip(round(a.shape[1] * 32 / a.shape[0]), 16, 1024)), 32), interpolation=cv2.INTER_AREA)


def read(crops):
    out = [""] * len(crops); conf = np.zeros(len(crops)); order = np.argsort([c.shape[1] for c in crops])
    for s in range(0, len(order), 32):
        ids = order[s:s + 32]; w = (max(crops[i].shape[1] for i in ids) + 15) // 16 * 16; x = np.ones((len(ids), 1, 32, w), np.float32)
        for k, i in enumerate(ids): x[k, 0, :, :crops[i].shape[1]] = crops[i].astype(np.float32) / 255.0
        o = sess.run(None, {"image": x})
        if len(o) == 2: lg, pm = o   # line_fast.onnx: 字種の番号と自信をモデルの中で出す(約 3300 字種の確率を Python 側で処理すると、そこが一番重い)
        else: raw = o[0]; e = np.exp(raw - raw.max(1, keepdims=True)); pm = (e / e.sum(1, keepdims=True)).max(1); lg = raw.argmax(1)
        for k, i in enumerate(ids):
            t = []; p = 0
            for c in lg[k][:(crops[i].shape[1] + 3) // 4 + 1]:
                if c != p and c: t.append(S.CHARS[c - 1])
                p = c
            out[i] = "".join(t); nb = lg[k][:(crops[i].shape[1] + 3) // 4 + 1] > 0; conf[i] = float(pm[k][:len(nb)][nb].sum())
    return out, conf


_cf = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "chars.txt")
if os.path.exists(_cf): S.load_charset(_cf); print("字種", len(S.CHARS), flush=True)   # 汎用モデルは、学習時に書き出した字種の一覧を使う
TA, TT, TP = {}, {}, {}; t_crop = t_read = 0.0; nl = 0; flipped = []; agree = n_cmp = ed = nch = 0; diff = []; diffj = []; J = [0, 0, 0, 0]; N = [0, 0, 0, 0]   # J / N: PP-OCRv5 の読みに和文がある行 / ない行の [行数, 完全一致, 編集距離, 字数]
for i in sorted(boxes):
    b = boxes[i]; g = cv2.imread(f"{sys.argv[2]}/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); t = time.time(); cr = [crop(g, q) for q in b["boxes"]]; keep = [k for k, c in enumerate(cr) if c is not None]; t_crop += time.time() - t
    t = time.time(); cs = [cr[k] for k in keep]; rd, cf = read(cs) if keep else ([], np.zeros(0)); flip = lambda c: np.ascontiguousarray(c[::-1, ::-1])
    if keep:   # 逆さまのページ: 上下を返して読んだ方が自信が高ければ、そちらを採る。全行を2回読むと時間が倍になるので、幅の広い 12 行だけで向きを決める(FLIP=all で全行)
        probe = list(range(len(cs))) if os.environ.get("FLIP") == "all" else np.argsort([-c.shape[1] for c in cs])[:12].tolist(); rd2, cf2 = read([flip(cs[k]) for k in probe])
        if cf2.sum() > 1.15 * cf[probe].sum(): rd = rd2 if len(probe) == len(cs) else read([flip(c) for c in cs])[0]; flipped.append(i)
    t_read += time.time() - t; nl += len(keep); lines = [""] * len(cr)
    for k, r in zip(keep, rd): lines[k] = r
    hs = [np.linalg.norm(np.array(q[3]) - np.array(q[0])) for q in b["boxes"]]; big = set(np.argsort(hs)[-3:].tolist()) if hs else set()
    TA[i] = "\n".join(lines); TT[i] = "\n".join(lines + [b["txts"][k] for k in big]); TP[i] = "\n".join(b["txts"])
    for k in keep:
        ref = S.to_label(b["txts"][k])
        if b["scores"][k] >= 0.95 and ref.strip(S.OTHER):
            ja = any(ord(c) > 0x2FFF and c not in "年月日円" for c in ref); q = J if ja else N; q[0] += 1; q[1] += ref == lines[k]; q[2] += Levenshtein.distance(ref, lines[k]); q[3] += len(ref)
            if ja and ref != lines[k] and len(diffj) < 25 and i % 7 == 0: diffj.append((ref, lines[k]))
        if b["scores"][k] >= 0.95 and ref.strip(S.OTHER) and any(c.isdigit() for c in ref):
            n_cmp += 1; agree += ref == lines[k]; ed += Levenshtein.distance(ref, lines[k]); nch += len(ref)
            if ref != lines[k] and len(diff) < 40 and i % 7 == 0: diff.append((b["txts"][k], ref, lines[k]))
layer = st["TXT"]["layer"]; st["TXT"][tag] = {i: TA[i] + "\n" + layer.get(i, "") for i in TA}; st["TXT"][tag + "+title"] = {i: TT[i] + "\n" + layer.get(i, "") for i in TT}; st["TXT"][os.environ.get("PPTAG", "ppbox")] = {i: TP[i] + "\n" + layer.get(i, "") for i in TP}
pickle.dump(st, open(sys.argv[4], "wb")); n = len(boxes)
print(f"pages {n} lines/page {nl / n:.1f} | 切り抜き {1000 * t_crop / n:.0f} ms/page, 読み取り {1000 * t_read / n:.0f} ms/page ({1000 * t_read / max(nl, 1):.2f} ms/行)")
print(f"PP-OCRv5 が自信を持って読んだ数字入りの行 {n_cmp}: 読む字種が完全一致 {agree / max(n_cmp, 1):.3f}、字の食い違い率 {ed / max(nch, 1):.3f}")
for name, q in (("和文を含む行", J), ("和文を含まない行", N)): print(f"PP-OCRv5 が自信を持って読んだ{name} {q[0]}: 完全一致 {q[1] / max(q[0], 1):.3f}、字の食い違い率 {q[2] / max(q[3], 1):.3f}")
print("上下を返して読んだページ", len(flipped), flipped[:30])
for d in diffj[:20]: print("   和文", d)
for d in diff[:25]: print("   ", d)
