"""押印の切り出し + ノイズ除去(CPU、onnxruntime)。ページ画像 → 印影ごとの (位置, 元の切り抜き, 印影だけにした画像)。
usage(単体): python seal_pipe.py S1.onnx S2.onnx IMAGE [IMAGE ...]   → IMAGE と同じ場所に *_seal_N.png(左 = 元の切り抜き、右 = 印影だけ)を書く
  切り抜きは LLM に渡して「誰の印か・日付は何か」を読ませる想定(このモデル自体は印影を読まない)。"""
import os, sys, time
import numpy as np, cv2, onnxruntime as ort
from ocr_pipe import ort_opts


class SealPipe:
    STRONG = (0.01, 0.015); SURE = 0.7   # 印影だけにした画像で、濃い画素(> 0.7)が占める割合のしきい値: [候補, 確実]。確実はさらに、探すモデルの自信 >= SURE。3版目のモデル(s1v3)について、実ページの dev 半分で決めた

    def __init__(self, s1, s2, threads=4, long_side=880, th=0.5, keep=None, th_lo=None, clean=True):
        """keep: 返す候補の下限。0 = 探すモデルが見つけた全部、1 = 候補以上(既定。印影だけにした結果がほぼ空のものは捨てる)、2 = 確実なものだけ。環境変数 SEAL_KEEP でも指定できる。"""
        self.keep = int(os.environ.get("SEAL_KEEP", 1)) if keep is None else keep; self.th_lo = float(os.environ.get("SEAL_TH_LO", 0)) if th_lo is None else th_lo
        so = ort_opts(threads); self.s1 = ort.InferenceSession(s1, so, providers=["CPUExecutionProvider"]); self.s2 = ort.InferenceSession(s2, so, providers=["CPUExecutionProvider"]); self.long, self.th = long_side, th; self.t = [0.0, 0.0]; self.clean = clean   # clean=False: s2 を動かさずに返す(あとで clean_items() を呼ぶ)

    def __call__(self, bgr):
        """bgr: ページ画像(カラーでも白黒でもよい)。返り値: [{box: [x0, y0, x1, y1](元画像の画素), score, crop: BGR, clean: 白地に印影だけの BGR, strong, level}]"""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB); H, W = rgb.shape[:2]; f = self.long / max(H, W); small = cv2.resize(rgb, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]; hp, wp = (h + 31) // 32 * 32, (w + 31) // 32 * 32; x = np.full((1, 3, hp, wp), 1.0, np.float32); x[0, :, :h, :w] = small.transpose(2, 0, 1).astype(np.float32) / 255.0
        t = time.time(); p = self.s1.run(None, {"image": x})[0][0, 0]; self.t[0] += time.time() - t; n, lab, stats, _ = cv2.connectedComponentsWithStats((p > self.th).astype(np.uint8), connectivity=8); out = []; crops = []; cand = [(lab == k, stats[k]) for k in range(1, n)]
        if self.th_lo:   # 自信の低い領域も候補に足す(横長の薄いスタンプなど)。th を下げるだけだと隣の印影とつながるので、th を超えた画素を含まない領域だけを足す
            n2, lab2, stats2, _ = cv2.connectedComponentsWithStats((p > self.th_lo).astype(np.uint8), connectivity=8); hit = set(np.unique(lab2[p > self.th]).tolist()); cand += [(lab2 == k, stats2[k]) for k in range(1, n2) if k not in hit]
        for msk, (x0, y0, bw, bh, area) in cand:
            if area < 12 or bw < 4 or bh < 3: continue   # 4画素マスで 12 マス未満(150dpi で直径 約30画素未満)は捨てる
            sc = float(p[msk].mean()); m = 0.16 * max(bw, bh) + 1; X0, Y0, X1, Y1 = [int(v * 4 / f) for v in (x0 - m, y0 - m, x0 + bw + m, y0 + bh + m)]; side = max(X1 - X0, Y1 - Y0); cx, cy = (X0 + X1) // 2, (Y0 + Y1) // 2
            X0, Y0 = cx - side // 2, cy - side // 2; X1, Y1 = X0 + side, Y0 + side; canvas = np.full((side, side, 3), 255, np.uint8); xa, ya, xb, yb = max(X0, 0), max(Y0, 0), min(X1, W), min(Y1, H)
            if xa >= xb or ya >= yb: continue
            canvas[ya - Y0:yb - Y0, xa - X0:xb - X0] = rgb[ya:yb, xa:xb]; out.append({"box": [xa, ya, xb, yb], "score": round(sc, 3), "crop": cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), "_c128": cv2.resize(canvas, (128, 128), interpolation=cv2.INTER_AREA)})
        if not self.clean: return out
        self.clean_items(out); return [o for o in out if o["level"] >= self.keep]

    def clean_items(self, out):
        """候補に、印影だけにした画像(clean)と濃さ(strong)・段階(level)を付ける。"""
        out = [o for o in out if "_c128" in o]
        if out:
            t = time.time(); ink = self.s2.run(None, {"image": np.stack([o.pop("_c128") for o in out]).transpose(0, 3, 1, 2).astype(np.float32) / 255.0})[0][:, 0]; self.t[1] += time.time() - t
            for o, a in zip(out, ink): g = (255 - np.clip(a, 0, 1) * 255).astype(np.uint8); o["clean"] = cv2.merge([g, g, np.full_like(g, 255)]) if True else g; o["ink"] = float(a.mean()); o["strong"] = float((a > 0.7).mean()); o["level"] = int(o["strong"] >= self.STRONG[0]) + int(o["strong"] >= self.STRONG[1] and o["score"] >= self.SURE)   # 白地に赤で描く。level: 2 = 確実、1 = 候補、0 = 印影らしくない
        return out


def sheet(items, cell=128):
    """確認用: 元の切り抜き(上)と、印影だけ(下)を横に並べた画像。"""
    if not items: return np.full((cell * 2, cell, 3), 128, np.uint8)
    return np.concatenate([np.concatenate([cv2.resize(o["crop"], (cell, cell), interpolation=cv2.INTER_AREA) for o in items], 1), np.concatenate([o["clean"] for o in items], 1)])


if __name__ == "__main__":
    pipe = SealPipe(sys.argv[1], sys.argv[2])
    for f in sys.argv[3:]:
        im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR); res = pipe(im); print(f, [(o["box"], o["score"], "確実" if o["level"] == 2 else "候補") for o in res])
        for k, o in enumerate(res): cv2.imencode(".png", np.concatenate([cv2.resize(o["crop"], (128, 128)), o["clean"]], 1))[1].tofile(f.rsplit(".", 1)[0] + f"_seal_{k}.png")
