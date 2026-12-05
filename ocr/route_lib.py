"""振り分けの検討で共通に使う部品: 行検出の枠から作る指標、設定ごとの読み取りの組み立て。"""
import time
import numpy as np
LIMIT = 1280
M = dict(line="models/g3f_sp/line_body.onnx", det="models/d4/det.onnx", chk="models/c2/check.onnx", sec="models/g1_sp/line_body.onnx", ver="models/v3/ver.onnx", hard="models/h1_sp/line_body.onnx")


def box_feats(Q, w, h):
    """行検出の枠だけから作る指標(読む前に分かる)。字の高さ = 枠の短い辺を、audit が探すときの大きさ(長辺 1280)に直した画素。枠の長い辺(字の数の目安)で重みを付ける。"""
    s = min(1.0, LIMIT / max(w, h)); f = {"w": int(w), "h": int(h), "scale": round(s, 3), "boxes": int(len(Q))}
    if not len(Q): return dict(f, hmed=0.0, h10=0.0, h25=0.0, cover=0.0, per_mp=0.0)
    Q = np.asarray(Q, np.float32).reshape(-1, 4, 2); a = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); b = np.linalg.norm(Q[:, 2] - Q[:, 1], axis=1); ch = np.minimum(a, b) * s; wt = np.maximum(a, b) * s
    o = np.argsort(ch); cw = np.cumsum(wt[o]) / wt.sum(); q = lambda p: float(ch[o][min(np.searchsorted(cw, p), len(ch) - 1)])
    return dict(f, hmed=round(q(0.5), 2), h10=round(q(0.1), 2), h25=round(q(0.25), 2), cover=round(float((a * b).sum() / (w * h)), 4), per_mp=round(float(len(Q) / (w * h * s * s / 1e6)), 1))


class Arm:
    """設定 1 つぶんの読み取り。arm: audit / general / プロファイルの JSON のパス / normT(audit のまま、1 回目の行検出で測った字の高さが T 画素になる倍率で探し直す)"""
    def __init__(self, arm, threads=4):
        from checks import OcrPlus
        self.norm = float(arm[4:]) if arm.startswith("norm") else None; prof = "audit" if self.norm else arm
        self.pipe = OcrPlus(M["line"], M["det"], M["chk"], threads=threads, second=M["sec"], route=(M["ver"], M["hard"]), route_skip=0.99, profile=prof)
        self.first = self.pipe.det if prof == "audit" else OcrPlus(M["line"], M["det"], M["chk"], threads=threads, profile="audit").det   # audit の 1 回目の行検出(指標を取るため。どの設定でも同じもの)

    def __call__(self, g):
        h, w = g.shape[:2]; t = time.time(); f = box_feats(self.first(g), w, h); td = time.time() - t; up = 1.0
        if self.norm and f["hmed"] > 0: up = float(np.clip(self.norm / f["hmed"], 1.0, 3.0)); up = up if up >= 1.15 else 1.0   # 字が T 画素より小さいときだけ、T 画素になる倍率で探し直す
        if self.norm: self.pipe.up = up
        t = time.time(); lines = self.pipe(g, {}); return lines, f, round(time.time() - t, 3), round(td, 3), round(up, 2)


def img_feats(g, Q):
    """ページの画像そのものから作る指標(行検出の出来に左右されにくい)。黒い字のかたまり(つながった画素のまとまり)のうち、字らしい大きさのものを数える。
      g: 白黒の画像、Q: audit の 1 回目の行検出の枠 [N, 4, 2]。高さ・密度は、audit が探すときの大きさ(長辺 1280)に直した画素で表す。"""
    import cv2
    h, w = g.shape; s = min(1.0, LIMIT / max(w, h)); _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, lab, st, cen = cv2.connectedComponentsWithStats(b, connectivity=8); st = st[1:]; cen = cen[1:]
    if not len(st): return dict(cc_n=0, cc_mp=0.0, cc_q25=0.0, cc_q50=0.0, cc_q75=0.0, cc_q90=0.0, cc_lt5=0.0, cc_lt6=0.0, cc_lt7=0.0, cc_lt8=0.0, uncov=0.0, ink=0.0)
    cw, ch, ar = st[:, 2].astype(np.float32), st[:, 3].astype(np.float32), st[:, 4]; big = np.maximum(cw, ch); small = np.minimum(cw, ch)
    ok = (big * s >= 2.5) & (big * s <= 60) & (ar >= 4) & (big <= 6 * small + 4)   # 点・汚れ、罫線、図や写真の大きなかたまりを外す
    hh = big[ok] * s; c = cen[ok]; f = dict(cc_n=int(ok.sum()), cc_mp=round(float(ok.sum() / (w * h * s * s / 1e6)), 1), ink=round(float(ar[ok].sum() / (w * h)), 4))
    if not ok.sum(): return dict(f, cc_q25=0.0, cc_q50=0.0, cc_q75=0.0, cc_q90=0.0, cc_lt5=0.0, cc_lt6=0.0, cc_lt7=0.0, cc_lt8=0.0, uncov=0.0)
    for p in (25, 50, 75, 90): f[f"cc_q{p}"] = round(float(np.percentile(hh, p)), 2)
    for t in (5, 6, 7, 8): f[f"cc_lt{t}"] = round(float((hh < t).mean()), 4)
    cov = np.zeros((h, w), np.uint8)
    if len(Q): cv2.fillPoly(cov, [np.round(q).astype(np.int32) for q in np.asarray(Q, np.float32).reshape(-1, 4, 2)], 1)
    xi = np.clip(c[:, 0].round().astype(int), 0, w - 1); yi = np.clip(c[:, 1].round().astype(int), 0, h - 1); f["uncov"] = round(float((cov[yi, xi] == 0).mean()), 4)   # 字らしいかたまりのうち、行の枠に入っていない割合(見つけそこねの目安)
    return f
