"""「読めたかどうかを当てるモデル」の学習データを作る。行の画像を主の読み手(g3f)に読ませ、正解と比べて「正しく読めた / 読めなかった」を付ける。
  行の種類: 合成の印字、合成の手書き風、外国語(読み手が持っていない字 → 必ず誤り)、字ではないもの(何か読んだら誤り)、未ラベルの実物ページの行(教師 2 人の読みが一致した行を正解とする)。
  検証データは使わない。 usage: python build_ver.py LINE_FAST.onnx OUT_PREFIX N [SEED]   → OUT_PREFIX.K.pkl = [(画像 uint8 [32, w], 字種の番号 int16 [T], 自信 uint8 [T], 正しく読めたか, 種類)]"""
import os, pickle, sys
import numpy as np, torch, onnxruntime as ort
import linecheck as C1, linecheck2 as C2
from ocr_pipe import fix_kana, fix_o0
S = C1.S; onnx, out, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
chars = open(os.path.join(os.path.dirname(os.path.abspath(onnx)), "chars.txt"), encoding="utf-8").read().rstrip("\n")


class Stream(torch.utils.data.IterableDataset):
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(seed * 1000 + (wi.id if wi else 0)); buf = []
        while True:
            k = rng.random()
            if k < 0.38: a, t = S.line_sample_v3(rng, max_w=512); src = 0; t = S.to_label(t)
            elif k < 0.50: a, t = C2.hand_line(rng); src = 1; t = S.to_label(t)
            elif k < 0.54: a, t = C2.other_line(rng); src = 2; t = None   # 外国語: 何を読んでも誤り
            elif k < 0.60: a = C1.neg_synth(rng) if rng.random() < 0.6 else C1.neg_real(rng); src = 3; t = None   # 字ではない
            else: a, t = C1.pos_real(rng, buf); src = 4; t = S.to_label(fix_kana(t))
            if a.shape[0] != 32: a = C1.fit32(a)
            if t is not None and (not t or S.OTHER in t): continue
            yield a[:, :512], t, src


def keep(b): return b


if __name__ == "__main__":
    so = ort.SessionOptions(); so.intra_op_num_threads = 6; sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"]); dl = torch.utils.data.DataLoader(Stream(), batch_size=64, num_workers=10, collate_fn=keep); rows = []; shard = 0; n = 0; stat = np.zeros((5, 2))
    for b in dl:
        w = (max(x[0].shape[1] for x in b) + 15) // 16 * 16; x = np.ones((len(b), 1, 32, w), np.float32)
        for i, s in enumerate(b): x[i, 0, :, :s[0].shape[1]] = s[0].astype(np.float32) / 255.0
        idx, conf = sess.run(None, {"image": x}); T = idx.shape[1]
        for i, (a, t, src) in enumerate(b):
            m = min(T, (a.shape[1] * T + w - 1) // w + 1); row = idx[i, :m]; s = []; p = 0
            for c in row:
                if c != p and c: s.append(chars[c - 1])
                p = c
            txt = fix_o0(fix_kana("".join(s)))
            if t is None and not txt: continue   # 字ではないものを「何も無い」と読んだ場合は、行として出てこないので学習に入れない
            y = int(t is not None and txt == t); rows.append((a, row.astype(np.int16), np.round(conf[i, :m] * 255).astype(np.uint8), y, src)); stat[src] += [1, y]; n += 1
        if len(rows) >= 20000 or n >= N: pickle.dump(rows, open(f"{out}.{shard}.pkl", "wb")); shard += 1; rows = []; print(n, "行 | 種類ごとの(数, 正しく読めた割合):", [(int(a), round(b / max(a, 1), 3)) for a, b in stat], flush=True)
        if n >= N: break
    print("VERDATA DONE", flush=True); os._exit(0)
