"""見た目だけを変えて読みにくくしたページ(字は自分で描いたので正解が分かっている)で、読み取りと「読めたかを当てる」仕組みを採点する。
  行の正誤: 読みが、そのページに書いた文字列(1 個、または続けて並んだ数個)にちょうど一致すれば正しい。
  usage: python eval_gen.py SRC_DIR EDIT_DIR DET.onnx MAIN_LINE_FAST.onnx SECOND_LINE_FAST.onnx [VER.pt ...]   出力: gen_eval.npy と見た目ごとの表"""
import collections, glob, json, os, sys
import pin
import numpy as np, cv2, torch, onnxruntime as ort
import wordeval as W
from ocr_pipe import LineDet, crop, fix_kana, fix_o0
from train_ver import VerNet, Two, collate, auc, catch
src, edit = sys.argv[1:3]; det = LineDet(sys.argv[3])


def load(f): so = ort.SessionOptions(); so.intra_op_num_threads = 4; return ort.InferenceSession(f, so, providers=["CPUExecutionProvider"]), open(os.path.join(os.path.dirname(os.path.abspath(f)), "chars.txt"), encoding="utf-8").read().rstrip("\n")


R1 = load(sys.argv[4]); R2 = load(sys.argv[5]); tw = Two(R1[1], R2[1]); nets = []
for f in sys.argv[6:]: ck = torch.load(f, map_location="cpu"); n = VerNet(ck["nc"], ck["mode"], ck.get("two", False)); n.load_state_dict(ck["sd"]); nets.append(n.eval())


def read_raw(cs, rd):
    sess, chars = rd; out = [None] * len(cs); o = np.argsort([c.shape[1] for c in cs], kind="stable")
    for s in range(0, len(o), 32):
        ids = o[s:s + 32]; w = (max(cs[i].shape[1] for i in ids) + 15) // 16 * 16; x = np.ones((len(ids), 1, 32, w), np.float32)
        for k, i in enumerate(ids): x[k, 0, :, :cs[i].shape[1]] = cs[i].astype(np.float32) / 255.0
        idx, conf = sess.run(None, {"image": x}); T = idx.shape[1]
        for k, i in enumerate(ids):
            m = min(T, (cs[i].shape[1] * T + w - 1) // w + 1); row = idx[k, :m]; t = []; p = 0
            for c in row:
                if c != p and c: t.append(chars[c - 1])
                p = c
            out[i] = (fix_o0(fix_kana("".join(t))), row.astype(np.int16), np.round(conf[k, :m] * 255).astype(np.uint8))
    return out


def made_of(t, G, k=4):
    """t が、G の文字列を k 個まで続けたものか。"""
    if not t: return False
    ok = {0: 0}
    for i in range(len(t)):
        if i not in ok or ok[i] >= k: continue
        for g in G:
            if t.startswith(g, i): j = i + len(g); ok[j] = min(ok.get(j, 9), ok[i] + 1)
    return len(t) in ok


files = sorted(glob.glob(f"{edit}/p*_*.png")) + (sorted(glob.glob(f"{src}/p*.png")) if os.environ.get("WITH_SRC", "1") == "1" else []); rows = []; names = []; rec = collections.defaultdict(lambda: [0, 0])
for f in files:
    b = os.path.basename(f)[:-4]; pid, _, style = b.partition("_"); style = style or "元のまま"; meta = json.load(open(f"{src}/{pid}.json", encoding="utf-8")); G = sorted({W.norm(s) for s in meta["strings"] if W.norm(s)}, key=len, reverse=True); key = style + ("/手書き風" if meta["hand"] else "/印字")
    g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE); Q = det(g); cr = [crop(g, q) for q in Q]; cs = [c[:, :640] for c in cr if c is not None]
    if not cs: rec[key][1] += len(G); continue
    raw = read_raw(cs, R1); raw2 = read_raw(cs, R2); T = [W.norm(r[0]) for r in raw]; t2 = [W.norm(r[0]) for r in raw2]; page = "\n".join(T); rec[key][0] += sum(s in page for s in G); rec[key][1] += len(G)
    b1 = [(c, r[1], r[2], 0, 0) for c, r in zip(cs, raw)]; b2 = [r + tw(r[1], q[1], q[2]) for r, q in zip(b1, raw2)]; ps = []
    with torch.no_grad():
        for n in nets: t = collate(b2 if n.two else b1); ps.append(torch.sigmoid(n(*(t[:4] + t[6:]))).numpy())
    for k in range(len(cs)):
        if not T[k]: continue
        nb = raw[k][1] > 0; c = raw[k][2][nb].astype(np.float32) / 255 if nb.any() else np.zeros(1); rows.append([made_of(T[k], G), c.mean(), c.min(), t2[k] == T[k]] + [p[k] for p in ps]); names.append(key)
A = np.array(rows, np.float32); names = np.array(names); np.save("gen_eval.npy", A); json.dump(names.tolist(), open("gen_eval_names.json", "w", encoding="utf-8"), ensure_ascii=False)
vn = [os.path.basename(os.path.dirname(f)) for f in sys.argv[6:]]


def report(tag, m):
    a = A[m]; y = (a[:, 0] > 0).astype(np.float32); err = y == 0; dis = a[:, 3] == 0
    if err.sum() < 5 or y.sum() < 5: print(f"{tag}: 行 {len(a)}、誤り {int(err.sum())}(少なすぎるので省略)"); return
    S = [("自信の最小", a[:, 2]), ("食い違い+自信", a[:, 2] - dis)] + [(v, a[:, 4 + j]) for j, v in enumerate(vn)]; r = float(dis.mean())
    print(f"{tag}: 行 {len(a)}、誤り {err.mean():.1%} | 食い違い: 要確認 {r:.1%} で拾える {(dis & err).sum() / err.sum():.1%}、残り {err[~dis].mean():.2%} | " + " | ".join(f"{nm}: AUC {auc(y, s):.3f}、同じ {r:.0%} で拾える {catch(y, s, r)[0]:.1%}、残り {catch(y, s, r)[1]:.2%}" for nm, s in S))


print("書いた文字列のうち読めた割合(見た目ごと):"); [print(f"  {k}: {v[0] / max(v[1], 1):.1%} ({v[1]})") for k, v in sorted(rec.items())]
report("全体", np.ones(len(A), bool)); report("印字", np.char.endswith(names, "印字")); report("手書き風", np.char.endswith(names, "手書き風"))
for st in sorted({n.split("/")[0] for n in names}): report("  " + st, np.char.startswith(names, st + "/"))
