"""軽い読み手(生徒)の網と、今の読み手(先生)を ONNX から読み込む部品。distill_train.py(蒸留の学習と書き出し)から使う。
  生徒の考え方: 先生(g3f・g1)は、最後の層の手前までで計算のほとんどを使っている。そこを小さく作り直し、最後の層(約 3,600 字種の判定)は先生のものをそのまま使う。
    - 深い層を「横 4 画素に 1 コマ」で計算する(g3f は全部の層が横 2 画素に 1 コマ)。g3f 向けの生徒は、最後に 1 コマを 2 コマに分けて「横 2 画素に 1 コマ」の特徴を出す。
    - チャンネル数を約 0.8 倍にする。高さ 2 → 1 にまとめる畳み込みを、チャンネルごとの軽いものに替える。
  出力は先生の「空白のコマを飛ばす版」と同じ形(emb = 各コマの特徴、zb = そのコマに字がありそうかの点数)なので、ocr_pipe.LineReader がそのまま読める。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def ds(i, o, s=(1, 1)): return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class T1d(nn.Module):
    def __init__(self, c, k=7): super().__init__(); self.f = nn.Sequential(nn.Conv1d(c, c, k, padding=k // 2, groups=c, bias=False), nn.BatchNorm1d(c), nn.ReLU(inplace=True), nn.Conv1d(c, c, 1, bias=False), nn.BatchNorm1d(c))
    def forward(self, x): return F.relu(x + self.f(x))


class LiteNet(nn.Module):
    """x: [B, 1, 32, W](0〜1、白 = 1)→ (emb [B, E, T], zb [B, T])。up=2 なら T = W/2(g3f 向け)、up=1 なら T = W/4(g1 向け)。"""
    def __init__(self, emb=192, up=2, ch=(24, 48, 96, 192, 320), k=7, nseq=3, full_merge=False):
        super().__init__(); c0, c1, c2, c3, c4 = ch; self.up, self.E = up, emb
        self.cnn = nn.Sequential(nn.Conv2d(1, c0, 3, 2, 1, bias=False), nn.BatchNorm2d(c0), nn.ReLU(inplace=True), ds(c0, c1), ds(c1, c2, (2, 2)), ds(c2, c2), ds(c2, c3, (2, 1)), ds(c3, c3), ds(c3, c4, (2, 1)),
                                 nn.Conv2d(c4, c4, (2, 1), groups=1 if full_merge else c4, bias=False), nn.BatchNorm2d(c4), nn.ReLU(inplace=True))
        self.seq = nn.Sequential(*[T1d(c4, k) for _ in range(nseq)]); self.emb = nn.Sequential(nn.Conv1d(c4, emb * up, 1, bias=False), nn.BatchNorm1d(emb * up), nn.ReLU(inplace=True))
        self.gate = nn.Sequential(nn.Conv1d(emb, 64, 1), nn.ReLU(inplace=True), nn.Conv1d(64, 1, 1))

    def feat(self, x):
        f = self.emb(self.seq(self.cnn(x).squeeze(2)))
        if self.up > 1: B, _, T = f.shape; f = f.reshape(B, self.E, self.up, T).permute(0, 1, 3, 2).reshape(B, self.E, T * self.up)   # 1 コマを up コマに分ける
        return f

    def forward(self, x): f = self.feat(x); return f, self.gate(f.detach() if self.training else f)[:, 0]


SHAPES = {"g3f": {"a": dict(emb=192, up=2, ch=(24, 48, 96, 192, 320)), "b": dict(emb=192, up=2, ch=(16, 32, 80, 160, 256)), "c": dict(emb=192, up=2, ch=(32, 64, 128, 224, 352))},   # a = 標準、b = さらに細い版(速いが、先生との一致は下がる)、c = 太い版(遅いが、先生に近い)
          "g1": {"a": dict(emb=480, up=1, ch=(24, 48, 112, 208, 304), k=5), "b": dict(emb=480, up=1, ch=(16, 32, 80, 160, 272), k=5), "c": dict(emb=480, up=1, ch=(32, 64, 128, 240, 336), k=5)}}   # 2 人の読み手が似すぎないよう、g1 向けは幅と畳み込みの長さを変えてある


class OnnxNet(nn.Module):
    """ONNX の読み手(line_body.onnx)を、torch でそのまま計算する(GPU で先生として動かすため)。使われている演算(Conv・Relu・Add・Squeeze・Gather・Constant)だけに対応。"""
    def __init__(self, path):
        super().__init__(); import onnx
        from onnx import numpy_helper as nh
        m = onnx.load(path); self.nodes = []; self.outs = [o.name for o in m.graph.output]; self.inp = m.graph.input[0].name; self.P = nn.ParameterDict(); self.names = {}
        for i in m.graph.initializer: self.names[i.name] = f"p{len(self.names)}"; self.P[self.names[i.name]] = nn.Parameter(torch.from_numpy(nh.to_array(i).copy()), requires_grad=False)
        for n in m.graph.node:
            at = {a.name: (list(a.ints) if a.ints else nh.to_array(a.t) if a.HasField("t") else a.i) for a in n.attribute}
            if n.op_type == "Constant": self.names[n.output[0]] = f"p{len(self.names)}"; self.P[self.names[n.output[0]]] = nn.Parameter(torch.from_numpy(np.array(at["value"]).copy()), requires_grad=False); continue
            self.nodes.append((n.op_type, list(n.input), list(n.output), at))

    def forward(self, x):
        v = {self.inp: x}; g = lambda k: self.P[self.names[k]] if k in self.names else v[k]
        for op, i, o, at in self.nodes:
            if op == "Conv":
                w = g(i[0 + 1]); b = g(i[2]) if len(i) > 2 else None; p = at.get("pads", [0] * (2 * (w.dim() - 2))); nd = w.dim() - 2; assert p[:nd] == p[nd:]
                r = (F.conv2d if nd == 2 else F.conv1d)(g(i[0]), w, b, at.get("strides", [1] * nd), p[:nd], at.get("dilations", [1] * nd), at.get("group", 1))
            elif op == "Relu": r = F.relu(g(i[0]))
            elif op == "Add": r = g(i[0]) + g(i[1])
            elif op == "Squeeze": r = g(i[0]).squeeze(int(g(i[1]).reshape(-1)[0]) if len(i) > 1 else at["axes"][0])
            elif op == "Gather": r = g(i[0]).select(at.get("axis", 0), int(g(i[1])))
            else: raise NotImplementedError(op)
            v[o[0]] = r
        return [v[k] for k in self.outs]


class Teacher(nn.Module):
    """先生: line_body.onnx(特徴)+ line_head.npz(最後の層)→ (特徴 [B, E, T], 字種ごとの点数 [B, T, NC])。"""
    def __init__(self, body_onnx):
        super().__init__(); import os
        self.body = OnnxNet(body_onnx); h = np.load(os.path.join(os.path.dirname(os.path.abspath(body_onnx)), "line_head.npz")); self.W = nn.Parameter(torch.from_numpy(h["W"]), requires_grad=False); self.b = nn.Parameter(torch.from_numpy(h["b"]), requires_grad=False)

    def forward(self, x): f = self.body(x)[0]; return f, self.logits(f)
    def head(self, v): return v @ self.W.T + self.b   # v: [..., E] → 字種ごとの点数 [..., NC]
    def logits(self, f): return self.head(f.transpose(1, 2))


def export_body(net, path, meta=None):
    """生徒を line_body.onnx の形で書き出す。meta(門番のしきい値 tau、最後の層の置き場所 head など)は ONNX の付帯情報に入れる。"""
    import onnx
    net.eval(); torch.onnx.export(net, torch.ones(1, 1, 32, 320), path, input_names=["image"], output_names=["emb", "zb"], dynamic_axes={"image": {0: "b", 3: "w"}, "emb": {0: "b", 2: "t"}, "zb": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
    if meta:
        m = onnx.load(path)
        for k, val in meta.items(): e = m.metadata_props.add(); e.key = k; e.value = str(val)
        onnx.save(m, path)
