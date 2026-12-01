"""行の「種類・向き・文字の種類」を見る専用モデル(LineCheck2。c1 の拡張版)。読み取りの前に、行の切り抜きごとに 3 つを答える:
    種類       : 印字 / 手書き / 字ではない(裏写りだけ、模様、罫線、ノイズ、2 行にまたがった切り抜き)
    向き       : 正しい / 上下逆さま(字のときだけ)
    文字の種類 : 日本語(かな・漢字を含む)/ 英数字・記号だけ / その他の言語(ハングル、簡体字の中国語、タイ文字、キリル文字など)
  使いみち: 行ごとの向き直し、字ではない行の除外、読み取りモデルが学習していない行(手書き・外国語)に印を付けて誤読をそのまま出さないようにする。
  手書きの学習データは、実物が手元に無いので合成だけ: 行書体・楷書体・教科書体と欧文の手書き風の書体を、1 字ずつ位置・大きさ・傾きを揺らして描き、全体をゆがめたもの。
usage: python linecheck2.py OUT_DIR [STEPS=24000] [BATCH=192] [WIDTH=1.0]   ONNX は横 4 画素ごとの 8 個の点数(種類 3、向き 2、文字の種類 3)を返す。"""
import os, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import linecheck as C1
S = C1.S; FD = "C:/Windows/Fonts/"
HAND_JP = [f for f in ("HGRGY.TTC", "HGRSKP.TTF", "HGRKK.TTC", "UDDigiKyokashoN-R.ttc", "UDDigiKyokashoN-B.ttc") if os.path.exists(FD + f)]
HAND_LAT = [f for f in ("BRADHITC.TTF", "Inkfree.ttf", "LHANDW.TTF", "MISTRAL.TTF", "PRISTINA.TTF", "TEMPSITC.TTF", "ITCKRIST.TTF", "segoepr.ttf", "segoesc.ttf", "FREESCPT.TTF", "comic.ttf", "VINERITC.TTF") if os.path.exists(FD + f)]
SIMP = "这们说时过发对还经开问进现见实际业东车门马书华电话亿与专为认让给谁请读写买卖钱银题页员边远运达连选区医药关闭间闻阳阴险隐难须顾顺领频颜风飞饭馆验骑鱼鸟龙"
OTHER = [("malgun.ttf", lambda r: "".join(chr(int(r.integers(0xAC00, 0xD7A4))) for _ in range(int(r.integers(2, 12))))),
         ("msyh.ttc", lambda r: "".join(str(r.choice(list(SIMP))) if r.random() < 0.6 else str(r.choice(S.KANJI1[:1500])) for _ in range(int(r.integers(3, 14))))),
         ("simsun.ttc", lambda r: "".join(str(r.choice(list(SIMP))) if r.random() < 0.6 else str(r.choice(S.KANJI1[:1500])) for _ in range(int(r.integers(3, 14))))),
         ("LEELAWAD.TTF", lambda r: "".join(chr(int(r.integers(0x0E01, 0x0E2F))) for _ in range(int(r.integers(3, 16))))),
         ("arial.ttf", lambda r: "".join(chr(int(r.integers(0x0410, 0x0450))) for _ in range(int(r.integers(3, 16))))),
         ("arial.ttf", lambda r: "".join(chr(int(r.integers(0x0391, 0x03CA))) for _ in range(int(r.integers(3, 14))) if True).replace("\u03a2", "α")),
         ("Nirmala.ttc", lambda r: "".join(chr(int(r.integers(0x0915, 0x093A))) for _ in range(int(r.integers(3, 12)))))]
OTHER = [o for o in OTHER if os.path.exists(FD + o[0])]


def script_of(t): return 0 if any(0x3040 <= ord(c) <= 0x30FF or 0x4E00 <= ord(c) <= 0x9FFF for c in t) else 1   # 0 = 日本語、1 = 英数字・記号だけ


def warp(rng, a, amp):
    """全体をなめらかにゆがめる(手書きの線の揺れ)。"""
    h, w = a.shape; gx = cv2.resize(rng.normal(0, 1, (3, max(2, w // 24 + 2))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * amp; gy = cv2.resize(rng.normal(0, 1, (3, max(2, w // 24 + 2))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * amp
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); return cv2.remap(a, xx + gx, yy + gy, cv2.INTER_LINEAR, borderValue=255)


def hand_line(rng):
    """手書き風の行: 1 字ずつ位置・大きさ・傾きを揺らして描き、全体をゆがめる。"""
    for _ in range(10):
        k = rng.random(); t = S.rand_line_v3(rng, int(rng.integers(2, 20))) if k < 0.75 else str(rng.choice(C1.SHORT + ["1", "25", "380", "12/3", "済", "山田", "佐藤", "OK"])); fs = int(rng.integers(22, 46)); jf = str(rng.choice(HAND_JP)); lf = str(rng.choice(HAND_LAT)); ink = int(rng.integers(0, 110))
        im = Image.new("L", (int(fs * (len(t) + 3) * 1.25), fs * 3), 255); x = fs * 0.5; ok = False; tilt = rng.uniform(-0.06, 0.06)
        for i, ch in enumerate(t):
            if ch.isspace(): x += fs * 0.4; continue
            f = ImageFont.truetype(FD + (lf if ord(ch) < 128 else jf), max(8, int(fs * rng.uniform(0.85, 1.15)))); g = Image.new("L", (fs * 2, fs * 2), 0); ImageDraw.Draw(g).text((fs * 0.4, fs * 0.3), ch, font=f, fill=255); g = g.rotate(rng.uniform(-7, 7), resample=Image.BILINEAR); bb = g.getbbox()
            if bb is None: continue
            g = g.crop(bb); y = fs * 0.9 + (bb[1] - fs * 0.3) + rng.uniform(-0.07, 0.07) * fs + tilt * x; im.paste(Image.new("L", g.size, ink), (int(x), int(y)), g); x += g.size[0] + fs * rng.uniform(0.0, 0.22); ok = True
        if not ok: continue
        a = np.asarray(im); ys, xs = np.where(a < 200)
        if len(ys) < 5: continue
        m = int(fs * 0.25); a = a[max(0, ys.min() - int(rng.integers(1, m + 2))):ys.max() + int(rng.integers(2, m + 3)), max(0, xs.min() - int(rng.integers(0, fs))):xs.max() + int(rng.integers(1, fs))]; a = warp(rng, a, rng.uniform(0.6, 2.2) * fs / 32)
        if rng.random() < 0.3: a = cv2.erode(a, np.ones((2, 2), np.uint8))   # 太いペン
        a = C1.fit32(S.degrade(rng, a, 0.6))
        return a, t
    return S.line_sample_v3(rng, max_w=512)


def other_line(rng):
    fn, gen = OTHER[int(rng.integers(len(OTHER)))]; t = gen(rng); fs = int(rng.integers(16, 44)); f = ImageFont.truetype(FD + fn, fs); im = Image.new("L", (int(fs * (len(t) + 3) * 1.2), fs * 3), 255); ImageDraw.Draw(im).text((fs // 2, fs // 2), t, font=f, fill=0); a = np.asarray(im); ys, xs = np.where(a < 128)
    if len(ys) < 5: return other_line(rng)
    m = int(fs * 0.3); a = a[max(0, ys.min() - int(rng.integers(1, m + 2))):ys.max() + int(rng.integers(2, m + 3)), max(0, xs.min() - int(rng.integers(0, fs))):xs.max() + int(rng.integers(1, fs))]; return C1.fit32(S.degrade(rng, a, 0.9)), t


def sample(rng, buf):
    """→ (画像 [32, w], 種類 0 印字 / 1 手書き / 2 字ではない, 向き 0 正 / 1 逆 / -1 対象外, 文字の種類 0 日本語 / 1 英数字 / 2 その他 / -1 対象外)"""
    k = rng.random(); kind = 0; t = ""
    if k < 0.30: a, t = S.line_sample_v3(rng, max_w=512); sc = script_of(t)
    elif k < 0.36: t = str(rng.choice(C1.SHORT)); a, _ = S.line_sample_v3(rng, max_w=512, text=t); sc = script_of(t)
    elif k < 0.50 and C1.TR_KEYS: a, t = C1.pos_real(rng, buf); sc = script_of(t)
    elif k < 0.66: a, t = hand_line(rng); kind = 1; sc = script_of(t)
    elif k < 0.73 and OTHER: a, t = other_line(rng); sc = 2
    elif k < 0.90 or not C1.TR_KEYS: a = C1.neg_synth(rng); kind = 2; sc = -1
    else: a = C1.neg_real(rng); kind = 2; sc = -1
    if a.shape[0] != 32: a = C1.fit32(a)
    o = -1 if kind == 2 else 0
    if rng.random() < 0.5:
        a = np.ascontiguousarray(a[::-1, ::-1])
        if kind != 2: o = -1 if all(c in C1.SYM or c.isspace() for c in t) else 1
    return a[:, :512], kind, o, sc


class LineCheck2(nn.Module):
    def __init__(self, w=1.0):
        super().__init__(); c = lambda n: int(round(n * w / 8) * 8); ds = C1.ds
        self.cnn = nn.Sequential(nn.Conv2d(1, c(16), 3, 2, 1, bias=False), nn.BatchNorm2d(c(16)), nn.ReLU(inplace=True), ds(c(16), c(32), (2, 2)), ds(c(32), c(64)), ds(c(64), c(96), (2, 1)), ds(c(96), c(96)), ds(c(96), c(128), (2, 1)), nn.Conv2d(c(128), c(128), (2, 1), bias=False), nn.BatchNorm2d(c(128)), nn.ReLU(inplace=True))
        self.seq = nn.Sequential(nn.Conv1d(c(128), c(128), 7, padding=3, groups=c(128), bias=False), nn.BatchNorm1d(c(128)), nn.ReLU(inplace=True), nn.Conv1d(c(128), c(128), 1, bias=False), nn.BatchNorm1d(c(128)), nn.ReLU(inplace=True)); self.out = nn.Conv1d(c(128), 8, 1)

    def forward(self, x): return self.out(self.seq(self.cnn(x).squeeze(2)))   # [B, 8, W/4]: 種類 3、向き 2、文字の種類 3


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed): self.seed = seed
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); buf = []
        while True: yield sample(rng, buf)


def collate(b):
    w = (max(x[0].shape[1] for x in b) + 15) // 16 * 16; x = torch.ones(len(b), 1, 32, w)
    for i, s in enumerate(b): x[i, 0, :, :s[0].shape[1]] = torch.from_numpy(s[0].astype(np.float32) / 255.0)
    return x, torch.tensor([s[1] for s in b]), torch.tensor([s[2] for s in b]), torch.tensor([s[3] for s in b]), torch.tensor([s[0].shape[1] for s in b])


def losses(z, k, o, sc): return F.cross_entropy(z[:, :3], k, label_smoothing=0.03) + F.cross_entropy(z[:, 3:5], o, ignore_index=-1) + F.cross_entropy(z[:, 5:8], sc, ignore_index=-1)


if __name__ == "__main__":
    out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 24000; bs = int(sys.argv[3]) if len(sys.argv) > 3 else 192; width = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; os.makedirs(out, exist_ok=True); dev = "cuda"
    rng = np.random.default_rng(4242); vb = []; val = [sample(rng, vb) for _ in range(5000)]; net = LineCheck2(width).to(dev); print("params", sum(p.numel() for p in net.parameters()), "取り置きの種類の内訳", np.bincount([s[1] for s in val]).tolist(), "手書き風の書体", len(HAND_JP), len(HAND_LAT), "その他の言語の書体", len(OTHER), flush=True)
    rows = [np.pad(s[0], ((2, 2), (2, 514 - s[0].shape[1])), constant_values=128) for s in val if s[1] == 1][:14] + [np.pad(s[0], ((2, 2), (2, 514 - s[0].shape[1])), constant_values=128) for s in val if s[3] == 2][:8]; cv2.imwrite("peek/c2_hand_other.png", np.concatenate(rows))
    dl = torch.utils.data.DataLoader(Stream(9), batch_size=bs, num_workers=int(os.environ.get("WORKERS", 12)), collate_fn=collate, persistent_workers=True, prefetch_factor=4); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = 0.0
    for step, (x, k, o, sc, ws) in enumerate(dl, 1):
        with torch.autocast("cuda", dtype=torch.float16): lg = net(x.to(dev, non_blocking=True))
        loss = losses(C1.pooled(lg.float(), ws), k.to(dev), o.to(dev), sc.to(dev)); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 4000 == 0 or step == steps:
            net.eval(); Z = []
            with torch.no_grad():
                for i in range(0, len(val), 200): b = collate(val[i:i + 200]); Z.append(C1.pooled(net(b[0].to(dev)).float(), b[4]).cpu())
            Z = torch.cat(Z).numpy(); K = np.array([s[1] for s in val]); O = np.array([s[2] for s in val]); SC = np.array([s[3] for s in val]); pk = Z[:, :3].argmax(1); po = Z[:, 3:5].argmax(1); ps = Z[:, 5:8].argmax(1); net.train()
            print("  取り置き: 種類 %.4f(印字→印字 %.4f、手書き→手書き %.4f、字でない→字でない %.4f、字を字でないと誤る %.4f)| 向き %.4f | 文字の種類 %.4f(その他の言語を当てる %.4f)" % ((pk == K).mean(), (pk[K == 0] == 0).mean(), (pk[K == 1] == 1).mean(), (pk[K == 2] == 2).mean(), (pk[K < 2] == 2).mean(), (po == O)[O >= 0].mean(), (ps == SC)[SC >= 0].mean(), (ps[SC == 2] == 2).mean()), flush=True); torch.save(net.state_dict(), f"{out}/check.pt")
        if step >= steps: break
    net.eval().cpu(); torch.onnx.export(net, torch.ones(1, 1, 32, 320), f"{out}/check.onnx", input_names=["image"], output_names=["logits"], dynamic_axes={"image": {0: "b", 3: "w"}, "logits": {0: "b", 2: "t"}}, opset_version=17, dynamo=False); print("CHECKDONE", flush=True)
