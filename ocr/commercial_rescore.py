"""100% commercial-clean INT8 Quantized Character-Level Bidirectional Transformer Rescorer (rescore_clean).

Designed for safe CPU CTC Top-K candidate rescoring (zero hallucination: selects only among
visually grounded CTC candidates using bidirectional character context).

Usage:
  python commercial_rescore.py OUT_DIR [--chars-from DIR_OR_TXT] [--steps 30000] [--batch 256]
"""
import argparse
import os
import pickle
import sys
import time
import unicodedata
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("EXCLUDE_POOLS", "u_ir,u_rvl,u_jdoc")

import commercial_synth as CS
import ocrsynth as S

_CONF_GROUPS = [
    list("閉開関閾附団門"),
    list("遮進遊返通道適連"),
    list("元完冗充先光院"),
    list("番書審簿署"),
    list("備御復"),
    list("区画価"),
    list("来未末本木"),
    list("低信"),
    list("按接授長操捏"),
    list("教数"),
    list("撃整"),
    list("企金全"),
    list("助動勘"),
    list("染築"),
    list("右石"),
    list("含合会"),
    list("流減"),
    list("田日目白"),
    list("請調論護期"),
    list("控捏"),
    list("載裁齟"),
    list("者憑否"),
    list("応癒"),
    list("則側"),
    list("等辱蓉簿"),
    list("付忖"),
    list("地指"),
    list("登盤"),
    list("柴契突"),
    list("哲切"),
    list("夫大"),
    list("0Oo○"),
    list("B8"),
    list("1IlT7"),
    list("=-ー~"),
    list(",.、。:"),
    list("バパハ"),
    list("ボポホ"),
    list("ブプフ"),
    list("ベペヘ"),
    list("ビピヒ"),
    list("ばぱは"),
    list("XK"),
    list("MN"),
    list("PDR"),
]

# 100% code-authored public-domain style administrative / security / accounting / academic building blocks
_DOMAIN_CLAUSES = (
    "企業会計審議会内部統制部会", "財務報告に係る内部統制の評価及び監査の基準",
    "サイバー攻撃の脅威と技術的対策", "不正プロンプトを入力するプロンプトインジェクション攻撃",
    "サイバー侵入を手助けするリクエストを拒否する保護措置", "外部由来のデータで汚染されないよう配慮が必要",
    "基盤インフラにおける設定ミスや認証不備といった従来型の脆弱性", "AIコンパニオンアプリのメッセージング基盤",
    "サプライチェーンや委託先を狙った攻撃へのセキュリティ対策", "機密データが流出した事例が報告されています",
    "処理の流れを図1に示す", "システムの概要を表2に示す", "そこに含まれる情報の一部を自然言語文に変換して表現する",
    "モジュール(右上点線枠内)と対話処理モジュール(下点線枠内)で構成", "ユーザとシステムが同じシーンを同一方向から参照",
    "複数税率に対応した仕入税額控除の方式として適格請求書等保存方式が開始されます",
    "一定の事項が記載された請求書や納品書その他これらに類する書類", "原則として適格請求書発行事業者から交付を受けた請求書等の保存が必要",
    "納税地を所轄する税務署長から登録を受け適格請求書発行事業者登録簿に登載",
    "一橋大学教授", "東京大学教授", "京都大学教授", "早稲田大学教授", "慶應義塾大学教授", "青山学院大学教授", "法政大学教授",
    "執行役社長", "代表取締役社長", "常任監査役", "社外監査役", "公認会計士",
    "購買稟議および納品証憑の原本照合", "緊急稟議における承認閾値の妥当性", "在庫帳簿と実地数量の齟齬調査",
    "保管媒体の毀損および契約瑕疵の確認", "操作履歴の改竄防止と予実乖離の検証",
)
_CONF_MAP = {}
for grp in _CONF_GROUPS:
    for ch in grp:
        _CONF_MAP[ch] = [c for c in grp if c != ch]


class SelfAttnBlock(nn.Module):
    def __init__(self, d_model=256, nhead=4, dim_ff=768, drop=0.1):
        super().__init__()
        self.nhead = nhead
        self.dhead = d_model // nhead
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(drop),
        )

    def forward(self, x, pad_bias):
        B, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.nhead, self.dhead).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) * (self.dhead ** -0.5)
        att = (att + pad_bias).softmax(dim=-1)
        out = self.drop((att @ v).transpose(1, 2).reshape(B, L, D))
        x = x + self.proj(out)
        return x + self.ff(self.ln2(x))


class CharContextTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=4, dim_ff=768, max_len=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([SelfAttnBlock(d_model, nhead, dim_ff) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, ids):
        B, L = ids.shape
        pos_ids = torch.arange(L, device=ids.device, dtype=torch.long).unsqueeze(0)
        h = self.emb(ids) + self.pos(pos_ids)
        pad_bias = (ids == 0).to(h.dtype)[:, None, None, :] * (-1e4)
        for blk in self.blocks:
            h = blk(h, pad_bias)
        return self.head(self.ln_f(h))


def _load_clean_pool_texts(chars_set):
    cands = [
        os.path.abspath(os.path.join(HERE, "..", "data", "clean_scratch", "prep_clean.pkl")),
        "/mnt/c/Users/nyham/work/audit-evidence-light-models/data/clean_scratch/prep_clean.pkl",
        r"C:\Users\nyham\work\audit-evidence-light-models\data\clean_scratch\prep_clean.pkl",
    ]
    pkl = next((p for p in cands if os.path.isfile(p)), "")
    if not pkl:
        return []
    teach = pickle.load(open(pkl, "rb"))
    CS.assert_clean_keys(teach.keys())
    out = []
    seen = set()
    for v in teach.values():
        tm = v.get("tm")
        for idx, (sc, tx) in enumerate(zip(v.get("s", []), v.get("t", []))):
            if not tx or not tx.strip():
                continue
            ok = (sc >= 0.95) if tm is None else (sc >= 0.75 and unicodedata.normalize("NFKC", tx) == unicodedata.normalize("NFKC", tm[idx]))
            if not ok:
                continue
            cl = "".join(c for c in tx.strip() if c in chars_set)
            if 4 <= len(cl) <= 96 and cl not in seen:
                seen.add(cl)
                out.append(cl)
    return out


def _synth_text_clean(rng, pool_texts=()):
    k = rng.random()
    if k < 0.28:
        c1 = str(rng.choice(_DOMAIN_CLAUSES))
        if rng.random() < 0.65:
            c2 = str(rng.choice(_DOMAIN_CLAUSES))
            sep = str(rng.choice(["、", "。", "・", "および", "ならびに", " "]))
            s = f"{c1}{sep}{c2}"
        else:
            s = c1
        return "".join(c for c in s if c in S.KEEPSET)[:112]
    elif k < 0.46 and pool_texts:
        s = pool_texts[int(rng.integers(len(pool_texts)))]
        return "".join(c for c in s if c in S.KEEPSET)[:112]
    elif k < 0.64:
        s = CS.hard_confusion_line(rng, max_chars=72)
    elif k < 0.82:
        s = CS.sentence_clean(rng)
    elif k < 0.93:
        s = CS.rand_line_clean(rng, max_chars=64, p_code=0.40)
    else:
        parts = [CS.jp_word_clean(rng), str(rng.choice(["", ":", "(", " "])), CS.code_clean(rng)]
        if rng.random() < 0.5:
            parts.append(CS.jp_word_clean(rng))
        s = "".join(parts)
    return S.to_label(s)[:112]


def _make_batch(rng, bs, chars, c2i, mask_id, max_len=112, pool_texts=()):
    seqs = []
    n_c = len(chars)
    while len(seqs) < bs:
        t = _synth_text_clean(rng, pool_texts=pool_texts)
        if len(t) < 4 or S.OTHER in t:
            continue
        ids = [c2i[c] for c in t if c in c2i][:max_len]
        if len(ids) >= 4:
            seqs.append((t[:len(ids)], ids))
    L = max(len(x[1]) for x in seqs)
    inp = np.zeros((bs, L), dtype=np.int64)
    tgt = np.full((bs, L), -100, dtype=np.int64)
    for bi, (txt, ids) in enumerate(seqs):
        n = len(ids)
        inp[bi, :n] = ids
        k_corrupt = max(1, int(round(0.20 * n)))
        pos = rng.choice(n, size=min(n, k_corrupt), replace=False)
        for p in pos:
            tgt[bi, p] = ids[p]
            r = rng.random()
            if r < 0.65:
                inp[bi, p] = mask_id
            elif r < 0.90:
                ch = txt[p]
                nb = [c for c in _CONF_MAP.get(ch, []) if c in c2i]
                inp[bi, p] = c2i[str(rng.choice(nb))] if nb else mask_id
            elif r < 0.95:
                inp[bi, p] = int(rng.integers(1, n_c + 1))
    return torch.from_numpy(inp), torch.from_numpy(tgt)


def train_rescore(out_dir, chars_from=None, steps=30000, bs=256, lr=1e-3):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    if chars_from:
        cpath = os.path.join(chars_from, "chars.txt") if os.path.isdir(chars_from) else chars_from
        chars = open(cpath, encoding="utf-8").read().rstrip("\n")
        S.MODE = "v3"
        S.CHARS = chars
        S.C2I = {c: i + 1 for i, c in enumerate(chars)}
        S.KEEPSET = set(chars) - {S.OTHER}
    else:
        chars = CS.set_clean_charset("clean_v2")
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    mask_id = len(chars) + 1
    vocab_size = len(chars) + 2

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pool_texts = _load_clean_pool_texts(S.KEEPSET)
    net = CharContextTransformer(vocab_size=vocab_size, d_model=256, nhead=4, num_layers=4, dim_ff=768, max_len=128).to(dev)
    print(f"train_rescore: vocab={vocab_size} permissive_pool={len(pool_texts)} params={sum(p.numel() for p in net.parameters())/1e6:.2f}M steps={steps}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 4), pct_start=0.06)
    rng = np.random.default_rng(42)
    rng_val = np.random.default_rng(999)
    val_batches = [_make_batch(rng_val, min(128, bs), chars, c2i, mask_id, pool_texts=pool_texts) for _ in range(min(12, max(2, steps // 100)))]

    t0 = time.time()
    tl = 0.0
    eval_every = min(5000, max(500, steps // 4))
    for step in range(1, steps + 1):
        inp, tgt = _make_batch(rng, bs, chars, c2i, mask_id, pool_texts=pool_texts)
        inp, tgt = inp.to(dev), tgt.to(dev)
        with torch.amp.autocast(dev, dtype=torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16, enabled=(dev == "cuda")):
            lg = net(inp)
            loss = F.cross_entropy(lg.float().reshape(-1, vocab_size), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        tl += float(loss.item())
        if step % 500 == 0 or step == steps:
            n_ = 500 if step % 500 == 0 else (step % 500)
            print(f"step {step}/{steps} loss={tl / max(n_, 1):.4f} {step / max(time.time() - t0, 1e-6):.1f} it/s", flush=True)
            tl = 0.0
        if step % eval_every == 0 or step == steps:
            net.eval()
            hit = tot = 0
            with torch.no_grad():
                for vx, vy in val_batches:
                    pred = net(vx.to(dev)).argmax(-1).cpu()
                    m = vy != -100
                    hit += int((pred[m] == vy[m]).sum())
                    tot += int(m.sum())
            net.train()
            print(f"  val_mlm_acc={hit / max(tot, 1):.4f} ({hit}/{tot})", flush=True)

    net.cpu().eval()
    fp32_path = os.path.join(out_dir, "rescore_fp32.onnx")
    int8_path = os.path.join(out_dir, "rescore.onnx")
    dummy = torch.randint(1, vocab_size, (2, 24), dtype=torch.long)
    torch.onnx.export(
        net,
        (dummy,),
        fp32_path,
        input_names=["ids"],
        output_names=["logits"],
        dynamic_axes={"ids": {0: "b", 1: "l"}, "logits": {0: "b", 1: "l"}},
        opset_version=17,
        dynamo=False,
    )
    tmp_int8 = os.path.join(out_dir, "rescore.onnx.tmp")
    quantize_dynamic(fp32_path, tmp_int8, weight_type=QuantType.QUInt8)
    os.remove(fp32_path)
    open(os.path.join(out_dir, "chars.txt"), "w", encoding="utf-8").write(chars)
    sess = ort.InferenceSession(tmp_int8, providers=["CPUExecutionProvider"])
    for b_, l_ in ((1, 4), (3, 37)):
        out = sess.run(None, {"ids": np.full((b_, l_), mask_id, dtype=np.int64)})[0]
        assert out.shape == (b_, l_, vocab_size)
    os.replace(tmp_int8, int8_path)
    sz = os.path.getsize(int8_path) / (1024 * 1024)
    print(f"RESCORE_CLEAN_DONE {out_dir} size={sz:.2f}MB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--chars-from", default=None)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    train_rescore(args.out_dir, args.chars_from, args.steps, args.batch, args.lr)
