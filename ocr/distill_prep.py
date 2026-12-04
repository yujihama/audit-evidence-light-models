"""軽い読み手(生徒)の蒸留に使うページを用意する(GPU は不要。検証データは使わない)。
  1. 公開の実ページ(ラベルなし)を Hugging Face から取り込み、長辺 1414 画素の白黒にして保存する。利用条件が明記されているものだけを使う(docs/data_sources.md で注意つきの 3 種類は使わない)。u_nwpo と u_cuad は使っていない(枚数が少ない・契約書の本文で種類が偏るため)。
  2. 自作の合成ページ(detsynth.py。表・段落・様式)を作って保存する。
  3. 行の検出 d4 で行の箱を出し、OUT/boxes.pkl に保存する({ファイル: 箱 [N, 4, 2]})。蒸留では、この箱で切り抜いた行を先生と生徒に同じように見せる。
  前もって wordfreq.json(mk_wordfreq.py)と和文フォント(管理簿 7-16 節のコマンド)を用意する。
usage: python distill_prep.py OUT_DIR [合成ページの枚数=2500] [実ページを取り込むか=1]   (環境変数 REAL_MAX: 実ページを 1 種類あたり何枚までにするか。STAGES・ONLY・SYNTH_FROM: 段を分けて並べて動かすとき用)"""
import glob, os, pickle, sys, time
os.environ["AFFINITY"] = "0"
import numpy as np, cv2
out = sys.argv[1]; NS = int(sys.argv[2]) if len(sys.argv) > 2 else 2500; REAL = (sys.argv[3] if len(sys.argv) > 3 else "1") == "1"; os.makedirs(out, exist_ok=True)
SETS = [("u_cord", "naver-clova-ix/cord-v2", 600), ("u_sroie", "jsdnrs/ICDAR2019-SROIE", 600), ("u_tern", "Azzindani/Tern_Business_Documents", 489), ("u_pol", "Isamu136/Japanese-Political-Money-OCR-with-Qwen", 400), ("u_invjp", "raihan-js/invoice-check-jp", 400),
        ("u_kat", "katanaml-org/invoices-donut-data-v1", 200), ("u_ptinv", "Francisco-Cruz/InvoicesReceiptsPT", 120), ("u_dln", "docling-project/DocLayNet-v1.2", 1200)]


def save(a, f, long=1414):
    g = np.asarray(a.convert("L")); r = long / max(g.shape)
    if r < 1: g = cv2.resize(g, (int(g.shape[1] * r), int(g.shape[0] * r)), interpolation=cv2.INTER_AREA)
    if min(g.shape) >= 200: cv2.imwrite(f, g, [cv2.IMWRITE_JPEG_QUALITY, 92]); return True
    return False


STAGES = os.environ.get("STAGES", "real,synth,det").split(","); ONLY = [v for v in os.environ.get("ONLY", "").split(",") if v]; SETS = [v for v in SETS if not ONLY or v[0] in ONLY]   # 並べて動かすとき用: STAGES で段を、ONLY でデータセットを選ぶ
if REAL and "real" in STAGES:
    from datasets import load_dataset
    from PIL import Image
    for tag, name, n in SETS:
        n = min(n, int(os.environ.get("REAL_MAX", n)))   # 試しに少しだけ取り込むとき用
        d = f"{out}/{tag}"; os.makedirs(d, exist_ok=True); k = len(glob.glob(d + "/*.jpg")); t = time.time()
        if k >= n * 0.9: print(tag, "済み", k); continue
        try:
            ds = load_dataset(name, split="train", streaming=True); k = 0
            for it in ds:
                im = next((v for v in it.values() if isinstance(v, Image.Image)), None)
                if im is None: continue
                k += save(im, f"{d}/{k:05d}.jpg")
                if k >= n: break
            if k == 0: raise RuntimeError("画像の列が無い")
            print(tag, name, k, "枚", round(time.time() - t), "秒", flush=True)
        except Exception as e:   # 表の形で読めないデータセットは、置いてある画像ファイルを直接取りに行く
            try:
                import io
                from huggingface_hub import hf_hub_download, list_repo_files
                k = 0; fl = sorted(x for x in list_repo_files(name, repo_type="dataset") if x.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".pdf"))); fl = fl[::max(1, len(fl) // (n * 2))]
                for fn in fl:
                    f_ = hf_hub_download(name, fn, repo_type="dataset")
                    if fn.lower().endswith(".pdf"):   # PDF は先頭の 2 ページを画像にする(pymupdf)
                        import fitz
                        for pg in list(fitz.open(f_))[:2]: px = pg.get_pixmap(dpi=130, colorspace=fitz.csGRAY); k += save(Image.frombytes("L", (px.width, px.height), px.samples), f"{d}/{k:05d}.jpg")
                    else: k += save(Image.open(f_), f"{d}/{k:05d}.jpg")
                    if k >= n: break
                print(tag, name, k, "枚(画像ファイルを直接)", round(time.time() - t), "秒", flush=True)
            except Exception as e2: print(tag, name, "取り込めず:", repr(e)[:200], "/", repr(e2)[:200], flush=True)
import detsynth as D
k0 = int(os.environ.get("SYNTH_FROM", 0)); d = f"{out}/synth"; os.makedirs(d, exist_ok=True); rng = np.random.default_rng(777 + k0); k = k0; t = time.time()   # SYNTH_FROM: 何枚目から作るか(並べて動かすとき用。乱数の種も変わる)
while k < NS and "synth" in STAGES:
    W, H = [(1000, 1414), (1414, 1000), (900, 1280), (1240, 1754)][int(rng.integers(4))]; a, Q, I = D.page_sample(rng, W=W, H=H)
    if len(Q) >= 8: cv2.imwrite(f"{d}/{k:05d}.jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))]); k += 1
print("合成ページ", k0, "〜", k, "枚目", round(time.time() - t), "秒", flush=True)
if "det" not in STAGES: sys.exit()
from ocr_pipe import LineDet
det = LineDet("models/d4/det.onnx", threads=int(os.environ.get("DET_THREADS", 8))); B = {}; t = time.time(); fs = sorted(glob.glob(f"{out}/*/*.jpg"))
for i, f in enumerate(fs):
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE); Q = det(g)
    if len(Q) >= 3: B[os.path.relpath(f, out)] = Q.astype(np.float32)
    if i % 500 == 0: print("検出", i, "/", len(fs), round(time.time() - t), "秒", flush=True)
pickle.dump(B, open(f"{out}/boxes.pkl", "wb")); n = {}
for k_, q in B.items(): n[k_.split(os.sep)[0]] = n.get(k_.split(os.sep)[0], 0) + len(q)
print("ページ", len(B), "行", sum(n.values()), n)
