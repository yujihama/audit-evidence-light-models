"""未ラベルの実物ページ(検証データは含まない)に、教師役の PP-OCRv5(server 版、GPU)で行の位置と文字を付ける。蒸留の入力にだけ使う。
usage: python teach_pp.py PART NPARTS   → /content/teach/NAME.PART.json = {ファイル名: {wh, boxes, txts, scores}}
  /content/pool/NAME.tar が届くのを待って順に処理する(届いたかどうかは大きさで判断)。途中で止まっても、できた分は飛ばして再開する。"""
import glob, json, os, sys, tarfile, time
import numpy as np, cv2, onnxruntime as ort
try: ort.preload_dlls()
except Exception as e: print("preload", e)
from rapidocr import RapidOCR
from rapidocr.utils.typings import LangRec, OCRVersion, ModelType
SIZE = {"u_invjp": 33269760, "u_jdoc": 182845440, "u_ir": 113551360, "u_kat": 16097280, "u_tern": 67481600, "u_nwpo": 4884480, "u_pol": 52705280, "u_ptinv": 28272640, "u_cuad": 59699200, "u_sroie": 99194880, "u_cord": 111288320, "u_rvl": 120791040, "u_dln": 338688000}
part, n = int(sys.argv[1]), int(sys.argv[2]); os.makedirs("/content/teach", exist_ok=True)
eng = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False, "Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": ModelType.SERVER, "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.lang_type": LangRec.CH, "Rec.model_type": ModelType.SERVER, "EngineConfig.onnxruntime.use_cuda": True})
for name, size in SIZE.items():
    out = f"/content/teach/{name}.{part}.json"
    if os.path.exists(out): continue
    tar = f"/content/pool/{name}.tar"; d = f"/content/pool/x_{name}"
    while not (os.path.exists(tar) and os.path.getsize(tar) == size): time.sleep(20)
    if part == 0 and not os.path.exists(d + "/.ok"): time.sleep(5); tarfile.open(tar).extractall(d); open(d + "/.ok", "w").write("1")
    while not os.path.exists(d + "/.ok"): time.sleep(10)
    fs = sorted(f for f in glob.glob(d + "/**/*", recursive=True) if f.lower().endswith((".jpg", ".jpeg", ".png"))); res = {}; t0 = time.time()
    for i, f in enumerate(fs):
        if i % n != part: continue
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is None: continue
        try: r = eng(img, use_cls=False)
        except Exception as e: print("ERR", f, e, flush=True); continue
        res[os.path.basename(f)] = {"wh": [img.shape[1], img.shape[0]], "boxes": [] if r.boxes is None else np.asarray(r.boxes).round(1).tolist(), "txts": [] if r.txts is None else list(r.txts), "scores": [] if r.scores is None else [round(float(s), 3) for s in r.scores]}
        if len(res) % 100 == 0: print(name, part, len(res), "/", len(fs) // n, round(time.time() - t0), "s", flush=True)
    json.dump(res, open(out + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(out + ".tmp", out); print("POOLDONE", name, part, len(res), "pages", round(time.time() - t0), "s", "lines", sum(len(v["txts"]) for v in res.values()), flush=True)
print("TEACHDONE", part, flush=True)
