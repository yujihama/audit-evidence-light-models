"""教師の読みの確かさを上げるための2人目の読み手: PP-OCRv5 server が検出した箱を、PP-OCRv5 mobile の読み取りでも読む。
2つの読みが一致した行だけを「正解代わり」に使う(片方だけの読み誤りを落とす)。
usage: python teach_mobile.py   → /content/teach/NAME.P.m.json = {ファイル名: {"txts": [...], "scores": [...]}}(箱の並びは NAME.P.json と同じ)"""
import glob, json, os, time
import numpy as np, cv2, onnxruntime as ort
try: ort.preload_dlls()
except Exception as e: print("preload", e)
from rapidocr import RapidOCR
from rapidocr.utils.typings import LangRec, OCRVersion, ModelType
NAMES = ["u_invjp", "u_jdoc", "u_ir", "u_kat", "u_tern", "u_nwpo", "u_pol", "u_ptinv", "u_cuad", "u_sroie", "u_cord", "u_rvl", "u_dln"]
eng = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False, "Global.use_det": False, "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.lang_type": LangRec.CH, "Rec.model_type": ModelType.MOBILE, "EngineConfig.onnxruntime.use_cuda": True})
for name in NAMES:
    for part in (0, 1):
        src = f"/content/teach/{name}.{part}.json"; out = f"/content/teach/{name}.{part}.m.json"
        if os.path.exists(out): continue
        while not os.path.exists(src): time.sleep(30)
        time.sleep(3); tj = json.load(open(src, encoding="utf-8")); res = {}; t0 = time.time(); files = {os.path.basename(f): f for f in glob.glob(f"/content/pool/x_{name}/**/*", recursive=True)}
        for fn, v in tj.items():
            if not v["boxes"]: res[fn] = {"txts": [], "scores": []}; continue
            img = cv2.imread(files[fn], cv2.IMREAD_COLOR); crops = eng.crop_text_regions(img, np.array(v["boxes"], np.float32))
            try: r = eng.recognize_txt(crops); res[fn] = {"txts": list(r.txts), "scores": [round(float(s), 3) for s in r.scores]}
            except Exception as e: print("ERR", fn, e, flush=True); res[fn] = {"txts": [""] * len(crops), "scores": [0.0] * len(crops)}
        json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False); n = sum(len(v["txts"]) for v in res.values()); same = sum(a == b for fn, v in res.items() for a, b in zip(v["txts"], tj[fn]["txts"])); print("MDONE", name, part, len(res), "pages", round(time.time() - t0), "s 行", n, "server と一致", round(same / max(n, 1), 3), flush=True)
print("MOBILEDONE", flush=True)
