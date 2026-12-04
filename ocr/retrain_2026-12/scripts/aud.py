"""見本のページを、簡易アプリと同じ組み立てで読み、読み・枠・要確認・押印を書き出す。usage: python aud.py WT PROFILE OUT.json [pool WORKERS] [FILES…]"""
import sys, os, json, glob
wt, prof, out = sys.argv[1:4]; rest = sys.argv[4:]; pool = int(rest[1]) if rest[:1] == ["pool"] else 0; files = rest[2:] if pool else rest
sys.path.insert(0, wt + "/ocr"); os.chdir(wt + "/ocr")
if __name__ == "__main__":
    import numpy as np, cv2
    files = files or sorted(glob.glob("demo_samples/*.jpg")) + sorted(glob.glob("demo_samples/*.png")); R = {}
    def pack(lines, info): return {"lines": [(o["text"], [[round(float(x), 1) for x in q] for q in o["box"]], bool(o.get("check")), round(float(o["conf"]), 4)) for o in lines], "side": bool(info.get("side")), "up": bool(info.get("up")), "seals": [([round(float(x), 1) for x in np.asarray(s["box"]).ravel()], round(float(s["score"]), 4), bool(s.get("sure"))) for s in info.get("seals", [])]}
    if pool:
        import page_pool as PP
        with PP.PagePool(pool, prof, seal=True) as p:
            for f, r in zip(files, p.map([os.path.abspath(f) for f in files])): R[os.path.basename(f)] = pack(r["lines"], r["info"])
    else:
        import pin
        from checks import OcrPlus, SealPlus
        ocr = OcrPlus("models/g3f_sp/line_body.onnx", "models/d4/det.onnx", "models/c2/check.onnx", threads=4, second="models/g1_sp/line_body.onnx", route=("models/v3/ver.onnx", "models/h1_sp/line_body.onnx"), read_threads=2, batch_par=True, route_skip=0.99, profile=prof)
        seal = SealPlus("models/s1v4/s1.onnx", "models/s1v4/s2.onnx", ["models/s3d/s3.onnx", "models/s3f/s3.onnx"], threads=4, profile=prof)
        print("使うモデル:", getattr(ocr, "models", "(引数のまま)"), "倍率", getattr(ocr, "up", 1.0))
        for f in files: info = {}; lines = ocr(cv2.imread(f), info, seal=seal); R[os.path.basename(f)] = pack(lines, info)
    out = out if os.path.isabs(out) else os.path.join(os.path.dirname(os.path.abspath(__file__)), out); json.dump(R, open(out, "w", encoding="utf-8"), ensure_ascii=False); print(out, {k: (len(v["lines"]), len(v["seals"])) for k, v in R.items()})
