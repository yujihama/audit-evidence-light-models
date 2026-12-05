"""振り分けの検討: ページの画像から作る指標(route_lib.img_feats)を、作ったページの種類ごと、または PDF のページのフォルダで測る。読み取りはしない。
usage: python route_imgfeat.py VARIANT…            → results_w/route/VARIANT.feat.json(検証データ C から作ったページ)
       python route_imgfeat.py --dir WORK          → WORK/route.feat.json(eval_pdf.py make で作ったページ)"""
import glob, json, os, sys, time
import numpy as np, cv2
from ocr_pipe import LineDet
from route_lib import box_feats, img_feats
det = LineDet("models/d4/det.onnx", 4, limit=1280, th=0.3)


def one(g): t = time.time(); Q = det(g); f = dict(box_feats(Q, g.shape[1], g.shape[0]), **img_feats(g, Q)); f["sec_feat"] = round(time.time() - t, 3); return f


if __name__ == "__main__":
    if sys.argv[1] == "--dir":
        work = sys.argv[2]; R = {os.path.basename(f)[:-4]: one(cv2.imread(f, cv2.IMREAD_GRAYSCALE)) for f in sorted(glob.glob(os.path.join(work, "pages", "*.png")))}
        json.dump(R, open(os.path.join(work, "route.feat.json"), "w", encoding="utf-8")); print("ページ", len(R), "指標の時間(平均)", round(float(np.mean([r["sec_feat"] for r in R.values()])), 3))
    else:
        import route_run as RR
        for v in sys.argv[1:]:
            R = {k: one(g) for k, g, _, _ in RR.pages(v)}; json.dump(R, open(os.path.join("results_w", "route", f"{v}.feat.json"), "w", encoding="utf-8")); print(v, "ページ", len(R), "指標の時間(平均)", round(float(np.mean([r["sec_feat"] for r in R.values()])), 3), flush=True)
