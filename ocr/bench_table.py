"""表の読み取りの速さ(待ち時間と CPU 時間)を測る。usage: python bench_table.py [ページ数]"""
import json, os, sys, time
import pin
import numpy as np, cv2
import table_pipe as TP
EV = os.environ.get("EV_DIR", r"C:\Users\nyham\evidence_gpu")
_p = lambda rel: rel if os.path.exists(rel) else os.path.join(EV, "ocr", rel)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 30; ori = json.load(open(_p("tablegt/orient.json"))); GT = json.load(open(_p("tablegt/gt2.json"), encoding="utf-8")); ids = [int(k) for k, v in sorted(GT.items(), key=lambda kv: int(kv[0])) if v["tables"]]; ids = ids[::max(len(ids) // n, 1)][:n]
tf = TP.TableFinder("models/t2/t2.onnx", threads=2, th_sep=0.45, q=0.75, th_reg=0.7, min_mean=0.75, lines=True); ims = [(cv2.imread(_p(f"cpages/{i:04d}.jpg"), cv2.IMREAD_GRAYSCALE), ori[str(i)]) for i in ids]
tf.oriented(ims[0][0], *ims[0][1]); tf.t = 0.0; parts = {"傾き": 0.0}; sk = tf.skew
def skew(g): t = time.perf_counter(); a = sk(g); parts["傾き"] += time.perf_counter() - t; return a
tf.skew = skew; w0, c0 = time.perf_counter(), time.process_time()
for im, (side, up) in ims: tf.oriented(im, side, up)
w, c = time.perf_counter() - w0, time.process_time() - c0
print(f"{len(ims)} ページ: 1 ページ {1000 * w / len(ims):.0f} ms(待ち時間)、CPU {1000 * c / len(ims):.0f} ms。うち傾きの推定 {1000 * parts['傾き'] / len(ims):.0f} ms、モデル {1000 * tf.t / len(ims):.0f} ms")
