"""公開の画像生成モデルで「指定した文字を書いた日本語の帳票」を作れるか試す。 usage: python t2i_test.py MODEL(zimage|klein|qwen) MODEL_PATH_OR_ID OUT_DIR
  同じ内容(架空の値)を、きれいな印刷・丁寧な手書き・走り書き・FAX の 4 通りの見た目で 1 枚ずつ作る。"""
import sys, time
import torch
kind, mid, out = sys.argv[1:4]; import os; os.makedirs(out, exist_ok=True)
ITEMS = "番号: N9333 / 日付: 2024.09.08 / 取引先: 橋沢北通商 / 担当者: 木村 太誠 / 承認者: 清水 織康 / 合計金額: ¥587,500 / 数量: 832 / 部署: 情報システム課 / 品名: ベアリング / 備考: 要対応"
LOOKS = {"print": "きれいに印刷された日本語の帳票を、まっすぐスキャンした白黒の画像", "hand": "印刷された枠の中に、ボールペンの丁寧な手書きで値を記入した日本語の帳票のスキャン画像", "messy": "印刷された枠の中に、急いで書いた崩れた手書き(走り書き)で値を記入した日本語の帳票のスキャン画像", "fax": "FAX で受信した日本語の帳票。解像度が粗く白黒二値で、網点と横筋のノイズがある"}
if kind == "zimage":
    from diffusers import ZImagePipeline
    pipe = ZImagePipeline.from_pretrained(mid, torch_dtype=torch.bfloat16); kw = dict(num_inference_steps=9, guidance_scale=0.0)
elif kind == "klein":
    from diffusers import Flux2KleinPipeline
    pipe = Flux2KleinPipeline.from_pretrained(mid, torch_dtype=torch.bfloat16); kw = dict(num_inference_steps=4, guidance_scale=1.0)
else:
    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained(mid, torch_dtype=torch.bfloat16); kw = dict(num_inference_steps=int(os.environ.get("STEPS", 28)), true_cfg_scale=4.0, negative_prompt=" ")
pipe.enable_model_cpu_offload()
for name, look in LOOKS.items():
    p = f"{look}。A4 縦 1 ページの書類で、題は「支払依頼書」。表の左の列に項目名、右の列に値が書かれている。次の項目名と値を、一字も変えずに正確に書く: {ITEMS}"
    t = time.time(); im = pipe(prompt=p, height=1344, width=960, generator=torch.Generator("cpu").manual_seed(1), **kw).images[0]; im.save(f"{out}/{kind}_{name}.png"); print(kind, name, round(time.time() - t), "秒", flush=True)
print("T2IDONE", flush=True)
