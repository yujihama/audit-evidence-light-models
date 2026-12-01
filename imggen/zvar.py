"""検証データのページの見た目を、手元の画像生成モデル(Z-Image-Turbo の「画像から画像」)で揺らす。レイアウトは保ち、紙や写りの質感だけを変える(検証専用。学習には使わない)。
  できた画像は、元と同じ番号で OUT_DIR/NNNN_STYLE.jpg に書く。途中で止めても、できた分は飛ばして再開する。
usage: python zvar.py MODEL_DIR PAGE_DIR OUT_DIR STRENGTH PAGES(コンマ区切りの番号、または @FILE.json の中の番号) [STYLES(コンマ区切り)]"""
import json, os, sys, time
import torch
from PIL import Image
from diffusers import ZImageImg2ImgPipeline
mid, src, out, strength, pages = sys.argv[1:6]; strength = float(strength); os.makedirs(out, exist_ok=True)
pages = sorted(int(k) for k in json.load(open(pages[1:], encoding="utf-8"))) if pages.startswith("@") else [int(v) for v in pages.split(",")]
STYLES = {"fax": "FAX で受信した日本語の業務書類。粗い白黒、網点、横すじのノイズ。", "copy": "コピーを何度も繰り返した日本語の業務書類。線が太ってかすれ、黒い点やすじが入っている。", "photo": "机の上に置いた日本語の業務書類をスマートフォンで真上から撮った写真。少し暗く、影と照明のむらがある。", "old": "古くなって黄ばんだ紙の日本語の業務書類のスキャン。しみ、折り目、薄れたインク。", "lowres": "解像度の低いスキャナで取り込み、JPEG で強く圧縮した日本語の業務書類。"}
use = sys.argv[6].split(",") if len(sys.argv) > 6 else list(STYLES)
pipe = ZImageImg2ImgPipeline.from_pretrained(mid, torch_dtype=torch.bfloat16); pipe.text_encoder.to("cuda")   # 文の読み取りは先に全部済ませ、その部品を GPU から降ろしてから絵を作る(16GB に両方は載らない)
with torch.no_grad(): EMB = {k: [e.to("cpu") for e in pipe.encode_prompt(STYLES[k], device="cuda", do_classifier_free_guidance=False)[0]] for k in use}
pipe.text_encoder.to("cpu"); pipe.text_encoder = None; torch.cuda.empty_cache(); pipe.transformer.to("cuda"); pipe.vae.to("cuda"); t0 = time.time(); n = 0
for k, i in enumerate(pages):
    st = use[k % len(use)]; o = f"{out}/{i:04d}.jpg"
    if os.path.exists(o): continue
    im = Image.open(f"{src}/{i:04d}.jpg").convert("RGB"); W, H = im.size; s = 1344 / max(W, H); w, h = int(W * s) // 16 * 16, int(H * s) // 16 * 16
    r = pipe(prompt=None, prompt_embeds=[e.to("cuda") for e in EMB[st]], image=im.resize((w, h), Image.LANCZOS), strength=strength, height=h, width=w, num_inference_steps=9, guidance_scale=0.0, generator=torch.Generator("cpu").manual_seed(i)).images[0]
    r.resize((W, H), Image.LANCZOS).save(o, quality=90); n += 1; print(i, st, round(time.time() - t0), "秒", flush=True)
print("ZVAR DONE", n, flush=True)
