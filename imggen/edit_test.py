"""字を自分で正確に描いたページを、画像編集モデル(FLUX.2 klein)に「見た目だけ」変えさせて、字が保たれるかを試す。 usage: python edit_test.py SRC.png OUT_DIR"""
import sys, os, time, torch
from PIL import Image
from diffusers import Flux2KleinPipeline
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); im = Image.open(src).convert("RGB")
pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16); pipe.enable_model_cpu_offload()
LOOKS = {"fax": "Make this document look like it was received by fax: coarse black-and-white, halftone dots, horizontal streak noise. Keep every character exactly as it is.", "crumple": "Make this document look like a crumpled, folded sheet of paper with coffee stains, scanned. Keep every character exactly as it is.", "photo": "Make this look like a smartphone photo of this paper document lying on a wooden desk, taken at an angle with a shadow across it and slight blur. Keep every character exactly as it is.", "copy": "Make this document look like a photocopy of a photocopy: broken and thickened strokes, black specks and streaks. Keep every character exactly as it is.", "stamp": "Add several red round Japanese seal stamps and a red date stamp overlapping the text of this document. Keep every character exactly as it is.", "hand": "Rewrite the values in the right column of this form as ballpoint-pen handwriting, keeping exactly the same characters. Keep the printed labels as they are."}
for name, p in LOOKS.items():
    t = time.time(); r = pipe(prompt=p, image=im, height=1344, width=960, num_inference_steps=4, guidance_scale=1.0, generator=torch.Generator("cpu").manual_seed(1)).images[0]; r.save(f"{out}/edit_{name}.png"); print(name, round(time.time() - t), "秒", flush=True)
print("EDITDONE", flush=True)
