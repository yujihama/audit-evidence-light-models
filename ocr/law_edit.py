"""字を正確に描いた元のページ(src/pNNNN.png)の見た目だけを、FLUX.2 klein の画像編集で読みにくく変える。字は変えさせない。途中で止めても、できた分は飛ばして再開する。
usage: python edit_batch.py SRC_DIR OUT_DIR   → OUT_DIR/pNNNN_STYLE.png(1 ページにつき 2 通りの見た目)"""
import sys, os, glob, time, torch
from PIL import Image
from diffusers import Flux2KleinPipeline
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
KEEP = " Keep every character, number and table line exactly as it is; do not add, remove or change any text."
STYLES = [("fax", "Make this document look like it was received by fax: coarse black-and-white, halftone dots, horizontal streak noise."), ("crumple", "Make this document look like a crumpled, folded sheet of paper with coffee stains, scanned."), ("photo", "Make this look like a smartphone photo of this paper document lying on a desk, taken at a slight angle with a shadow across it."), ("copy", "Make this document look like a photocopy of a photocopy: broken and thickened strokes, black specks and streaks."), ("stamp", "Add several red round Japanese seal stamps and a red date stamp overlapping the text of this document."), ("thermal", "Make this document look like old faded thermal paper: the print is pale grey and partly vanishing in places."), ("marker", "Add yellow highlighter strokes and a few blue pen scribbles and circles over parts of the text of this document."), ("blur", "Make this document look like an out-of-focus, slightly motion-blurred photo of the page."), ("lowres", "Make this document look like a very low-resolution scan with heavy JPEG compression artifacts."), ("wet", "Make this document look water-damaged: wrinkled paper, ink bleeding and smudged in places."), ("dark", "Make this look like a photo of this document taken in dim light with uneven lighting and sensor noise."), ("punch", "Make this document look like a scanned page from a binder: punch holes, a dark shadow along one edge, slightly skewed.")]
pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda"); files = sorted(glob.glob(f"{src}/p*.png")); t0 = time.time(); n = 0
for i, f in enumerate(files):
    b = os.path.basename(f)[:-4]; im = None
    for j in (i % len(STYLES), (i * 5 + 3) % len(STYLES)):
        name, p = STYLES[j]; o = f"{out}/{b}_{name}.png"
        if os.path.exists(o): continue
        im = im or Image.open(f).convert("RGB"); pipe(prompt=p + KEEP, image=im, height=1344, width=960, num_inference_steps=4, guidance_scale=1.0, generator=torch.Generator("cpu").manual_seed(i)).images[0].save(o); n += 1
    if i % 10 == 0: print(i, len(files), n, "枚", round(time.time() - t0), "秒", flush=True)
print("EDITBATCH DONE", n, flush=True)
