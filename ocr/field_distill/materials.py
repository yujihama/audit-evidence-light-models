"""Generate paper and toner references locally. No glyph or reading comes from the generator."""

import argparse
import gc
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from .sources import checked, digest, dump, pixels, read_json, risk_sources

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "klein.lock.json"
SIZE = (768, 448)
SEED = 6617397
MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
REV = "e7b7dc27f91deacad38e78976d1f2b499d76a294"

STYLES = {
    "toner": "A fourth generation xerox copy, irregular dark toner, powder specks, a gray band.",
    "fade": "Uneven faded grey printing on old thermal paper, localized heat damage, brown edges.",
    "shadow": "A smartphone photograph in poor light, large soft diagonal shadows and uneven exposure.",
    "fold": "A scanned creased sheet, folds and wrinkles catch the light, fibers visible.",
    "streak": "A low quality flatbed scanner, vertical grey streaks from the scanner and dirty lens.",
    "fax": "A low resolution fax printout, horizontal stripes, halftone noise and uneven ink.",
    "water": "Photocopy on slightly crumpled damp paper with soft tide marks and worn surface.",
    "glare": "Office fluorescent reflections and a camera shadow across matte pale photocopier paper.",
}
SUFFIX = (
    " Flat full frame close-up of this empty ledger paper. Preserve the blank cells. "
    "Paper fills the whole frame. No text, handwriting, letters, symbols, stamps, numbers or objects."
)


def check_local(model):
    spec = read_json(LOCK)
    if spec["repo"] != MODEL_ID or spec["revision"] != REV:
        raise ValueError("Wrong generator")
    # Refuse generation if a different tokenizer, model code or checkpoint was left in the folder.
    files = {
        p.relative_to(model).as_posix()
        for p in model.rglob("*")
        if p.is_file() and ".cache" not in p.relative_to(model).parts
    }
    if files != set(spec["sha256"]):
        raise ValueError(f"Wrong generator files: {files ^ set(spec['sha256'])}")
    for name, sha in spec["sha256"].items():
        checked(model / name, sha)


def background(folder, doc):
    a = pixels(folder, doc)
    for f in doc["pages"][0]["fields"]:
        x, y, r, b = f["box"]
        # Content is at least six pixels inside; preserve the ruled grid.
        a[y + 2 : b, x + 2 : r] = 255
    return Image.fromarray(a).resize(SIZE, Image.Resampling.LANCZOS).convert("RGB")


def job(i, sources):
    # Coprime stride over the training originals. No generated file can supply text.
    doc = sources[(i * 101 + 37) % len(sources)][0]
    style = tuple(STYLES)[i % len(STYLES)]
    return dict(
        source=doc["id"], original=doc["sha256"], style=style, seed=SEED + i, file=f"{i:03}-{style}.png"
    )


def preview(folder, rows, dest, scale=130):
    n = len(rows)
    cols = min(8, n)
    height = round(scale * SIZE[1] / SIZE[0])
    out = np.full((((n - 1) // cols + 1) * (height + 2), cols * (scale + 2), 3), 45, np.uint8)
    for k, row in enumerate(rows):
        x, y = (k % cols) * (scale + 2), (k // cols) * (height + 2)
        out[y : y + height, x : x + scale] = cv2.resize(
            cv2.imread(str(folder / row["file"])), (scale, height), interpolation=cv2.INTER_AREA
        )
    dest.write_bytes(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())


def generate(folder, model, out, count):
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
        os.environ[key] = "1"
    import diffusers
    import torch
    import transformers
    from diffusers import Flux2KleinPipeline

    if count not in range(8, 449, 8):
        raise ValueError("Use 1 to 56 groups of eight")
    sources = risk_sources(folder)
    check_local(model)
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(
        generator=MODEL_ID,
        revision=REV,
        lock=digest(LOCK),
        seed=SEED,
        size=list(SIZE),
        steps=4,
        guidance=1.0,
        prompts={k: v + SUFFIX for k, v in STYLES.items()},
        diffusers=diffusers.__version__,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        device=torch.cuda.get_device_name(0),
    )
    dump_path = out / "generation.json"
    rows = []
    if dump_path.exists():
        previous = read_json(dump_path)
        rows = previous.pop("rows")
        if spec != previous:
            raise ValueError("Different generator settings")
        for i, row in enumerate(rows):
            if {k: v for k, v in row.items() if k != "sha256"} != job(i, sources):
                raise ValueError("Wrong source record")
            checked(out / row["file"], row["sha256"])
        if len(rows) >= count:
            return
    opts = dict(local_files_only=True, use_safetensors=True, dtype=torch.bfloat16)
    print("Encoding material prompts locally", flush=True)
    with torch.inference_mode():
        # Cache eight short prompt embeddings. The two networks need not occupy VRAM together.
        language = Flux2KleinPipeline.from_pretrained(model, transformer=None, vae=None, **opts).to("cuda")
        emb = {
            k: language.encode_prompt(prompt=prompt, device="cuda", max_sequence_length=192)[0].cpu()
            for k, prompt in spec["prompts"].items()
        }
        del language
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        pipe = Flux2KleinPipeline.from_pretrained(model, text_encoder=None, tokenizer=None, **opts).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        t = time.perf_counter()
        for i in range(len(rows), count):
            item = job(i, sources)
            doc = next(d for d, _ in sources if d["id"] == item["source"])
            ref = background(folder, doc)
            im = pipe(
                prompt_embeds=emb[item["style"]].to("cuda"),
                image=ref,
                width=SIZE[0],
                height=SIZE[1],
                num_inference_steps=spec["steps"],
                guidance_scale=spec["guidance"],
                generator=torch.Generator("cpu").manual_seed(item["seed"]),
            ).images[0]
            info = PngImagePlugin.PngInfo()
            info.add_text("Source", f"Synthetic paper reference, {MODEL_ID} {REV}, seed {item['seed']}")
            path = out / item["file"]
            im.save(path, pnginfo=info)
            item["sha256"] = digest(path)
            rows.append(item)
            dump(out / "generation.tmp", dict(**spec, rows=rows))
            (out / "generation.tmp").replace(dump_path)
            if i == 0 or (i + 1) % 8 == 0:
                print(
                    f"{i + 1}/{count} {time.perf_counter() - t:.1f}s GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB",
                    flush=True,
                )
                preview(out, rows[-8:], out / "latest.jpg", 184)
    preview(out, rows, out / "overview.jpg")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("risk", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--count", type=int, default=128)
    args = cli.parse_args()
    generate(args.risk, args.model, args.out, args.count)
