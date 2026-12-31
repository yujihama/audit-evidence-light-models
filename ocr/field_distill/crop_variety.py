"""Create a separate selector fitting set with diverse serials and grouping conventions.

Only the six training layouts and pre-existing training string generators are used.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from field_audit.bundle import LOCK
from field_audit.corpus import page, template
from field_audit.crop_reader import compact, VERSION_FEATURES
from field_audit.illumination import VERSION
from field_audit.image import MODEL
from field_audit.synth import fonts
from .crop_fit import readers
from .degrade import simulate, lost_glyphs, MODES
from .paper import load_bank
from .sources import checked, read_json, digest, dump, FONTS_SHA
from .variety import diverse, minimal_pair

HERE = Path(__file__).resolve().parent
SEED = 338103449
PAGES = 448


def check_source(meta):
    # Weights and observed readings may differ on a retraining run. The input
    # images, labels, generator, paper and allowed training layouts must not.
    source = read_json(HERE / "cropvar.lock.json")["source"]
    if (
        {k: v for k, v in meta.items() if k not in ("models", "observations")} != source
        or meta["seed"] != SEED
        or meta["fonts"] != FONTS_SHA
        or meta["paper"] != read_json(LOCK)["paper"]
        or meta["templates"] != [f"T{i:02d}" for i in range(6)]
    ):
        raise ValueError("Unexpected additional layouts or transcripts")


def alternative(rng, kind, row):
    if kind in ("id", "amount") and rng.randrange(5) == 0:
        for _ in range(32):
            text = rng.choice(minimal_pair(rng))
            if any(c.isalpha() for c in text) == (kind == "id"):
                return text
    return diverse(rng, kind, weight=1.0)


def build(root, threads):
    cv2.setNumThreads(1)
    spec = read_json(LOCK)
    reader = readers(root, threads, spec)
    bank = load_bank(HERE / "material_bank", spec["paper"])
    checked(MODEL / "fonts.json", FONTS_SHA)
    paths = fonts()
    folder = root / "fit" / "cropvar"
    folder.mkdir(parents=True)
    target = root / "cropfit"
    target.mkdir(exist_ok=True)
    out = target / "cropvar.jsonl"
    if out.exists():
        raise FileExistsError(out)
    count = erased = 0
    docs = []
    truth = {}
    with out.with_suffix(".part").open("w", encoding="utf-8", newline="\n") as stream:
        for i in range(PAGES):
            tpl = template("risk", i)
            version, gray, fields, ref, _, rotation = next(
                page("varied", i, paths, layout=tpl, seed=SEED + i, rotated=False, value_fn=alternative)
            )
            if version != "clean" or rotation:
                raise ValueError("Expected original training page")
            spec_page = dict(width=gray.shape[1], height=gray.shape[0], number=1, fields=fields)
            orig = hashlib.sha256(gray.tobytes()).hexdigest()
            k = i + SEED * 2
            mode = MODES[(i * 5) % len(MODES)]
            scan, signal = simulate(gray, mode, k, bank[(i * 53 + 7) % len(bank)])
            bad = {
                key
                for key, q in ref.items()
                if len(q["text"]) != len(q["glyphs"]) or lost_glyphs(gray, signal, q["glyphs"])
            }
            erased += len(bad)
            for style, image in (("original", gray), ("paper", scan)):
                name = f"cropvar-{i:04}-{style}"
                path = folder / (name + ".png")
                if not cv2.imwrite(str(path), image):
                    raise OSError(path)
                docs.append(dict(id=name, file=path.name, sha256=digest(path), pages=[spec_page]))
                truth[name] = dict(
                    fields=ref,
                    template=tpl["name"],
                    version=style,
                    view=mode,
                    rejected=sorted(bad) if style == "paper" else [],
                    original=orig,
                )
                obs = reader.read(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), spec_page)
                if {o["id"] for o in obs} != set(ref) or any("error" in o for o in obs):
                    raise ValueError("Unobserved training region")
                row = dict(id=name, fields={o["id"]: compact(o) for o in obs})
                stream.write(
                    json.dumps(row, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
                )
                count += len(obs)
            if (i + 1) % 32 == 0:
                print(i + 1, count, erased, flush=True)
    dump(folder / "manifest.json", dict(documents=docs))
    dump(folder / "truth.json", truth)
    out.with_suffix(".part").replace(out)
    meta = dict(
        split="cropvar",
        fields=count,
        models=reader.fingerprints,
        features=VERSION_FEATURES,
        preprocess=VERSION,
        manifest=digest(folder / "manifest.json"),
        truth=digest(folder / "truth.json"),
        observations=digest(out),
        paper=spec["paper"],
        seed=SEED,
        fonts=FONTS_SHA,
        templates=sorted({t["template"] for t in truth.values()}),
        erased=erased,
    )
    dump(out.with_suffix(".json"), meta)
    print("Prepared ledger", count, erased, digest(out.with_suffix(".json")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    build(a.root, a.threads)
