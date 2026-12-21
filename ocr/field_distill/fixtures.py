"""Reproducible held-out synthetic documents. Does not import the distortion trainer or its generator."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from field_audit.corpus import DEFAULT_DOCS, KINDS, LAYOUTS, generate, page, symbol_pair, value
from field_audit.synth import fonts

from .sources import digest, dump, read_json

# Preassigned before any reader comparison. No page goes to both readers and risk fitting.
RISK_SEED = 3722841
ORDERS = {
    "drill": ("idaan", "aaind", "daain", "anadi"),
    "exam": ("dnaai", "aiand", "niada", "naida", "adani", "iadna", "nadia", "aidan"),
    "symbols": ("iinda", "diani", "ianid", "niiad"),
    "formatdev": ("aiadi", "iiaad", "daiai", "adiai"),
    "formatcheck": ("aiida", "aiiad", "idaai", "diiaa"),
    "shapedev": ("idanai", "diniai", "iaiand", "niadia"),
    "punctdev": ("idanid", "iaidan", "niadai", "diaina"),
    "punct": ("naidia", "adinai", "iandin", "ininad"),
}
SEEDS = {"drill": 5017719, "exam": 9501612, "symbols": 1934148, "formatdev": 2031909, "formatcheck": 4971017}
DOCS = {"drill": 40, "exam": 200, "symbols": 64, "formatdev": 32, "formatcheck": 80}
SEEDS["shapedev"] = 2859604
DOCS["shapedev"] = 32
SEEDS.update(punctdev=4120099, punct=8517713)
DOCS.update(punctdev=16, punct=32)
MODES = ("clean", "fax", "reprint", "phone", "carbon")


def template(name, i):
    ix = i % len(ORDERS[name])
    serial = 33 + sum(len(ORDERS[k]) for k in list(ORDERS)[: list(ORDERS).index(name)]) + ix
    return dict(
        name=f"T{serial:02}",
        columns=[KINDS[c] for c in ORDERS[name][ix]],
        rows=8 + serial % 4,
        pitch=48 + serial * 11 % 18,
        margin=27 + serial * 5 % 47,
        grid=ix % 3,
        ix=ix,
    )


def recompress(a, q):
    ok, buf = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    if not ok:
        raise ValueError("Encoding failed")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def variants(clean, fax, seed):
    """Independent stress processes. Preserve geometry and signed amount glyphs in the *source*."""
    yield "clean", clean
    yield "fax", fax
    rng = np.random.default_rng(seed)
    h, w = clean.shape
    y, x = np.ogrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    # Binary fax reproduced on a grey surface, then scanned again at a nonintegral scale.
    f = rng.uniform(0.68, 0.97)
    copy = cv2.resize(fax, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    copy = cv2.resize(copy, (w, h), interpolation=cv2.INTER_LINEAR)
    copy = cv2.convertScaleAbs(copy, alpha=rng.uniform(0.72, 0.93), beta=rng.uniform(6, 15))
    yield "reprint", recompress(copy, rng.integers(35, 78))
    # Oblique soft shadow across the sheet. Circular vignetting and JPEG are independent of training.
    level = rng.uniform(0.22, 0.47)
    dist = x + rng.uniform(-0.9, 0.9) * y - rng.uniform(-0.75, 0.75)
    ramp = np.exp(-(dist**2) / rng.uniform(0.025, 0.35))
    light = 0.98 - level * ramp - rng.uniform(0.02, 0.095) * (x * x + y * y)
    img = cv2.GaussianBlur(clean, (7, 7), rng.uniform(0.56, 1.14))
    img = img * light + rng.normal(0, rng.uniform(1.0, 5.0), clean.shape)
    yield "phone", recompress(img.clip(0, 255).astype(np.uint8), rng.integers(32, 74))
    # Low contrast carbon copy, displaced faint duplicate, paper shade and vertical wearing bands.
    n = rng.integers(6, 20)
    wear = np.interp(x, np.linspace(-1, 1, n), rng.uniform(0.45, 1.0, n))
    strength = rng.uniform(0.42, 0.88) * wear
    shadow = np.roll(255 - clean, (1, 2), axis=(0, 1))
    ink = (255 - clean) * strength + shadow * rng.uniform(0.04, 0.17)
    v = rng.uniform(212, 239) + 9.0 * y + 4.0 * x - cv2.GaussianBlur(ink, (3, 3), 0.62)
    v += rng.normal(0, rng.uniform(1.4, 5.1), clean.shape)
    yield "carbon", v.clip(0, 255).astype(np.uint8)


def atypical(rng, kind, n):
    """Changed conventions stress a reader that may have learned the regularity of the printed forms."""
    if kind == "amount":
        integral = rng.randrange(10 ** rng.randint(3, 9))
        amount = f"{integral:,}" if rng.random() < 0.68 else str(integral)
        if rng.random() < 0.77:
            amount += "." + "".join(rng.choices("0123456789", k=rng.choice((1, 2, 3))))
        if rng.random() < 0.63:
            amount = amount.translate(str.maketrans(",.", ".,"))
        return rng.choice(("+", "-", "", "", "")) + amount
    if kind == "id":
        start = "".join(rng.choices("ABCDEFIJKL01234", k=rng.randint(2, 4)))
        end = "".join(rng.choices("0123456789ABCI", k=rng.randint(4, 7)))
        pos = rng.randint(0, len(end))
        return start + rng.choice(("", "/", "-")) + end[:pos] + rng.choice(("O", "0")) + end[pos:]
    if kind == "date":
        sep = rng.choice(("/", "-", "."))
        return sep.join((f"{rng.randint(1, 28):02}", f"{rng.randint(1, 12):02}", str(rng.randint(1980, 2049))))
    return value(rng, kind, n)


def punctuation_pair(split, paths, idx, col, row, second, px):
    """Same context, typeface and position, including known punctuation at any position."""
    text, face, size, group = symbol_pair(split, paths, idx, col, row, second, px)
    if group == "known":
        other = symbol_pair(split, paths, idx, col, row - 1, second, px)[0]
        positions = [i for i, (a, b) in enumerate(zip(text, other, strict=True)) if a != b]
        if len(positions) != 1:
            raise ValueError("Unmatched punctuation controls")
        pos = positions[0]
        mark = ".,/-+:"[(idx + row // 2 + col * 3) % 6]
        text = text[:pos] + mark + text[pos + 1 :]
    return text, face, size, group


def generate_set(out, name):
    cv2.setNumThreads(1)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a fresh folder: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if name == "risk":
        generate(out, "risk", DEFAULT_DOCS["risk"], series_seed=RISK_SEED)
        return
    paths = fonts()
    ids = [s for part in (LAYOUTS, ORDERS) for entries in part.values() for s in entries]
    if any(ids.count(k) != 1 for orders in ORDERS.values() for k in orders):
        raise ValueError("Reused column order")
    docs, answers = [], {}
    for i in range(DOCS[name]):
        seed = SEEDS[name] * 10000 + i
        tpl = template(name, i)
        split = {"symbols": "unseen", "shapedev": "markdev", "punct": "unseen", "punctdev": "markdev"}.get(
            name, "tune"
        )
        rot = i % 11 == 3
        ((_, clean, fields, gt, _, rotation), (_, fax, *_)) = page(
            split,
            i + (8000 if name.startswith("punct") else 5000),
            paths,
            layout=tpl,
            seed=seed,
            rotated=rot,
            value_fn=atypical if name.startswith("format") else value,
            control_fn=punctuation_pair if name.startswith("punct") else symbol_pair,
        )
        cases = (
            (("clean", clean), ("fax", fax))
            if name.startswith("format")
            else variants(clean, fax, seed + 87113)
        )
        for mode, img in cases:
            key = f"{name}-{i:04}-{mode}"
            path = out / f"{key}.png"
            data = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
            path.write_bytes(data)
            docs.append(
                dict(
                    id=key,
                    file=path.name,
                    sha256=hashlib.sha256(data).hexdigest(),
                    pages=[
                        dict(
                            number=1, width=img.shape[1], height=img.shape[0], rotation=rotation, fields=fields
                        )
                    ],
                )
            )
            answers[key] = dict(fields=gt, template=tpl["name"], version=mode, pair=f"{name}-{i:04}")
    docs.sort(key=lambda o: o["id"])
    dump(out / "manifest.json", dict(documents=docs))
    dump(out / "truth.json", answers)
    print(name, len(docs), "pages", sum(len(t["fields"]) for t in answers.values()), "fields", flush=True)


def inventory(roots):
    seen, series = set(), {}
    for root in roots:
        docs = read_json(root / "manifest.json")["documents"]
        hashes = {d["sha256"] for d in docs}
        if len(hashes) != len(docs) or hashes.intersection(seen):
            raise ValueError(f"Duplicate inputs at {root}")
        seen.update(hashes)
        if any(digest(root / d["file"]) != d["sha256"] for d in docs):
            raise ValueError(f"Changed input at {root}")
        key = root.name if root.name not in series else f"{root.name}_fit"
        if key in series:
            raise ValueError("Ambiguous fixture source")
        series[key] = dict(
            pages=len(docs), manifest=digest(root / "manifest.json"), truth=digest(root / "truth.json")
        )
    return series


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("name", choices=["risk", *ORDERS])
    args = cli.parse_args()
    generate_set(args.root / args.name, args.name)
