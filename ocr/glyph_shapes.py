"""Verify uncertain printed glyphs against compact ink-density references."""
from functools import lru_cache
from pathlib import Path
import numpy as np

REFERENCE = Path(__file__).resolve().parent / "models" / "glyph_shapes.bin"


def signature(image):
    y, x = np.nonzero(image < 180)
    if not len(x):
        return None
    left, top = int(x.min()), int(y.min())
    w, h = int(x.max()) - left + 1, int(y.max()) - top + 1
    if w < 3 or h < 3:
        return None
    ink = 255 - image[top:top+h, left:left+w]
    # Box sampling with integer bounds, including fractional cells at both edges.
    def grid(n):
        return np.arange(8)*n//8, (np.arange(1, 9)*n+7)//8
    a, b = grid(w)
    c, d = grid(h)
    integral = np.zeros((h+1, w+1), dtype=np.int32)
    integral[1:, 1:] = ink.cumsum(0).cumsum(1)
    cols = integral[:, b] - integral[:, a]
    avg = (cols[d] - cols[c]) / ((d-c)[:, None]*(b-a))
    return w, h, avg.ravel()


def generate(font_dir):
    from PIL import Image, ImageDraw, ImageFont
    from fontTools.ttLib import TTFont
    chars = (REFERENCE.parent / "g4_clean_qat_int8/chars.txt").read_text(encoding="utf8")
    fonts = []
    for name in ("NotoSansJP_wght", "BIZUDMincho-Regular"):
        path = font_dir / (name + ".ttf")
        with TTFont(path) as face:
            fonts.append((ImageFont.truetype(str(path), 25), face.getBestCmap()))
    with REFERENCE.open("wb") as out:
        for c in sorted(set(chars)):
            if c.isascii() or c.isspace() or "０" <= c <= "９" or c == "□":
                continue
            for font, cmap in fonts:
                if ord(c) not in cmap:
                    continue
                im = Image.new("L", (48, 48), 255)
                ImageDraw.Draw(im).text((24, 24), c, font=font, anchor="mm", fill=0)
                sig = signature(np.asarray(im))
                if sig is not None:
                    w, h, ink = sig
                    q = np.rint(ink / 17).astype(np.uint8)
                    out.write(ord(c).to_bytes(4, "little") + bytes([w, h]) +
                              ((q[::2] << 4) | q[1::2]).tobytes())


@lru_cache(maxsize=1)
def references():
    refs = {}
    if not REFERENCE.is_file():
        return refs
    data = REFERENCE.read_bytes()
    for i in range(0, len(data), 38):
        c = chr(int.from_bytes(data[i:i+4], "little"))
        q = np.frombuffer(data, np.uint8, 32, i+6)
        v = np.stack([q >> 4, q & 15], 1).ravel().astype(float)
        refs.setdefault(c, []).append((data[i+4], data[i+5], v))
    return refs


def similarity(c, sig):
    w, h, v = sig
    def compare(rw, rh, ref):
        aspect = min(w*rh, h*rw)/max(w*rh, h*rw)
        return (v @ ref) / max(1., np.sqrt((v @ v)*(ref @ ref))) * (0.6 + 0.4*aspect)
    return max((compare(*r) for r in references().get(c, ())), default=0.)


def candidates(text, probs, crop):
    if len(text) < 4 or len(probs) != len(text) or any(c.isascii() or c.isspace() for c in text):
        return
    if min(probs[1:-1]) >= .9995:
        return
    ink = (crop < 180).any(axis=0)
    xs = np.flatnonzero(ink)
    if not len(xs):
        return
    start = int(xs[0])
    width = int(xs[-1]) + 1 - start
    n = len(text)
    if not 16*n <= width <= 34*n:
        return
    def boundary(x):
        return next((x+d for d in (0, -1, 1, -2, 2, -3, 3) if not ink[x+d]), None)

    for i in range(1, n-1):
        if probs[i] >= .9995 or min(probs[i-1], probs[i+1]) < .45:
            continue
        l, r = [start + (width*k+n//2)//n for k in (i, i+1)]
        a, b = boundary(l), boundary(r)
        if a is not None and b is not None:
            if text[i] in references():
                sig = signature(crop[:, a:b])
                if sig is not None:
                    yield i, sig


def verify(text, probs, crop):
    chars = list(text)
    for i, sig in candidates(text, probs, crop):
        sim = similarity(text[i], sig)
        limit = .70 if probs[i] >= .98 else .80 if probs[i] >= .50 else .87
        if sim < limit:
            # Check common graphic symbols only after rejecting the prediction.
            ranked = sorted((similarity(c, sig), c) for c in "△▲●○◎◆☆★×→")
            score, symbol = ranked[-1]
            chars[i] = symbol if score >= .92 and score - ranked[-2][0] >= .06 else "□"
    return "".join(chars)


if __name__ == "__main__":
    import os
    generate(Path(os.environ["FONT_DIR"]))
