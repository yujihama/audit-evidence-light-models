"""Verify uncertain printed glyphs against compact 8x8 ink-density references."""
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
    ink = (255 - image[top : top + h, left : left + w]).astype(np.int32)

    def grid(n):
        return np.arange(8) * n // 8, (np.arange(1, 9) * n + 7) // 8

    a, b = grid(w)
    c, d = grid(h)
    integral = np.zeros((h + 1, w + 1), dtype=np.int32)
    integral[1:, 1:] = ink.cumsum(0).cumsum(1)
    cols = integral[:, b] - integral[:, a]
    avg = (cols[d] - cols[c]) / ((d - c)[:, None] * (b - a))
    return w, h, avg.ravel()


def generate(font_dir):
    from PIL import Image, ImageDraw, ImageFont
    from fontTools.ttLib import TTFont

    chars = (REFERENCE.parent / "g4_clean_qat_int8/chars.txt").read_text(encoding="utf-8")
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
                    q = np.rint(ink / 17.0).astype(np.uint8)
                    out.write(ord(c).to_bytes(4, "little") + bytes([w, h]) + ((q[::2] << 4) | q[1::2]).tobytes())


@lru_cache(maxsize=1)
def references():
    refs = {}
    if not REFERENCE.is_file():
        return refs
    data = REFERENCE.read_bytes()
    for i in range(0, len(data), 38):
        c = chr(int.from_bytes(data[i : i + 4], "little"))
        q = np.frombuffer(data, np.uint8, 32, i + 6)
        v = np.stack([q >> 4, q & 15], 1).ravel().astype(np.float64)
        refs.setdefault(c, []).append((int(data[i + 4]), int(data[i + 5]), v))
    return refs


def similarity(c, sig):
    if sig is None:
        return -1.0
    entries = references().get(c)
    if not entries:
        return -1.0
    w, h, v = sig
    vv = float(v @ v)
    best = 0.0
    for rw, rh, ref in entries:
        aspect = min(w * rh, h * rw) / max(w * rh, h * rw, 1)
        denom = max(1.0, float(np.sqrt(vv * float(ref @ ref))))
        sc = float(v @ ref) / denom * (0.6 + 0.4 * aspect)
        if sc > best:
            best = sc
    return best


if __name__ == "__main__":
    import os

    generate(Path(os.environ["FONT_DIR"]))
