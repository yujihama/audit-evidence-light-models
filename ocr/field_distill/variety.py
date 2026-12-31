"""Optional additional streams of native-size prints with varied conventions."""

from field_audit.synth import make_text


def amount(rng):
    digits = str(rng.randrange(10 ** rng.randint(3, 10)))
    thousands, decimal = rng.choice(((".", ","), (",", "."), ("", ","), (".", ","), ("", ".")))
    section = rng.choice((2, 3, 3, 3, 3))
    parts = []
    while len(digits) > 3:
        n = section if parts else 3
        digits, suffix = digits[:-n], digits[-n:]
        parts.append(suffix)
    parts.append(digits)
    result = thousands.join(reversed(parts))
    n = rng.choice((0, 0, 1, 2, 2, 2, 3, 3, 4))
    if n:
        result += decimal + "".join(rng.choices("0123456789", k=n))
    return rng.choice(("-", "+", "", "", "")) + result


def serial(rng):
    chunks = []
    for _ in range(rng.randint(1, 3)):
        alphabet = rng.choice(
            (
                "0123456789",
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                "I1O0B8S5EFCGJZ2",
            )
        )
        chunks.append("".join(rng.choices(alphabet, k=rng.randint(2, 5))))
    token = rng.choice(("", "-", ".", "/")).join(chunks)
    pos = rng.randrange(len(token))
    return token[:pos] + rng.choice("0O0O1I") + token[pos + 1 :]


def diverse(rng, kind, *, weight):
    if rng.random() >= weight:
        return make_text(rng, kind)
    if kind == "amount":
        return amount(rng)
    if kind in ("code", "id"):
        return serial(rng)
    if kind == "date":
        sep = rng.choice((".", "/", "-"))
        parts = [f"{rng.randrange(1, 30):02}", f"{rng.randrange(1, 13):02}", str(rng.randrange(1975, 2065))]
        rng.shuffle(parts)
        return sep.join(parts)
    return make_text(rng, kind)


def minimal_pair(rng):
    """Keep the neighbours unchanged while swapping just one confusable glyph."""
    symbols = rng.choice(("0O",) * 6 + ("1I", "1I", "8B", "5S", "2Z", ",.", ",.", ",."))
    if symbols == ",.":
        left = rng.choice(("", "", "+", "-")) + str(rng.randint(1, 9999999))
        right = "".join(rng.choices("0123456789", k=rng.choice((1, 2, 2, 3, 3, 4))))
    else:
        prefix = rng.choice(("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))
        suffix = rng.choice(("0123456789", "0123456789", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        serial = (
            "".join(rng.choices(prefix, k=rng.randint(1, 5)))
            + rng.choice(("", "", "-", "/"))
            + "".join(rng.choices(suffix, k=rng.randint(3, 10)))
        )
        pos = rng.randrange(len(serial) + 1)
        left, right = serial[:pos], serial[pos:]
    return [left + ch + right for ch in symbols]


def balanced(rng, noise, paths, flag_erased=False, *, variety, fraction):
    """Draw two different labels in the same face at the same resolution and degradation setting."""
    from functools import partial

    import cv2

    from field_audit.corpus import render
    from field_audit.synth import print_pair

    from .degrade import lost_glyphs
    from .pair_data import image_pair

    if rng.random() >= fraction:
        return print_pair(rng, noise, paths, flag_erased, text_fn=partial(diverse, weight=variety))
    texts = minimal_pair(rng)
    face, size = rng.choice(paths), rng.randint(16, 35)
    left, top, seed = rng.randint(3, 9), rng.randint(3, 9), rng.getrandbits(48)
    damaged = rng.random() < 0.58
    views = []
    for text in texts:
        gray, boxes = render(text, face, size, 390, 60)
        gray = cv2.copyMakeBorder(gray, top, 6, left, 6, cv2.BORDER_CONSTANT, value=255)
        boxes = boxes + [left, top, left, top]
        if damaged:
            _, ink = image_pair(gray, None, seed, "native")
        else:
            ink = 255 - gray
        bad = bool(lost_glyphs(gray, ink, boxes)) if flag_erased else False
        views.append((ink, text, boxes[:, [0, 2]].mean(1), bad))
    # Pixel-identical observations of different values cannot supervise transcription.
    if views[0][0].shape == views[1][0].shape and not cv2.norm(views[0][0], views[1][0], cv2.NORM_INF):
        return [(ink, text, positions, True) for ink, text, positions, _ in views]
    return views
