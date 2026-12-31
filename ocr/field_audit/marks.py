"""Glyph exposure sets. Held-out symbols may never be rendered as training negatives."""

from functools import lru_cache

# Only characters present in the verified collection of thirty font files.
TRAIN_MARKS = (
    "@#&?*=<>[]{}!$~\"';^_" + chr(96) + "|¨ª¯°±²³¶¹¼¾÷”…"
    "abcdefghijklmnopqrstuvwxyzÁÄÅÆÈÊÌÏÐÑÖØÜÝÞßàáâãäåæçèéêëìíîïðñòóôõöùúûüýþÿŒœ"
)
DEV_MARKS = "¥§´µ½×“Çø¸ºÀ"
# Never used by the training sampler or for choosing cutoffs.
NOVEL = "¡¢£¤¦©«¬®·»¿‘’„‹›"
UNSEEN = "–—†‡•′⁄€∂√∫ƒ∑∩≈≡"


def extra_pool(paths):
    """Collect further negatives, excluding all reserved characters and cmap aliases."""
    import unicodedata
    from collections import defaultdict

    from fontTools.ttLib import TTFont

    from .image import CHARS

    held = CHARS + TRAIN_MARKS + DEV_MARKS + NOVEL + UNSEEN
    pool = defaultdict(list)
    for path in paths:
        with TTFont(path, lazy=True) as font:
            table = font.getBestCmap()
            reserved = {table.get(ord(c)) for c in held}
            for n, glyph in table.items():
                if n < 33 or n >= 0x2800 or 0x0590 <= n < 0x1E00 or glyph in reserved:
                    continue
                c = chr(n)
                if (
                    unicodedata.category(c)[0] in "PSLN"
                    and c == unicodedata.normalize("NFKC", c)
                    and c not in held
                ):
                    pool[c].append(path)
    return {c: pool[c] for c in sorted(pool) if len(pool[c]) >= 10}


@lru_cache(maxsize=64)
def support(path):
    from fontTools.ttLib import TTFont

    with TTFont(path, lazy=True) as font:
        return frozenset(font.getBestCmap())


def verify_sets(paths):
    from .image import CHARS

    sets = (CHARS, TRAIN_MARKS, DEV_MARKS, NOVEL, UNSEEN)
    if len(set("".join(sets))) != sum(map(len, sets)):
        raise ValueError("Overlapping training, dev or held-out symbols")
    if any(not set(map(ord, TRAIN_MARKS + DEV_MARKS + NOVEL)) <= support(path) for path in paths):
        raise ValueError("A font lacks required symbols")
    if any(sum(ord(c) in support(path) for path in paths) < 20 for c in UNSEEN):
        raise ValueError("Insufficient coverage of reserved symbols")
