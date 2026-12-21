"""Verify the additional print-only training faces and keep the diagnostic typeface separate.

Only the explicit --download command contacts the pinned public Google Fonts mirror.
"""

import argparse
import hashlib
import urllib.parse
import urllib.request
from pathlib import Path
from fontTools.ttLib import TTFont
from .sources import checked, read_json

LOCK = Path(__file__).with_name("styles.lock.json")
PIN = "f0a30e286910f7936824aff18a5e142fc3e329e5842fa2b30055f6ee3530741e"
HELD = "yomogi"


def get(path, sha, ref, download):
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = (
            f"https://raw.githubusercontent.com/google/fonts/{ref}/ofl/{path.parent.name}/"
            + urllib.parse.quote(path.name)
        )
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Remote source differs from the reviewed file")
        with path.open("xb") as f:
            f.write(data)
    return checked(path, sha)


def verify(folder, diagnostic=False, download=False):
    spec = read_json(checked(LOCK, PIN))
    files = {}
    for family, entry in spec["faces"].items():
        if (entry["usage"] == "diagnostic") != diagnostic:
            continue
        if (family == HELD) != diagnostic or entry["license"] != "OFL-1.1":
            raise ValueError("Incorrect typeface assignment")
        directory = folder / family
        lic = get(directory / "OFL.txt", entry["ofl"], spec["ref"], download)
        name = entry["font"]
        path = get(directory / name, entry["sha256"], spec["ref"], download)
        with TTFont(path, lazy=True) as f:
            note = f["name"].getDebugName(13) or ""
            if (
                "SIL OPEN FONT LICENSE Version 1.1" not in lic.read_text(encoding="utf8")
                or "SIL Open Font License" not in note
                or "1.1" not in note
            ):
                raise ValueError("Missing OFL notice")
        files[name] = (str(path), entry["characters"])
    if len(files) != (1 if diagnostic else 7):
        raise ValueError("Missing print faces")
    return files


def available(folder, chars):
    result = {}
    for k, (path, expected) in verify(folder).items():
        with TTFont(path, lazy=True) as f:
            cmap = f.getBestCmap()
            support = frozenset(c for c in chars if cmap.get(ord(c)))
            axis = (
                tuple((a.axisTag, a.minValue, a.defaultValue, a.maxValue) for a in f["fvar"].axes)
                if "fvar" in f
                else ()
            )
        if len(support) != expected:
            raise ValueError("Unaudited number of supported codepoints")
        result[k] = (path, support, axis)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    for held in (False, True):
        print("Reserved" if held else "Train", list(verify(args.folder, held, args.download)))
