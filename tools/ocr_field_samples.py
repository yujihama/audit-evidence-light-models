"""Build a small, deterministic sample of both successes and failures after scoring.

The HTML contains only synthetic images. Neither this tool nor its output is an OCR input.
Uses normalized page fields, literal Japanese lines, and one example per source per stratum.
"""

import argparse
import base64
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SEED = 461719
LIMIT = 3
PAGE = "commercial_int8"
LINE = "print_marks6_retry"
MODES = {
    "clean": "鮮明",
    "fax": "FAX",
    "reprint": "再複写",
    "phone": "撮影",
    "carbon": "複写紙",
}
NAMES = {
    "fix": "改善",
    "damage": "悪化",
    "same": "どちらも誤り",
    "both": "どちらも正解",
}
JP = "和文行"
FIELD = "英数字欄"
SECOND = "追加の4書体"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(2**20):
            h.update(block)
    return h.hexdigest()


def read(path, pin=None):
    if pin and digest(path) != pin:
        raise ValueError(f"Unexpected inputs in {path}")
    return json.loads(path.read_bytes())


def normalize(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def outcome(truth, a, b):
    if a == truth:
        return "both" if b == truth else "damage"
    return "fix" if b == truth else "same"


def encode(im):
    if im.size == 0:
        raise ValueError("Invalid region")
    ok, png = cv2.imencode(".png", im)
    if not ok:
        raise ValueError("Failed to encode review sample")
    return base64.b64encode(png).decode("ascii")


def image(folder, name, pin):
    path = (folder / name).resolve(strict=True)
    if path.parent != folder.resolve() or digest(path) != pin:
        raise ValueError("Unexpected sample image")
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)


class Gallery:
    def __init__(self):
        self.samples = defaultdict(dict)
        self.totals = Counter()

    def add(self, section, source, ref, mode, answers, truth, detail, locator):
        norm = normalize if section == FIELD else str
        key = outcome(norm(truth), norm(answers[0]), norm(answers[1]))
        stratum = (section, mode, key)
        self.totals[stratum] += 1
        rank = hashlib.sha256(f"{SEED}/{section}/{ref}".encode()).hexdigest()
        pool = self.samples[stratum]
        if source in pool and pool[source][0] <= rank:
            return
        record = dict(
            section=section, ref=ref, mode=mode, key=key, truth=truth, values=answers, detail=detail
        )
        pool[source] = rank, record, locator
        if len(pool) > LIMIT:
            del pool[max(pool, key=lambda s: pool[s][0])]

    def finish(self):
        output = []
        for stratum in sorted(self.totals, key=lambda s: (s[0], list(NAMES).index(s[2]), s[1])):
            for _, sample, locator in sorted(self.samples[stratum].values(), key=lambda x: x[0]):
                output.append(dict(sample, size=self.totals[stratum], image=encode(locator())))
        return output

    def check(self, section, n, a, b):
        c = Counter()
        for (s, _, label), value in self.totals.items():
            if s == section:
                c[label] += value
        if (sum(c.values()), c["both"] + c["damage"], c["both"] + c["fix"]) != (n, a, b):
            raise ValueError(f"Sample strata disagree with benchmark totals for {section}")


def japanese(gallery, root, inventory, report):
    src = root / "jp" / "exam"
    pin = inventory["lines"]["exam"]["manifest"]
    manifest = read(src / "manifest.json", pin)
    if digest(src / "views.npy") != manifest["sha256"]:
        raise ValueError("Japanese test images changed")
    arr = np.load(src / "views.npy", mmap_mode="r", allow_pickle=False)
    names = ("h1_clean", LINE)
    arm = report["lines"]["exam"]["models"]
    maps = []
    for name in names:
        run = read(src / (name + ".json"))
        if run["body"] != arm[name]["body"] or run["labels"] != pin:
            raise ValueError("Unexpected Japanese reader")
        result = {(i, style): value for i, style, value, _, _ in run["rows"]}
        if len(result) != len(run["rows"]) or len(result) != arr.shape[0] * arr.shape[1]:
            raise ValueError("Missing or duplicate line results")
        maps.append(result)
    for i, row in enumerate(manifest["rows"]):
        if not row["text"]:
            continue
        if row["index"] != i:
            raise ValueError("Changed sample order")
        for j, mode in enumerate(manifest["modes"]):
            gallery.add(
                JP,
                i,
                f"exam/{i:04}/{mode}",
                MODES[mode],
                [x[i, mode] for x in maps],
                row["text"],
                row["face"],
                lambda i=i, j=j: arr[i, j],
            )
    left, right = [arm[key]["groups"]["all"] for key in names]
    gallery.check(JP, left["n"], left["exact"], right["exact"])


def crop(folder, source, box):
    full = image(folder, source["file"], source["sha256"])
    x, y, right, bottom = box
    if not (0 <= x < right <= full.shape[1] and 0 <= y < bottom <= full.shape[0]):
        raise ValueError("Invalid box")
    return full[y:bottom, x:right]


def numeric(gallery, root, inventory, report):
    src = root / "fit" / "exam"
    pins = inventory["fields"]["exam"]
    docs = read(src / "manifest.json", pins["manifest"])["documents"]
    answers = read(src / "truth.json", pins["truth"])
    runs = [read(root / "bench" / name / PAGE / "exam" / "fields.json") for name in ("current", "student")]
    for doc, a, b in zip(docs, *runs, strict=True):
        key = doc["id"]
        if a["id"] != key or b["id"] != key:
            raise ValueError("Page order changed")
        truth = answers[key]
        for field, x, y in zip(doc["pages"][0]["fields"], a["fields"], b["fields"], strict=True):
            fid = field["id"]
            if x["id"] != fid or y["id"] != fid:
                raise ValueError("Field order changed")
            target = truth["fields"][fid]["text"]
            mode = truth["version"]
            gallery.add(
                FIELD,
                truth["pair"],
                f"{key}/{fid}",
                MODES.get(mode, mode),
                [x["candidate"], y["candidate"]],
                target,
                f"{x['status']} → {y['status']}",
                lambda d=doc, box=field["box"]: crop(src, d, box),
            )
    arm = report["fields"][PAGE]["exam"]
    left, right = [arm[key]["groups"]["all"] for key in ("current", "student")]
    gallery.check(FIELD, left["n"], left["exact"], right["exact"])


def second(gallery, root):
    folder = root / "separate" / "proof"
    result = read(folder / "comparison.json")
    chosen = result["winner"]
    if chosen == "print_marks6":
        return None  # No candidate passed development. Do not pick a substitute.
    spec = read(folder / "manifest.json", result["manifest"])
    names = ("print_marks6", chosen)
    scores = [result["counts"][k] for k in names]
    outputs = [read(folder / (k + ".json"), s["predictions"])["outputs"] for k, s in zip(names, scores)]
    for row, a, b in zip(spec["rows"], *outputs, strict=True):
        if not row["text"]:
            continue
        ref = "{group}/{variant}/{mode}".format(**row)
        gallery.add(
            SECOND,
            row["group"],
            ref,
            row["mode"],
            [a[0], b[0]],
            row["text"],
            row["face"],
            lambda r=row: image(folder, r["path"], r["sha256"]),
        )
    x, y = [s["groups"]["all"] for s in scores]
    gallery.check(SECOND, x["n"], x["exact"], y["exact"])
    return dict(chosen=chosen, eligible=result["eligible"])


def lens(gallery, root):
    src = root / "lens/proof"
    trials = read(src / "results.json")
    tag = trials["selected"]
    if not tag:
        return
    seal = read(src / "sealed.json", trials["sealed"])
    docs = read(src / "manifest.json", seal["manifest"])["documents"]
    inputs = {d["id"]: d for d in docs}
    answers = read(src / "truth.json", seal["truth"])
    trial = trials["models"][tag]
    modes = dict(original="鮮明", thermal="感熱印刷", photocopy="再複写", scan="スキャン")
    section = "字形の再読"

    def locate(doc, field):
        patch = crop(src, doc, field["box"])
        return np.ascontiguousarray(np.rot90(patch, doc["pages"][0]["rotation"] // 90))

    for item in trial["examples"]:
        key, fid = item["document"], item["field"]
        doc = inputs[key]
        truth = answers[key]
        (cell,) = [f for f in doc["pages"][0]["fields"] if f["id"] == fid]
        label = truth["fields"][fid]
        if item["truth"] != label["text"] or item["original"] == item["proposed"]:
            raise ValueError("Mismatched patch comparison")
        group = "未学習書体" if truth["held"] else "学習時の書体"
        scope = "独立試験通過" if trials["passed"] else "実験のみ"
        gallery.add(
            section,
            truth["pair"],
            f"{key}/{fid}",
            modes[truth["mode"]],
            [item["original"], item["proposed"]],
            label["text"],
            f"{group}　{scope}　要確認",
            lambda d=doc, c=cell: locate(d, c),
        )
    totals = trial["all"]
    gallery.check(section, totals["changed"], totals["harm"], totals["fixes"])


def save(gallery, path, more):
    payload = dict(data=gallery.finish(), groups=NAMES, extra=more, limit=LIMIT, seed=SEED)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Keep even literal less-than characters and tag-shaped transcripts out of the HTML parser.
    text = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if text.count("__SAMPLES__") != 1:
        raise ValueError("Invalid gallery template")
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(text.replace("__SAMPLES__", raw.replace("<", r"\u003c")))
    print(f"{len(payload['data'])} examples in {path}, SHA256 {digest(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--with-rescan", action="store_true")
    parser.add_argument("--with-lens", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run = read(args.results)
    inventory = read(args.root / "bench" / "inventory.json", run["inventory"])
    gallery = Gallery()
    japanese(gallery, args.root, inventory, run)
    numeric(gallery, args.root, inventory, run)
    more = second(gallery, args.root) if args.with_rescan else None
    if args.with_lens:
        lens(gallery, args.root)
    save(gallery, args.out, more)


if __name__ == "__main__":
    main()
