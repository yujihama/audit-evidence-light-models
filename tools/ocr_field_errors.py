"""Build a local inspection sheet of false acceptances from a completed synthetic experiment."""

import argparse
import base64
import hashlib
import json
import unicodedata
from html import escape
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def norm(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def category(expected, actual, kind):
    x, y = norm(expected), norm(actual)
    labels = []
    if kind == "amount":

        def numbers(v):
            return "".join(c for c in v if c.isdigit() or c in "+-")

        labels.append("金額の数字・符号" if numbers(x) != numbers(y) else "金額の記号")
    operations = {op.tag for op in Levenshtein.editops(x, y)}
    labels.extend(
        s for k, s in (("delete", "脱落"), ("insert", "挿入"), ("replace", "置換")) if k in operations
    )
    return labels


def thumbnail(folder, doc, field, *, paired=False):
    if doc["file"] != doc["id"] + ".png" or Path(doc["file"]).name != doc["file"]:
        raise ValueError("Unexpected synthetic image path")
    data = (folder / doc["file"]).read_bytes()
    if sha(data) != doc["sha256"]:
        raise ValueError("The archived image has changed")
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    x, y, r, b = field["box"]
    crop = np.ascontiguousarray(np.rot90(im[y:b, x:r], field["rotation"] // 90))
    if not paired and sha(crop.tobytes()) != field["image"]["sha256"]:
        raise ValueError("Expected a byte-identical field crop")
    ok, png = cv2.imencode(".png", crop)
    if not ok:
        raise ValueError("Could not encode the crop")
    return base64.b64encode(png).decode("ascii")


def error_rows(root, run, split, profile, population):
    folder = root / split
    dest = run / f"{split}-{profile}-rust1"
    measured = read(dest / "metrics.json")
    manifest = folder / "manifest.json"
    truth = folder / "truth.json"
    if (
        sha(manifest.read_bytes()) != population["manifest_sha256"]
        or sha(truth.read_bytes()) != population["truth_sha256"]
    ):
        raise ValueError("An experiment input has changed")
    labels = read(truth)
    docs = {d["id"]: d for d in read(manifest)["documents"]}
    seen = set()
    rows = []
    complete = 0
    serious = 0
    accepted = 0
    with (dest / "observations.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            page = json.loads(line)
            key = page["id"]
            doc = docs[key]
            if (
                key in seen
                or page["sha256"] != doc["sha256"]
                or page["split"] != split
                or doc["file"] != key + ".png"
                or Path(key).name != key
                or not key.startswith(split + "-")
            ):
                raise ValueError("Expected a unique synthetic document")
            seen.add(key)
            fields = page["fields"]
            ref = labels[key]["fields"]
            if [f["id"] for f in fields] != list(ref):
                raise ValueError("Field list differs from its manifest")
            closed = all(f["status"] in ("確定", "確認済み空欄") for f in fields)
            erroneous = False
            for f in fields:
                value = f["auto_value"]
                if value is None:
                    continue
                accepted += 1
                expected = ref[f["id"]]["text"]
                if norm(value) == norm(expected):
                    continue
                erroneous = True
                names = category(expected, value, f["kind"])
                severe = "脱落" in names or "金額の数字・符号" in names
                serious += int(severe)
                details = " ／ ".join(names)
                source = f["source_text"] or "出力なし"
                status = "文書完了" if closed else "文書保留"
                image = thumbnail(folder, doc, f)
                picture = f'<img alt="合成入力の該当欄" loading="lazy" src="data:image/png;base64,{image}">'
                if labels[key]["version"] == "fax":
                    paired_id = labels[key]["pair"] + "-clean"
                    paired_doc = docs[paired_id]
                    spec = next(s for s in paired_doc["pages"][0]["fields"] if s["id"] == f["id"])
                    if (
                        labels[paired_id]["fields"][f["id"]] != ref[f["id"]]
                        or spec["box"] != f["box"]
                        or paired_doc["pages"][0]["rotation"] != f["rotation"]
                    ):
                        raise ValueError("Clean scan is not aligned with the input")
                    original = thumbnail(folder, paired_doc, f, paired=True)
                    picture = (
                        "<small>入力（FAX風）</small>"
                        + picture
                        + '<small>同一原票の鮮明版</small><img alt="比較用の鮮明版" loading="lazy" '
                        f'src="data:image/png;base64,{original}">'
                    )
                else:
                    picture = "<small>入力（鮮明版）</small>" + picture
                row = (
                    f'<article class="{"serious" if severe else "error"}">'
                    f"<div><small>{escape(key)}　{escape(f['id'])}</small>"
                    f"<br><b>{escape(details)}</b><br>{status}</div>"
                    f"<div>{picture}</div>"
                    f"<div><small>正解</small><code>{escape(expected)}</code><small>自動採用</small>"
                    f'<code class="bad">{escape(value)}</code></div>'
                    f"<div><small>検出結果</small><code>{escape(source)}</code>"
                    f"<small>採用スコア　{f['acceptance_score']:.4f}</small></div></article>"
                )
                rows.append((not severe, not closed, key, f["id"], row))
            complete += int(erroneous and closed)
    totals = measured["all"]
    if (
        seen != set(labels)
        or seen != set(docs)
        or accepted != totals["accepted"]
        or len(rows) != accepted - totals["accepted_correct"]
        or serious != totals["accepted_D_or_amount"]
        or complete != measured["pages"]["complete_wrong"]
    ):
        raise ValueError("The examples do not reconcile to the recorded counts")
    return [r[-1] for r in sorted(rows)], accepted, serious, complete


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f5f4;color:#182d2d;font:15px/1.65 system-ui,"Yu Gothic UI",sans-serif}
main{max-width:1210px;margin:auto;padding:34px}h1{margin:0;font-size:27px}h2{font-size:20px;margin:28px 0 12px}
p{max-width:80ch}small{color:#526865}details{background:#fff;margin-bottom:10px;border-radius:6px}
summary{padding:14px;cursor:pointer;font-weight:600;background:#e3ece8;border-left:4px solid #357665}
article{display:grid;grid-template-columns:1.05fr 1.7fr 1fr 1.05fr;gap:20px;padding:15px;align-items:center;
  border-bottom:1px solid #d6dfdb;border-left:4px solid transparent;overflow-wrap:anywhere}
article.serious{border-left-color:#a5481f}img{display:block;max-width:100%;width:100%;max-height:150px;object-fit:contain}
code{display:block;font:600 17px/1.55 ui-monospace,monospace;letter-spacing:.025em}.bad{color:#ad421d}
@media(max-width:780px){main{padding:18px}article{grid-template-columns:1fr 1fr;gap:10px}}
@media print{article{break-inside:avoid}}
"""


def build(root, folder):
    lock = folder / "frozen.json"
    if sha(lock.read_bytes()) != read(folder / "finished.json")["frozen"]:
        raise ValueError("The experiment must be complete and locked")
    state = read(lock)["state"]
    primary = state.get("primary", "test")
    if primary not in ("test", "confirm"):
        raise ValueError("Invalid split")
    titles = {
        primary: "通常の帳票",
        "stress": "強い劣化・遮蔽など",
        "novel": "初回の未知記号",
    }
    if primary == "confirm":
        titles["unseen"] = "追加した未知記号"
    output = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; '
        "style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">",
        f"<title>監査OCR　誤採用の確認票</title><style>{STYLE}</style><main>",
        f"<small>合成データ ／ Rust 1並列 ／ CPU ／ 二次検査{'あり' if state.get('recheck') else 'なし'}</small>",
        "<h1>自動採用した誤りを画像で確認する</h1>",
        "<p>評価用の正解と異なる確定欄をすべて収録しました。各行の画像は合成入力から切り出したものです。"
        "FAX風の入力には、比較のため同じ箇所の鮮明版を添えました。鮮明版はFAX風の入力を読む際には使っていません。"
        "同じ欄が両プロファイルで誤ったときは、それぞれに表示します。"
        "文書保留の欄は、文書単位の突合用データに含まれません。</p>",
        "<p>見出しを開くと、脱落や金額の数字・符号違いがある欄を先に表示します。"
        "脱落は文字列の最小編集で数えます。採用スコアは低いほど安全と予測した値で、確率ではありません。</p>",
    ]
    for split, title in titles.items():
        output.append(f"<h2>{title}　<small>{state['corpus'][split]['pages']:,}枚</small></h2>")
        for profile, label in (("int8", "INT8"), ("std", "標準")):
            rows, n, serious, bad_docs = error_rows(root, folder, split, profile, state["corpus"][split])
            opened = " open" if split == primary and profile == "int8" else ""
            output.append(
                f"<details{opened}><summary>{label}　採用{n:,}欄中{len(rows):,}欄で誤り　"
                f"うち脱落または金額の数字・符号違い{serious}欄　完了文書内の誤り{bad_docs}文書</summary>"
            )
            output.extend(rows)
            output.append("</details>")
    output.append("</main></html>")
    return "".join(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.out.suffix.lower() != ".html":
        parser.error("Use an HTML output path")
    doc = build(args.root, args.experiment)
    args.out.write_text(doc, encoding="utf-8")
    print(doc.count("<article "), "verified examples")
