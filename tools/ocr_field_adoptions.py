"""Collect the exact union of wrongly confirmed slots in five synthetic page-level trials."""

import argparse
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from ocr_field_samples import crop, encode, normalize, read

ARMS = ("commercial_int8", "commercial")
SPLITS = {
    "exam": "通常帳票",
    "forms_exam": "和文混在",
    "formatcheck": "別書式",
    "symbols": "未知字形",
    "punct": "記号対照",
}
NAMES = {"amount": "金額", "id": "ID", "account": "口座", "date": "日付", "number": "番号", "code": "コード"}
MODES = {"clean": "鮮明", "fax": "FAX", "reprint": "再複写", "phone": "撮影", "carbon": "複写紙"}


def rows(root, tag, scores, inventory):
    mixed = tag == "forms_exam"
    folder = root / ("jp" if mixed else "fit") / tag
    pins = inventory["forms"]["exam"] if mixed else inventory["fields"][tag]
    docs = read(folder / "manifest.json", pins["manifest"])["documents"]
    truth = read(folder / "truth.json", pins["truth"])
    expected = {}
    inputs = []
    got = {k: Counter() for k in ARMS}
    for p in ARMS:
        if mixed:
            expected[p] = scores["forms"][p]["numeric"]
            entries = read(root / "bench/forms" / (p + ".json"))["pages"]
        else:
            expected[p] = scores["fields"][p][tag]["student"]["groups"]["all"]
            entries = read(root / "bench/student" / p / tag / "fields.json")
        inputs.append(entries)
    for doc, a, b in zip(docs, *inputs, strict=True):
        key = doc["id"]
        if a["id"] != key or b["id"] != key:
            raise ValueError("Different documents")
        ref = truth[key]
        (page,) = doc["pages"]
        fk = "rows" if mixed else "fields"
        for f, x, y in zip(page["fields"], a[fk], b[fk], strict=True):
            if f["id"] != x["id"] or x["id"] != y["id"]:
                raise ValueError("Mismatched decisions")
            if f["kind"] == "jp_line":
                if any(v["auto_value"] is not None for v in (x, y)):
                    raise ValueError("Unexpected line acceptance")
                continue
            t = ref["fields"][f["id"]]
            target = t if mixed else t["text"]
            states = {}
            for p, val in zip(ARMS, (x, y), strict=True):
                auto = val["auto_value"] is not None
                wrong = auto and normalize(val["auto_value"]) != normalize(target)
                if auto and (val["auto_value"] != val["candidate"] or val["status"] != "確定"):
                    raise ValueError("Displayed value differs from approval")
                got[p].update(n=1, accepted=int(auto), wrong_auto=int(wrong))
                states[p] = dict(wrong=wrong, display=val["candidate"], state=val["status"])
            if not any(v["wrong"] for v in states.values()):
                continue
            patch = np.rot90(crop(folder, doc, f["box"]), page.get("rotation", 0) // 90)
            yield dict(
                source=key,
                slot=f["id"],
                kind=f["kind"],
                ref=target,
                page=tag,
                style=ref["mode"] if mixed else ref["version"],
                readings=states,
                patch=encode(patch),
            )
    for p in ARMS:
        if any(expected[p][key] != got[p][key] for key in ("n", "accepted", "wrong_auto")):
            raise ValueError(f"Inconsistent number of accepted values in {tag} {p}")


def codepoint(value):
    if value is None:
        return "（なし）"
    return f"<bdi>{escape(value)}</bdi> <code>U+{ord(value):04X}</code>"


def differences(expected, candidate):
    """Show original code points. One shortest edit path may be non-unique."""
    for edit, i, j in Levenshtein.editops(expected, candidate):
        a = expected[i] if edit != "insert" else None
        b = candidate[j] if edit != "delete" else None
        yield a, b, j + 1 if edit == "insert" else i + 1


def pairs(item):
    pairs = {}
    for name, key in zip(("INT8", "標準"), ARMS, strict=True):
        v = item["readings"][key]
        if v["wrong"]:
            parts = tuple(differences(item["ref"], v["display"]))
            if not parts:
                raise ValueError("Expected at least one edit for a wrong approval")
            pairs.setdefault(parts, []).append(name)
    lines = []
    for parts, names in pairs.items():
        for a, b, pos in parts:
            text = codepoint(a) + " → " + codepoint(b)
            action = "余分な挿入・読みの" if a is None else "脱落・正解の" if b is None else "置換・正解の"
            label = "・".join(names) + f"　{action}{pos}文字目"
            lines.append(f"<li><small>{label}</small><br>{text}</li>")
    return '<ul class="edits">' + "".join(lines) + "</ul>"


def render_card(item):
    labels = []
    for name, key in zip(("INT8", "標準"), ARMS, strict=True):
        v = item["readings"][key]
        error = "誤確定" if v["wrong"] else "正しく確定" if v["state"] == "確定" else v["state"]
        labels.append(
            f'<div class="{"bad" if v["wrong"] else ""}"><dt>{name}　{escape(error)}</dt>'
            f"<dd>{escape(v['display'] or '（出力なし）')}</dd></div>"
        )
    display = escape(NAMES.get(item["kind"], item["kind"]))
    signal = (
        "全金額を保留すれば確定を止められる欄" if item["kind"] == "amount" else "金額の保留後も誤確定が残る欄"
    )
    variant = escape(MODES.get(item["style"], item["style"]))
    state = " ".join(k for k, d in item["readings"].items() if d["wrong"])
    return f"""<article id="{escape(item["source"])}-{escape(item["slot"])}" class="{escape(item["kind"])} {state}">
    <div class="cap"><b>{display}　{variant}</b><span>{signal}</span></div>
    <figure><img loading="lazy" alt="該当欄の印字画像" src="data:image/png;base64,{item["patch"]}"></figure>
    <dl><div><dt>合成時の正解</dt><dd>{escape(item["ref"] or "（空欄）")}</dd></div>{"".join(labels)}</dl>
    {pairs(item)}
    <footer>{escape(item["source"])}　／　{escape(item["slot"])}</footer></article>"""


def document(groups):
    all_rows = [a for cases in groups.values() for a in cases]
    wrong = [sum(v["readings"][p]["wrong"] for v in all_rows) for p in ARMS]
    remain = [sum(v["kind"] != "amount" and v["readings"][p]["wrong"] for v in all_rows) for p in ARMS]
    totals = [len(all_rows), sum(x["kind"] != "amount" for x in all_rows)]
    blocks = []
    for k, v in groups.items():
        n = [sum(x["kind"] != "amount" for x in v), len(v)]
        title = f'{SPLITS[k]}　<span class="before">{n[1]}</span><span class="after">{n[0]}</span>欄'
        if v:
            blocks.append(
                "<details open><summary>"
                + title
                + "</summary><section>"
                + "".join(map(render_card, v))
                + "</section></details>"
            )
        else:
            blocks.append("<h2>" + title + "</h2>")

    def stat(j):
        cls = "before" if j == 0 else "after"
        a, b = wrong if j == 0 else remain
        return f'<div class="stat {cls}">重複を除くと <b>{totals[j]} 欄</b>　INT8 {a} 欄　標準 {b} 欄</div>'

    head = """<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>誤ったまま確定した欄</title><style>
*{box-sizing:border-box}body{background:#f5f7fa;color:#142f42;font:16px/1.7 "Yu Gothic UI",Meiryo,sans-serif;margin:0}
main{max-width:1080px;margin:auto;padding:26px 16px 48px}p{max-width:54em}a{color:#006b67}
h1{font-size:clamp(24px,4vw,32px);line-height:1.35}h2,summary{font-size:19px;font-weight:700;margin:28px 0 10px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr));gap:12px}
article{background:white;border:1px solid #cad5de;border-radius:10px;padding:16px;max-width:600px;break-inside:avoid}
.cap,footer{font-size:13px}.cap span{display:block}footer{color:#466072}
figure{background:#ecf0f4;display:flex;min-height:85px;justify-content:center;align-items:center;margin:12px 0;border-radius:4px}
img{display:block;width:100%;height:auto;max-width:500px;image-rendering:pixelated}
dl>div{display:flex;justify-content:space-between;flex-wrap:wrap;padding:5px 0;border-bottom:1px solid #dde6ea;align-items:center;gap:4px}
dt{font-size:14px}dd{font:600 17px/1.55 Consolas,monospace;overflow-wrap:anywhere;margin:0}.bad{color:#a22c16}
.stat{background:#e0ecef;padding:12px;border-radius:7px;margin:16px 0}label,summary,input{cursor:pointer}
input{width:19px;height:19px;vertical-align:middle}label{padding:7px 3px;font-weight:600}
.after,#veto:checked~div .before,#veto:checked~div article.amount{display:none}
#veto:checked~div span.after{display:inline}#veto:checked~div div.after{display:block}
.edits{list-style:none;padding:8px 10px;background:#fff4e9;color:#79310e;border-radius:5px;font-size:14px}
article:target{outline:3px solid #096c7e}.edits bdi{font-family:Consolas,monospace;font-size:18px;font-weight:700}.edits small{display:inline-block;min-width:64px}
@media print{body{background:white}article{max-width:none}}
</style></head><body><main>
<a href="report.html">評価結果へ戻る</a><h1>誤ったまま確定した欄</h1>
<p>再学習した重要欄モデルとページOCRを併用した試験です。合成した通常帳票、別書式、未知字形、記号対照、和文混在の5系列について、いずれかの設定で誤確定した全欄を並べました。各欄を1回だけ表示します。同じ原稿を加工した別の画像は別々に数えています。</p>
<p>色の付いた枠には、原文の文字とUnicode符号位置を正解 → 読みの順に表示しています。最小編集のうち1通りを表示するため、同じ文字が連続すると位置の解釈が複数あり得ます。採点はNFKC正規化と空白除去後です。</p>
<p>「要確認」「未検出」などの文字は保留された候補です。下のスイッチは <code>--review-amounts all</code> を指定しても誤確定が残る欄に絞り込みます。候補の文字列は変えません。指定欄だけを読む合成印字版は全欄を人が照合するため、ここでの自動確定の対象外です。</p>
<input type="checkbox" id="veto"><label for="veto">金額を全て保留した後の誤確定だけを見る</label><div>"""
    return head + stat(0) + stat(1) + "".join(blocks) + "</div></main></body></html>"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    trial = read(args.report)
    inventory = read(args.root / "bench/inventory.json", trial["inventory"])
    groups = {k: list(rows(args.root, k, trial, inventory)) for k in SPLITS}
    with args.out.open("x", encoding="utf8", newline="\n") as target:
        target.write(document(groups))
    print("Confirmed error review", {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
