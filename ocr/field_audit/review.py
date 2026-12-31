"""Optional, local review sheet. Images are embedded only when explicitly requested."""

import base64
import hashlib
from html import escape

import cv2
import numpy as np

from .engine import source_pages
from .observe import valid_box

LABEL = {
    "crop_review_only": "指定された欄だけの読み取り。原本の位置・内容を照合",
    "crop_blank": "空欄の可能性。消えた印字がないか照合",
    "crop_unread": "文字を特定できません。原本を照合",
    "crop_dispute": "読取候補が一致しません",
    "crop_unsupported": "指定位置の読取器が扱わない種別",
    "undersampled_binary": "二値画像の有効な走査行が不足。高解像度の原本で数字・記号を照合",
    "unverified_id_edge": "IDの先頭・末尾の区切り記号を原本で照合",
    "binary_amount_review": "二値画像の金額は原本で符号と区切りを照合",
    "scan_amount_review": "二値化の痕跡が疑われるか画質を判定できないため、金額は原本で照合",
    "amount_review": "金額は原本で照合",
    "grid_disagreement": "表セルと通常検出が不一致",
    "unfamiliar_glyph": "学習対象外の字形の疑い",
    "shape_disagreement": "候補が食い違い、字形にも不確かさあり",
    "weak_shape_alarm": "似た別の記号や欠けた字形の可能性があるため原画像で照合",
    "unexpected_character": "帳票定義の許容文字と不一致",
    "uncertain_amount_mark": "金額の符号・区切り記号が不鮮明",
    "scan_phase_risk": "走査位置により細い負号が消えるおそれ",
    "reprocessed_sign_risk": "再印刷や再圧縮で細い負号が消えたおそれ",
    "unverified_scan": "再印刷の有無を検証できないため、金額は原本で照合",
    "ambiguous_shape": "字形の独立検査で候補を確認できず、似た文字・区切り記号・符号を原本で照合",
    "cross_field": "欄をまたぐ検出",
    "overlapping_sources": "表と通常検出が重複",
    "orientation_mismatch": "向きが帳票定義と不一致",
    "stamp_interference": "赤い印影などの重なり",
    "insufficient_contrast": "濃淡差が小さい",
    "no_visual_verification": "専用モデルで検証できない",
    "line_possible_rules": "罫線を文字と見誤った可能性があり、和文の初回候補を保留。原本を確認",
    "line_review_only": "和文再読は参考候補。原本と照合",
    "line_crop_unavailable": "和文の一行を切り出せないため原本を確認",
    "specified_length_mismatch": "指定桁数と不一致",
    "count_uncertain": "文字数の推定に幅がある",
    "count_mismatch": "画像から推定した文字数と不一致",
    "boundary_ink": "欄の端にインク",
    "unexplained_ink": "文字位置と合わないインク",
    "fragile_amount_sign": "細い負号が消えるおそれ",
    "unknown_symbol": "不明な文字",
    "visual_rejection": "つぶれ・判別不能",
    "unstable_read": "再読が不安定",
    "original_unknown": "通常検出に不明文字",
    "conflicting_amount": "再読で金額が不一致",
    "unverified_calendar_date": "日付の形式または暦との整合性を確認",
    "unverified_id_shape": "識別番号に別の記号が含まれる可能性があるため原本の字形を確認",
    "unverified_id_read": "識別番号の再読で文字の一致または鮮明さを確認できず",
    "unverified_account_format": "口座番号に数字以外が含まれるため、原本または帳票定義を確認",
    "amount_separators": "金額の区切り方を確認",
    "scan_amount_conflict": "FAXや再印刷の金額が通常の読みと異なるため原本を確認",
    "unreliable_glyphs": "字形が不鮮明",
    "unconfirmed_alternative": "別候補の裏付け不足",
    "prediction_risk": "誤読・脱落の予測値が採用基準を超過",
    "ink_without_detection": "インクあり・検出なし",
    "blank_unverified": "空欄と確認できない",
    "required_blank": "必須欄が空白",
    "output_on_blank": "空欄に出力あり",
    "region_unknown": "欄の位置が未定義・範囲外",
    "uncalibrated_kind": "自動採用の対象外",
    "source_unavailable": "原本を確認できない",
    "inference_failed": "読取処理の失敗",
    "render_failed": "画像化に失敗",
    "missing_page": "ページ欠落",
    "duplicate_page": "ページ重複",
    "startup_failed": "モデルを起動できない",
    "missing_document": "文書欠落",
    "duplicate_document": "文書重複",
    "source_hash_mismatch": "原本のハッシュが違う",
    "page_count_mismatch": "ページ数が違う",
    "unexpected_pages": "未定義のページ",
    "invalid_page_sequence": "ページの欠番・重複",
    "page_on_hold": "保留ページあり",
    "no_expected_pages": "期待ページ未定義",
    "no_expected_fields": "期待欄未定義",
    "row_inventory_mismatch": "台帳の行・欄に過不足",
    "unverified_fields": "未確認の欄あり",
    "field_id_mismatch": "欄IDが不一致",
    "invalid_completion": "確定の根拠が不足",
}
CSS = """
*{box-sizing:border-box} body{margin:0;background:#f3f5f4;color:#19302b;font:14px/1.65 system-ui,'Yu Gothic UI',sans-serif}
main{margin:0 auto;max-width:1320px;padding:26px 32px} h1{font-size:26px;margin:6px 0}h2{font-size:16px;margin:22px 0 6px}
small,.dim{color:#5a6d67}nav{position:sticky;top:0;background:#f3f5f4;display:flex;gap:12px;padding:14px 0;align-items:center;flex-wrap:wrap}
select,input,button{font:inherit;padding:8px 13px;border:1px solid #afc1ba;border-radius:6px;background:white;max-width:100%}
button{cursor:pointer;color:#205e54}button:hover,button[aria-pressed=true]{background:#205e54;color:white}
#duration{font-variant-numeric:tabular-nums}.clock{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-left:auto}
label input[type=checkbox]{width:16px;height:16px;vertical-align:middle;accent-color:#205e54}label{cursor:pointer}
input{width:320px}article{display:grid;grid-template-columns:1fr 2.3fr 2fr 2.1fr;gap:20px;
align-items:center;margin-bottom:2px;background:white;padding:14px 20px;border-left:4px solid #ad6b12;overflow-wrap:anywhere}
article[hidden],section[hidden]{display:none} article.ok{border-color:#34806a}
b{display:block;color:#994c08} .ok b{color:#177052}img{vertical-align:middle;width:100%;max-width:380px;max-height:140px;object-fit:contain}
code{font:600 17px/1.4 ui-monospace,monospace;white-space:pre-wrap}strong{font-size:17px}
summary{cursor:pointer;color:#205e54}details{margin-top:4px;font-size:13px}
@media(max-width:800px){main{padding:14px}article{grid-template-columns:1fr 2fr;gap:12px}nav{position:static}}
@media print{nav,label{display:none}article{break-inside:avoid}}
"""
JS = """
const mode=document.querySelector('select'), q=document.querySelector('input'), total=document.querySelector('output');
function change(){
 let n=0;
 for(const s of document.querySelectorAll('section')){
  let visible=0;
  for(const a of s.querySelectorAll('article')){
   a.hidden=(mode.value==='hold' && a.classList.contains('ok'))||
       (mode.value==='ok' && !a.classList.contains('ok'))||
       !(a.textContent+' '+s.querySelector('h2').textContent).toLowerCase().includes(q.value.toLowerCase());
   if(!a.hidden){visible++;n++}
  }
  s.hidden=visible===0 && !s.querySelector('.problem');
 }
 total.textContent=n+' 欄を表示';
}
q.oninput=mode.onchange=change;change();
const timer=document.querySelector('#timer'), duration=document.querySelector('#duration');
const ticks=Array.from(document.querySelectorAll('article.hold input[type=checkbox]'));
let spent=0, started=null, poll=null;
function report(){
 const seconds=Math.floor((spent+(started===null?0:performance.now()-started))/1000);
 const count=ticks.reduce((n,c)=>n+Number(c.checked),0);
 duration.textContent=Math.floor(seconds/60)+'分'+String(seconds%60).padStart(2,'0')+'秒　照合 '+count+' / '+ticks.length+'欄';
}
function pause(){
 if(started===null)return;
 spent+=performance.now()-started; started=null;
 clearInterval(poll); timer.textContent='計時を再開'; timer.setAttribute('aria-pressed','false');report();
}
timer.onclick=()=>{
 if(started!==null){pause();return;}
 started=performance.now();timer.textContent='計時を停止';timer.setAttribute('aria-pressed','true');
 poll=setInterval(report,500);report();
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
for(const c of ticks)c.onchange=report;
report();
"""


def text(s):
    return escape(str(s if s is not None else ""))


def why(reasons):
    return "、".join(text(LABEL.get(r, r)) for r in reasons)


def crops(doc, directory, dpi):
    """Don't display a later replacement of the document next to older recognition results."""
    try:
        path = (directory / doc["file"]).resolve()
        if not path.is_relative_to(directory):
            return
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != doc["source_sha256"]:
            return
        with source_pages(data, dpi) as (_, render):
            for page in doc["pages"]:
                if not page.get("pixel_sha256"):
                    continue
                im = render(page["number"])
                if hashlib.sha256(im.tobytes()).hexdigest() != page["pixel_sha256"]:
                    continue
                for f in page["fields"]:
                    if not valid_box(f["box"], im.shape[1], im.shape[0]):
                        continue
                    x, y, r, b = f["box"]
                    crop = np.ascontiguousarray(np.rot90(im[y:b, x:r], f.get("rotation", 0) // 90))
                    if hashlib.sha256(crop.tobytes()).hexdigest() != f.get("image", {}).get("sha256"):
                        continue
                    ok, png = cv2.imencode(".png", crop)
                    if ok:
                        yield (
                            (page["number"], f["id"]),
                            base64.b64encode(png).decode("ascii"),
                        )
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, cv2.error):
        return


def write_review(report, manifest, directory, stream):
    emit = stream.write
    token = base64.b64encode(hashlib.sha256(JS.encode()).digest()).decode("ascii")
    emit(
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; '
        f"style-src 'unsafe-inline'; script-src 'sha256-{token}'; base-uri 'none'; form-action 'none'\">"
        f"<title>証憑OCR 確認票</title><style>{CSS}</style><main>"
    )
    run = report["run"]
    counts = report["statuses"]
    confirmed = counts.get("確定", 0)
    blanks = counts.get("確認済み空欄", 0)
    pending = report["expected_fields"] - confirmed - blanks
    n = sum(d["complete"] for d in report["documents"])
    first = "hold" if pending else "all"
    amount_policy = {
        "binary": "二値画像の金額",
        "degraded": "二値画像と再処理が疑われる画像の金額",
        "all": "すべての金額",
    }.get(run.get("review_amounts"))
    note = f"　原本照合の指定　{amount_policy}" if amount_policy else ""
    if run.get("regions_only"):
        note = "　指定欄のみ。欄外の検出・空欄の確定・自動確定は行いません"
    emit(
        f"<small>{text(run['profile'])} · {text(run['engine'])} · CPU{note}</small>"
        f"<h1>証憑OCR 確認票</h1><strong>保留 {pending:,} 欄</strong>　確定 {confirmed:,} 欄　確認済み空欄 {blanks:,} 欄"
        f"　完了 {n:,} / {len(report['documents']):,} 文書"
        '<div class="dim">試験版です。完了文書も業務利用前に検証してください。FAXなどで消えた符号は鮮明な原本と照合してください。</div>'
        '<div class="dim">確認時間と照合メモはこの画面でのみ有効です。判定や出力ファイルは変更しません。画面を隠すと計時が止まります。</div>'
        '<nav><select aria-label="表示範囲">'
    )
    for key, label in (
        ("hold", "保留のみ"),
        ("all", "すべて"),
        ("ok", "確定・確認済み空欄"),
    ):
        emit(f'<option value="{key}" {"selected" if key == first else ""}>{label}</option>')
    emit(
        '</select><input type="search" aria-label="検索" placeholder="文書・欄・候補・理由で検索"><output></output>'
        '<div class="clock"><button id="timer" type="button" aria-pressed="false">確認時間を計る</button>'
        '<span id="duration"></span></div></nav>'
    )
    if report["unexpected_documents"]:
        emit(f"<p>台帳にない結果　{text(report['unexpected_documents'])}</p>")
    for doc, source in zip(report["documents"], manifest["documents"]):
        imgs = dict(crops(dict(doc, file=source.get("file", "")), directory, run["dpi"]))
        emit(f"<section><h2>{text(doc['id'])}　{'完了' if doc['complete'] else '保留'}</h2>")
        if doc["reasons"]:
            emit(
                f'<div class="dim {"problem" if set(doc["reasons"]) - {"page_on_hold"} else ""}">{why(doc["reasons"])}</div>'
            )
        for start, end in doc.get("undefined_page_ranges", []):
            span = str(start) if start == end else f"{start}〜{end}"
            emit(f'<p class="problem">ページ定義なし　{text(span)} ページ</p>')
        for page in doc["pages"]:
            num = page["number"]
            for row in page.get("row_issues", []):
                emit(
                    f'<p class="problem">{num} ページ　行 {text(row["id"])}　台帳の欄 {text(row["expected"])}'
                    f"　定義した欄 {text(row['defined'])}</p>"
                )
            if not page["fields"]:
                emit(f'<p class="problem">{num} ページ　{why(page["reasons"])}</p>')
            for f in page["fields"]:
                png = imgs.get((num, f["id"]))
                panel = (
                    f'<img loading="lazy" alt="原画像の該当欄" src="data:image/png;base64,{png}">'
                    if png
                    else "原画像の照合不可"
                )
                status = f["status"]
                line_text = ""
                if "line_review" in f:
                    q = f["line_review"]["candidate"]
                    line_text = f"<br><small>和文再読の参考候補</small><br><code>{text(q or '—')}</code>"
                    if "layout_candidate" in f["line_review"]:
                        q = f["line_review"]["layout_candidate"]
                        line_text = f"<br><small>和文の参考候補（広い間隔を全角空白で表示）</small><br><code>{text(q)}</code>"
                good = status in ("確定", "確認済み空欄")
                tick = (
                    '<br><label><input type="checkbox" autocomplete="off"> 照合メモ</label>'
                    if not good
                    else ""
                )
                span = f["count_range"]
                count = (
                    "不明"
                    if span is None
                    else str(span[0])
                    if span[0] == span[1]
                    else f"{span[0]}～{span[1]}"
                )
                emit(
                    f'<article class="{"ok" if good else "hold"}"><div><b>{text(status)}</b>{num} 頁　{text(f["id"])}'
                    f"<br><small>行 {text(f['row'])}　{'必須' if f['required'] else '任意'}</small>{tick}</div>"
                    f"<div>{panel}</div><div><small>読取候補</small><br><code>{text(f['display'] or '—')}</code>"
                    f"<br><small>認識 {f['recognized']} 字　推定 {count} 字</small>{line_text}</div>"
                    f"<div>{why(f['reasons'])}<details><summary>読取の内訳</summary>"
                    f"欄に割り当てた検出　{text(f['source_text'] or '—')}<br>範囲　{text(f['box'])}"
                )
                if "line_review" in f:
                    line = f["line_review"]
                    if "upright_rows" in line:
                        a, b = line["upright_rows"]
                        emit(f"<br>再読範囲　回転補正後の欄上端から {text(a)} 以上 {text(b)} 未満の画素行")
                    if line.get("source") == "print_only":
                        emit(
                            f"<br>合成画像だけで学習した和文モデル　{text(line['candidate'] or '—')}（要確認）"
                        )
                    else:
                        emit(
                            f"<br>和文の元モデル　{text(line['original'] or '—')}"
                            f"<br>和文の再学習モデル　{text(line['candidate'] or '—')}（要確認）"
                        )
                    for item in line["readings"]:
                        emit(f"<br>{text(item['view'])}　{text(item['text'] or '—')}")
                for hit in f["candidates"]:
                    for alt in hit.get("alternatives", []):
                        emit(f"<br>重複した表の候補　{text(alt['text'] or '—')}")
                if "unfamiliar_glyph" in f["reasons"]:
                    emit("<br>字形を確認できないため、候補全体を保留")
                if f.get("verified_by_second"):
                    emit(f"<br>独立再検査で確認　当初の保留理由　{why(f['prior_reasons'])}")
                if any(o.get("reassigned") for o in f["candidates"]):
                    emit("<br>欄の位置から表の読取を再割り当て")
                for source_line in f.get("spanning_sources", []):
                    emit(f"<br>複数欄にまたがる行　{text(source_line['text'])}")
                for read in f["readings"]:
                    mode = {
                        "original": "原寸",
                        "padded": "余白変更",
                        "interior": "境界調整",
                        "binary": "二値化",
                    }[read["mode"]]
                    prefix = (
                        ("極小文字モデル・" if read.get("reader") else "通常モデル・")
                        if run.get("regions_only")
                        else ""
                    )
                    emit(f"<br>{prefix}{mode}　{text(read['text'] or '—')}")
                for read in f.get("verification", {}).get("readings", []):
                    mode = "原寸" if read["mode"] == "original" else "余白変更"
                    emit(f"<br>別モデル（{mode}）　{text(read['text'] or '—')}")
                for cell in f.get("grid_cells", []):
                    emit(f"<br>表セル　{text(cell['text'] or '—')}")
                emit("</details></div></article>")
        emit("</section>")
    emit(f"</main><script>{JS}</script></html>")
