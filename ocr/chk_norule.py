"""既定(audit)で、読んだ後の規則と関連判定の書き方が使われないことを確かめる。usage(ocr/ で): python chk_norule.py"""
import os, sys
sys.path.insert(0, os.getcwd())
import pin, domain
P = domain.use_match("audit")
import relcore as R, qsplit as Q
from ocr_pipe import LineReader, OcrPipe
from checks import OcrPlus
ok = True


def chk(name, got, want):
    global ok
    good = got == want; ok &= good; print(("OK " if good else "NG ") + name, "→", got if good else f"{got}(期待 {want})")


chk("audit の read.fixes", P["read"]["fixes"], [])
chk("audit の match", {k: P["match"][k] for k in ("eras", "gannen", "tax_multipliers", "corp_words")}, {"eras": [], "gannen": False, "tax_multipliers": [], "corp_words": []})
chk("relcore の決めごと", dict(R.CONV), {"eras": [], "gannen": False, "tax_multipliers": [], "corp_words": []})
chk("金額の表記(税込を作らない)", sorted(R._avar(10000)), ["10,000", "10000"])
chk("日付の表記(和暦を作らない)", sorted(x for x in R._dvar(2025, 6, 23) if "令" in x or x.startswith("R")), [])
chk("会社の語を取り除かない", R.strip_corp("株式会社山田商事(本社)", paren=True), "株式会社山田商事")
chk("クエリ: 和暦の日付は書いてあるとおり", Q.variants("date", "令和7年6月23日"), ("date", "令和7年6月23日", {"令和7年6月23日"}))
chk("クエリ: R7.6.23 も書いてあるとおり", Q.variants("date", "R7.6.23"), ("date", "R7.6.23", {"R7.6.23"}))
chk("クエリ: 西暦の日付は今までどおり", Q.variants("date", "2025年6月23日")[1], "2025/06/23")
chk("クエリ: 月日だけは今までどおり", Q.variants("date", "6月23日")[1], "6月23日")
chk("クエリ: 金額", sorted(Q.variants("amt", "10,000円")[2]), ["10,000", "10000"])
chk("クエリ: 会社名はそのまま", Q.variants("name", "株式会社山田商事")[1], "株式会社山田商事")
rd = LineReader("models/g3f_sp/line_body.onnx", 1); chk("LineReader の既定の規則", len(rd.fixes), 0); chk("規則なしの読み手はそのまま返す", rd._fix("デー夕 1O PO"), "デー夕 1O PO")
chk("OcrPipe(確認役なし)の規則", len(OcrPipe("models/g3f_sp/line_body.onnx", "models/d4/det.onnx", threads=1).read.fixes), 0)
p = OcrPlus("models/g3f_sp/line_body.onnx", "models/d4/det.onnx", "models/c2/check.onnx", threads=1, second="models/g1_sp/line_body.onnx", route=("models/v3/ver.onnx", "models/h1_sp/line_body.onnx"))
chk("OcrPlus(audit)の規則: 主 / 2 人目 / 読み直し", [len(p.read.fixes), len(p.second.fixes), len(p.route.hard.fixes)], [0, 0, 0])
pv = domain.load("audit_prev"); chk("audit_prev は前のまま", [pv["read"]["fixes"], pv["match"]["tax_multipliers"], len(pv["match"]["eras"]), pv["match"]["corp_words"]], [["kana", "o0"], [1.1], 1, ["株式会社", "有限会社", "(株)"]])
g = domain.load("general"); print("参考 general: fixes", g["read"]["fixes"], "/ 和暦", [e[0] for e in g["match"]["eras"]], "/ 税", g["match"]["tax_multipliers"], "/ 会社の語", len(g["match"]["corp_words"]))
print("すべて OK" if ok else "NG あり"); sys.exit(0 if ok else 1)
