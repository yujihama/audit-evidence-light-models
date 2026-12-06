"""関連判定の学習用に、文字だけの合成データ(1回の監査で受け取る資料一式)を作る。検証データは使わない。
  1つの「一式」= 手続が2〜5個。手続ごとにサンプル表(番号・日付・相手先・金額など)と、提出された資料(ファイル → ページ)がある。
  ページは、(a) サンプル1件の書類(番号あり / 番号なし)、(b) 続きのページ・添付、(c) 多数の行が並ぶ一覧、(d) サンプルに選ばれなかった近い番号の書類、(e) 無関係な書類。
  文字には OCR の読み違い(字の取り違え、脱落、ごみ)、行割れ・列混入、1文字誤読を入れる。単一クエリ検索(n_sib=1)の事例も混ぜる。"""
import numpy as np
import relcore as R

KJ = list("東西南北中新大小山川田野村井上下本橋松竹梅桜藤森林石岩崎島浜港丸菱友和光栄昭明治信安永協同共立関武蔵京阪神州海富士見台原沢谷")
CO_SUF = ["商事", "工業", "製作所", "電機", "物産", "運輸", "建設", "精機", "システム", "テクノ", "化学", "食品", "興業", "ロジ", "サービス", "技研", "産業", "開発", "通商", "設備", "物流センター", "ホールディングス"]
SUR = ["佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村", "小林", "加藤", "吉田", "山田", "佐々木", "松本", "井上", "木村", "林", "斎藤", "清水", "山崎", "森", "池田", "橋本", "阿部", "石川", "前田", "藤田", "小川", "岡田", "後藤", "長谷川", "村上", "近藤", "石井", "坂本", "遠藤", "青木", "藤井", "西村", "福田", "太田", "三浦", "岡本", "松田", "中島", "工藤", "永井", "関"]
T1 = ["注文", "請求", "検収", "承認", "変更管理", "棚卸", "出荷", "契約", "支払", "申請", "報告", "確認", "実行", "照合", "発注", "納品", "見積", "稟議", "入金", "仕訳", "権限", "アクセス", "バックアップ", "障害", "リリース", "与信", "在庫", "原価", "工事", "検査", "点検", "教育", "評価", "値引", "返品", "経費", "出張", "購買", "受入", "廃棄", "貸出", "登録", "変更", "削除", "監視", "連携", "移行", "設定", "診断", "対応", "進捗", "売上", "債権", "固定資産", "給与", "勤怠"]
T2 = ["書", "票", "記録", "一覧", "台帳", "ログ", "報告書", "依頼書", "明細", "結果", "申請書", "確認表", "管理表", "通知書", "伝票", "画面の写し", "チェックリスト", "議事録", "計算書", "集計表", "設計書", "写真台帳", "データ"]
ITEM = ["ボルト", "ナット", "ベアリング", "モーター", "ケーブル", "バルブ", "ポンプ", "センサー", "基板", "フィルター", "パッキン", "シャフト", "ギヤ", "スイッチ", "コネクタ", "サーバ", "ライセンス", "保守", "工事", "塗装", "配管", "空調更新", "倉庫増設", "改修", "清掃", "運送", "梱包材", "鋼板", "樹脂", "潤滑油"]
FILL = ["上記のとおり申請します", "承認", "担当者", "部長", "課長", "備考", "以上", "ご確認のほどよろしくお願いいたします", "摘要", "数量", "単価", "金額", "合計", "消費税", "支払期日", "納期", "件名", "宛先", "作成日", "様式", "ページ", "起票", "区分", "通常", "緊急", "内容", "理由", "結果", "良好", "異常なし", "対象", "実施日", "確認者", "印", "受付", "回覧", "決裁", "保管期間", "本書は社内規程に基づき作成する", "記載内容に相違ありません", "差異なし", "要対応", "完了", "未了", "再確認", "添付資料参照", "別紙のとおり", "下記のとおりご請求申し上げます", "毎度ありがとうございます", "お振込先", "登録番号", "小計", "税率", "御中", "様", "部署", "氏名", "日時", "開始", "終了", "正常終了", "エラーなし", "件数", "一致", "不一致", "調整済", "差額", "原因", "是正", "期限", "責任者", "承認者", "申請者", "検印"]
DEPT = ["経理部", "営業部", "購買部", "情報システム課", "製造部", "品質保証部", "総務部", "物流部", "工事部", "管理部", "経営企画室", "内部監査室"]
CONF = {"0": "OQD", "O": "0Q", "1": "IL|!T7", "I": "1L|", "L": "1I", "2": "Z", "Z": "2", "5": "S", "S": "5", "6": "G", "8": "B3", "B": "8", "-": "ー一_~", "/": "71|", ".": ",・", ",": ".", "3": "8", "7": "1/", "9": "g", "年": "午", "月": "日", "日": "目曰", "円": "丹",
        "カ": "力", "力": "カ", "ー": "一", "一": "ー", "ロ": "口", "口": "ロ", "ニ": "二", "二": "ニ", "タ": "夕", "夕": "タ", "エ": "工", "工": "エ", "ト": "卜", "卜": "ト"}


def company(rng): return "".join(rng.choice(KJ, int(rng.integers(2, 4)))) + str(rng.choice(CO_SUF))
def person(rng): return str(rng.choice(SUR))
def title(rng): return str(rng.choice(T1)) + str(rng.choice(T2))
def item(rng): return str(rng.choice(ITEM)) + ("" if rng.random() < 0.5 else " " + "".join(rng.choice(list("ABCDEFGHKLMNPRSTUVWXYZ"), 2)) + "-" + str(int(rng.integers(10, 999))))
def filler(rng, n): return [str(x) for x in rng.choice(FILL, n)]


def date_str(rng, d, style=None):
    y, m, dd = d; style = int(rng.integers(0, 7)) if style is None else style
    return [f"{y}/{m:02d}/{dd:02d}", f"{y}年{m}月{dd}日", f"{y}/{m}/{dd}", f"{y}.{m:02d}.{dd:02d}", f"{y}-{m:02d}-{dd:02d}", f"令和{y - 2018}年{m}月{dd}日", f"{y}年{m:02d}月{dd:02d}日"][style]


def rand_date(rng, y0): m = int(rng.integers(1, 13)); return (y0 + (m < 4), m, int(rng.integers(1, 29)))


def id_template(rng):
    """番号の付け方を1つ決めて、通し番号 → 文字列 の関数を返す。"""
    L = list("ABCDEFGHJKLMNPRSTUVWXYZ"); k = rng.random(); pre = "".join(rng.choice(L, int(rng.integers(1, 4)))); sep = str(rng.choice(["-", "-", "", "/", "_"])); w = int(rng.integers(2, 6)); yy = str(rng.choice(["2025", "25", "2512", "2026", "R7"])); base = int(rng.integers(1, 10 ** min(w, 4) - 60))
    if k < 0.30: return lambda n: f"{pre}{sep}{base + n:0{w}d}"
    if k < 0.55: return lambda n: f"{pre}{sep}{yy}{sep or '-'}{base + n:0{w}d}"
    if k < 0.65: big = int(rng.integers(10 ** 6, 10 ** 9)); return lambda n: str(big + n)
    if k < 0.78: return lambda n: f"No.{base + n:0{min(w, 4)}d}"
    if k < 0.86: head = str(rng.choice(T1)); return lambda n: f"{head}No.{base % 90 + n}"
    if k < 0.93: mid = int(rng.integers(1, 13)); return lambda n: f"{pre}-{mid:02d}-{base + n:03d}"
    return lambda n: f"{pre}{yy}{sep or '-'}{base + n:04d}"


def ocr_noise(rng, s, level):
    """level: 0 = 文字情報そのまま、1 = 軽い読み違い、2 = 重い読み違い、3 = ほぼ読めない。"""
    if level == 0: return s
    r_c, r_k, r_d = [(0.025, 0.01, 0.005), (0.09, 0.05, 0.03), (0.35, 0.5, 0.2)][level - 1]; r_c *= rng.uniform(0.3, 1.6); out = []
    for ch in s:
        u = rng.random()
        if u < r_d: continue
        if ch.upper() in CONF and rng.random() < r_c: out.append(str(rng.choice(list(CONF[ch.upper()])))); continue
        if "぀" <= ch <= "鿿" and rng.random() < r_k: out.append(str(rng.choice(KJ))); continue
        out.append(ch)
        if rng.random() < r_d: out.append(str(rng.choice(list("|.,:;'`~ 1l"))))
    return "".join(out)


def _split_interleave(rng, tokens):
    """general OCR で表のセルや長い語が複数枠に割れて別列と前後する見え方を合成する。"""
    out = []
    i = 0
    while i < len(tokens):
        tk = str(tokens[i])
        if len(tk) >= 6 and rng.random() < 0.35:
            cut = int(rng.integers(2, len(tk) - 2))
            a, b = tk[:cut], tk[cut:]
            if i + 1 < len(tokens) and rng.random() < 0.65:
                out.extend([a, str(tokens[i + 1]), b])
                i += 2
                continue
            out.extend([a, b])
        elif i + 1 < len(tokens) and rng.random() < 0.2:
            out.extend([str(tokens[i + 1]), tk])
            i += 2
            continue
        else:
            out.append(tk)
        i += 1
    return out


def gen_batch(seed, single=False):
    rng = np.random.default_rng(seed); y0 = int(rng.integers(2023, 2027)); cos = [company(rng) for _ in range(int(rng.integers(3, 12)))]; files = []; units = []; fid = 0; procs = {}; prev = None
    single_mode = bool(single)

    def new_file(pages, kind="ocr"):
        nonlocal fid; fid += 1; lv_file = 0 if (kind == "layer" or rng.random() < 0.2) else None
        files.append([(owners, R.nz(ocr_noise(rng, txt, lv_file if lv_file is not None else int(rng.choice([1, 1, 1, 2, 2, 3], p=[0.25, 0.2, 0.15, 0.2, 0.12, 0.08]))))) for owners, txt in pages])

    def junk_page():
        return (set(), " ".join([title(rng) if rng.random() < 0.6 else "送付状", date_str(rng, rand_date(rng, y0)), company(rng), person(rng)] + filler(rng, int(rng.integers(5, 40))) + [f"{int(rng.integers(1, 9999)) * 100:,}" for _ in range(int(rng.integers(0, 6)))]))

    n_procs = int(rng.integers(3, 7)) if single_mode else int(rng.integers(2, 6))
    for pi in range(n_procs):
        pid = f"P{pi + 1:02d}"; scheme = str(rng.choice(["txn", "txn", "txn", "entity", "period", "all"])); tmpl = id_template(rng); tmpl2 = id_template(rng)
        n_s = 1 if scheme == "all" else int(rng.integers(2, 26)); n_pop = n_s + int(rng.integers(0, 30)); kinds = [title(rng) for _ in range(int(rng.integers(1, 5)))]
        # 母集団(番号は連番で近い)と、そこから選ばれたサンプル
        pop = []
        neg_amt = (scheme == "txn" and rng.random() < 0.08)
        for n in range(n_pop):
            d = rand_date(rng, y0); a = int(rng.integers(1, 999)) * int(rng.choice([100, 1000, 10000, 1]))
            pop.append({"key": tmpl(n), "id2": tmpl2(int(rng.integers(0, 400))), "date": d, "co": str(rng.choice(cos)), "amt": (-a if neg_amt else a), "desc": item(rng), "who": person(rng)})
        if scheme == "txn":   # 同じ母集団(同じ番号)を、別の手続でも別の書類で確かめることがある
            if prev is not None and rng.random() < 0.4: pop = [{k: v for k, v in x.items() if k != "u"} for x in prev]; n_pop = len(pop); n_s = min(n_s, n_pop)
            prev = pop
        # RCM に書かれる「想定する証跡の名前」。実物の題名と少し違う、抜けている、別の手続と同じ名前がある、を混ぜる
        procs[pid] = [k + str(rng.choice(["", "", "", "(控)", "(写し)", "一式", "(抜粋)"])) if rng.random() < 0.8 else k[:-1] + str(rng.choice(T2)) for k in kinds if rng.random() < 0.9] + ([str(rng.choice(procs[str(rng.choice(list(procs)))] or ["資料"]))] if procs and rng.random() < 0.2 else [])
        if scheme == "entity":
            for n, x in enumerate(pop): x["key"] = str(rng.choice(["APP", "DB", "WEB", "FS", "ML", "PC", "SW"])) + f"{n + 1:02d}" if rng.random() < 0.5 and n < 99 else x["key"]
        if scheme == "period":
            ms = [(y0 + (m < 4), m) for m in range(1, 13)]; rng.shuffle(ms); pop = [{"key": f"{y}年{m}月", "ym": (y, m), "date": (y, m, 1), "co": "", "amt": 0, "desc": "と".join(kinds[:2]), "id2": "", "who": person(rng)} for y, m in ms]; n_pop = 12; n_s = min(n_s, 12)
        sel = sorted(rng.choice(n_pop, n_s, replace=False).tolist()) if scheme != "all" else []
        cols = [c for c in ["date", "co", "amt", "desc", "id2"] if rng.random() < {"txn": 0.5, "entity": 0.25, "period": 0.0, "all": 0}[scheme]]
        if scheme in ("entity",) and not cols: cols = ["desc"]
        if scheme == "period": cols = ["desc"]
        base_u = len(units)
        if scheme == "all": units.append({"pid": pid, "unit": "全" + str(rng.choice(["件", "行", "品番", "サーバ", "ルール", "取引先", "案件"])), "raw": [kinds[0] + str(rng.choice(["の全行", "の全件", f"の{n_pop}件", "を参照", ""]))]})
        for n in sel:
            x = pop[n]; raw = []
            for c in cols:
                if c == "date": raw.append(date_str(rng, x["date"], 0))
                elif c == "amt": raw.append(f"{x['amt']:,}円")
                elif c == "co" and rng.random() < 0.35: raw.append("株式会社" + x["co"])
                else: raw.append(x[c])
            units.append({"pid": pid, "unit": x["key"], "raw": raw}); x["u"] = len(units) - 1

        # 書類の種類ごとの見え方
        specs = []
        for kn in kinds:
            layout = "list" if (scheme == "all" or rng.random() < 0.3) else "single"
            specs.append({"title": kn, "layout": layout, "p_key": float(rng.choice([0.95, 0.95, 0.0])) if layout == "single" and scheme != "period" else 1.0, "show": {c: rng.random() < 0.6 for c in ["date", "co", "amt", "desc", "id2"]}, "np": int(rng.choice([1, 1, 1, 2, 3])), "tax": rng.random() < 0.3, "dshift": int(rng.choice([0, 0, 0, 1, 5])), "split": rng.random() < 0.35})

        def doc_pages(x, sp):
            own = {x["u"]} if "u" in x else set(); pages = []; d = x["date"]
            if sp["dshift"]: d = (d[0], d[1], min(28, d[2] + sp["dshift"]))
            main_k = 0 if (sp["np"] == 1 or rng.random() < 0.7) else 1
            for k in range(sp["np"]):
                parts = [sp["title"]] + filler(rng, int(rng.integers(2, 10)))
                if k == main_k or rng.random() < 0.35:
                    if rng.random() < sp["p_key"]: parts += [str(rng.choice(["番号", "No", "管理番号", "", "対象"])), x["key"]]
                    if scheme == "period": parts += [date_str(rng, (x["ym"][0], x["ym"][1], int(rng.integers(1, 29))), 0) for _ in range(int(rng.integers(2, 12)))]
                    if sp["show"]["id2"] and x["id2"]: parts.append(x["id2"])
                    if sp["show"]["date"] and scheme != "period": parts.append(date_str(rng, d))
                    if sp["show"]["co"] and x["co"]:
                        cf = rng.random()
                        parts.append(x["co"] if cf < 0.45 else ("株式会社" + x["co"] if cf < 0.85 else x["co"] + "株式会社"))
                    if sp["show"]["amt"] and x["amt"]:
                        av = round(abs(x["amt"]) * (1.1 if sp["tax"] else 1))
                        pfx = "▲" if x["amt"] < 0 and rng.random() < 0.6 else ("-" if x["amt"] < 0 else "")
                        parts.append(f"{pfx}{av:,}" if rng.random() < 0.85 else f"{pfx}{av}")
                    if sp["show"]["desc"]: parts.append(x["desc"])
                parts += [x["who"], str(rng.choice(DEPT))] + filler(rng, int(rng.integers(3, 30))) + [f"{int(rng.integers(1, 9999)) * 10:,}" for _ in range(int(rng.integers(0, 8)))] + [date_str(rng, rand_date(rng, y0)) for _ in range(int(rng.integers(0, 3)))]
                head = parts[:1]; rest = parts[1:]; rng.shuffle(rest)
                toks = head + (_split_interleave(rng, rest) if sp["split"] else rest)
                pages.append((own, " ".join(toks)))
            return pages

        def list_pages(sp, rows_idx):
            pages = []; per = int(rng.integers(8, 30))
            for s in range(0, len(rows_idx), per):
                own = set(); lines = [sp["title"]] + filler(rng, 4)
                for n in rows_idx[s:s + per]:
                    x = pop[n]
                    av = abs(x["amt"])
                    pfx = "▲" if x["amt"] < 0 else ""
                    row = [x["key"], date_str(rng, x["date"], 0) if sp["show"]["date"] else "", x["co"] if sp["show"]["co"] else "", f"{pfx}{av:,}" if sp["show"]["amt"] else "", x["desc"] if sp["show"]["desc"] else "", x["who"]]
                    row = [r for r in row if r]
                    if sp["split"]:
                        row = _split_interleave(rng, row)
                    lines.append(" ".join(row))
                    if "u" in x: own.add(x["u"])
                if scheme == "all": own.add(base_u)
                pages.append((own, "\n".join(lines)))
            return pages

        # ファイルへのまとめ方
        mode = str(rng.choice(["per_sample", "per_kind", "mixed"])); p_extra = float(rng.choice([0, 0.2, 0.6])); docs = []
        for ki, sp in enumerate(specs):
            if sp["layout"] == "list":
                rows = [n for n in range(n_pop) if n in sel or rng.random() < max(p_extra, 0.5) or scheme == "all"]; new_file(list_pages(sp, rows)); continue
            for n in range(n_pop):
                if n in sel or rng.random() < p_extra: docs.append((n, ki, doc_pages(pop[n], sp)))
        if mode == "per_sample":
            for n in sorted({d[0] for d in docs}): new_file([p for d in docs if d[0] == n for p in d[2]] + ([junk_page()] if rng.random() < 0.15 else []))
        elif mode == "per_kind":
            for ki in sorted({d[1] for d in docs}): new_file([p for d in docs if d[1] == ki for p in d[2]])
        else:
            rng.shuffle(docs); cut = max(1, len(docs) // int(rng.integers(1, 4)))
            for s in range(0, len(docs), cut): new_file([p for d in docs[s:s + cut] for p in d[2]])

    for _ in range(int(rng.integers(0, 4))): new_file([junk_page() for _ in range(int(rng.integers(1, 8)))])
    order = rng.permutation(len(files)); pages = []; own_all = []
    for fi in order:
        for k, (own, txt) in enumerate(files[fi]): pages.append({"file": f"f{fi}", "page": k + 1, "text": txt}); own_all.append(own)
    U = [{"pid": u["pid"], "unit": u["unit"], "fields": R.fields(u["unit"], {"raw": u["raw"]})} for u in units]
    rel = np.array([[ui in own for own in own_all] for ui in range(len(U))], bool)
    keep = rel.any(1)
    U = [u for u, k in zip(U, keep) if k]
    rel = rel[keep]
    # 単一クエリ検索モード(rel_free.py 相当): 1 単位だけを残し、時折 1 番目の項目を入れ替える
    if single_mode and len(U) > 0:
        pick = int(rng.integers(0, len(U)))
        u0 = dict(U[pick])
        fs0 = list(u0["fields"])
        if len(fs0) > 1 and rng.random() < 0.3:
            # 自由文クエリで日付や相手先が先頭に来るケースを模す
            rot = int(rng.integers(1, len(fs0)))
            fs0 = fs0[rot:] + fs0[:rot]
        u0["fields"] = fs0
        U = [u0]
        rel = rel[pick:pick + 1]
    return {"area": f"synth{seed}", "pages": pages, "units": U, "rel": rel, "procs": procs}


if __name__ == "__main__":
    import sys
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
        b = gen_batch(s); print("batch", s, "pages", len(b["pages"]), "units", len(b["units"]), "positives", int(b["rel"].sum()), "| rel pages per unit", np.bincount(b["rel"].sum(1))[:8].tolist())
        if s == 0:
            for u in b["units"][:4]: print("  unit", u["pid"], u["unit"], [(f[0], f[1]) for f in u["fields"]])
            for p in b["pages"][:3]: print("  page", p["file"], p["page"], p["text"][:230])
