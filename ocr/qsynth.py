"""クエリを分けるモデル(qsplit)の学習用に、自由な文のクエリと、その中の「照合に使う語」の位置・種類を合成する。検証データは使わない(語も言い回しも、ここで組み立てたもの)。
  種類: id(番号・コード)/ date(日付・年月)/ amt(金額)/ name(取引先・人・部署・品名・件名など固有の語)/ doc(文書・証跡の名前)。それ以外の字(助詞、つなぎの言葉、項目の見出し、依頼の言い回し)は「語ではない」。
  sample(rng) → (文, [(開始, 終了, 種類)])"""
import numpy as np
import ocrsynth as S
G = S.G; TYPES = ["id", "date", "amt", "name", "doc"]
DOC_A = ["与信限度額", "売上", "仕入", "在庫", "棚卸", "実地棚卸", "工事", "品質", "設備", "人事", "経費", "支払", "入金", "受注", "発注", "出荷", "検収", "返品", "値引", "単価", "契約", "見積", "請求", "適格請求", "納品", "原価", "予算", "固定資産", "アクセス権", "ユーザ", "ネットワーク", "ジョブ", "障害", "変更", "リリース", "脆弱性", "バックアップ", "マスタ", "連携", "月次", "日次", "年次", "特別採用", "不適合", "是正処置", "検査", "出来高", "進捗", "作業", "勤怠", "稟議", "承認", "残高", "債権", "債務", "仕訳", "決算", "安全パトロール", "教育訓練", "委託先", "取引先", "職務権限", "決裁権限", "請求明細", "請求計算", "信用調査", "売上取消", "変更管理", "内部監査", "監査役監査", "内部統制評価"]
DOC_B = ["申請書", "報告書", "一覧", "一覧表", "管理表", "管理票", "記録", "記録票", "立会記録票", "台帳", "確認表", "確認書", "通知書", "明細", "明細書", "伝票", "票", "ログ", "実行ログ", "画面の写し", "設計書", "機能設計書", "構成図", "計画書", "結果報告書", "チェックリスト", "照合表", "集計表", "依頼書", "指示書", "証明書", "議事録", "決議録", "抜粋", "定款抜粋", "契約書", "見積書", "注文書", "請求書", "納品書", "受領書", "受付書", "検収書", "領収書", "証憑", "日報", "月報", "予算書", "査定表", "評価表", "試算表", "棚卸表", "定義画面", "変更申請書", "設定・変更申請書", "レビュー記録", "対応管理表", "データ", "規程", "マスタ", "委任届", "変更履歴"]
ITEMS = ["ベアリング", "カップリング", "タイミングベルト", "ボールねじ", "リニアガイド", "Oリング", "モータ", "シリンダ", "センサ", "コンベヤ", "ギヤボックス", "インバータ", "バルブ", "フィルタ", "ポンプ", "シャフト", "ブラケット", "ハーネス", "基板", "空調機", "ダクト", "配管", "搬送設備", "自動倉庫", "サーバ", "ルータ", "ライセンス"]
WORKS = ["据付工事", "増設工事", "更新工事", "改修工事", "保守点検", "定期点検", "修理", "移設", "導入", "入替"]
PLACES = ["第1工場", "第2工場", "本社", "物流センター", "東京支店", "大阪営業所", "名古屋工場", "倉庫A", "A-3", "B棟", "北関東ロジ"]
DEPTS = ["経理課", "情報システム課", "総務部", "営業1課", "営業2課", "購買課", "製造課", "品質保証課", "工事部", "生産管理課", "物流課", "資材課", "監査室", "財務経理部"]
LABELS = {
    "id": ["番号", "申請番号", "受注番号", "発注番号", "出荷番号", "伝票番号", "管理番号", "請求番号", "検収番号", "承認番号", "登録番号", "適格請求書登録番号", "口座番号", "ファイリングシリアル", "シリアル", "ロット", "コード", "品番", "工事番号", "記録番号", "UUID", "SHA256", "ハッシュ", "No", "ID", "サンプル"],
    "date": ["日付", "申請日", "発生日", "計上日", "納期", "実施日", "対象月", "期間", "支払日", "検収日", "発行日", "提出日"],
    "amt": ["金額", "金額(税抜)", "合計", "合計金額", "請求額", "支払額", "限度額", "税込金額", "報酬上限額"],
    "name": ["取引先", "担当者", "申請者", "承認者", "部署", "品名", "件名", "仕入先", "得意先", "起票者", "工事名", "対象", "相手先"],
    "doc": ["証跡", "証憑", "書類", "文書", "資料", "帳票"],
}
OPEN = ["", "", "", "監査手続で", "監査手続のため", "内部監査のため", "サンプルの確認で", "確認したいのですが", "すみません、", "至急で", "次の条件で", "先日の件で", "テストのために", "照合したいので", "期末の手続として", "該当ページを探しています。"]
CLOSE = ["", "", "を探して", "を探しています", "を見せて", "はどこにありますか", "を確認したい", "を出してください", "を出して", "が見たい", "はありますか", "のページを教えて", "のページを出して", "に該当するページを出してください", "該当するページを出してください", "に該当するものを抽出して", "をお願いします", "はどのファイルですか", "に当たる証跡を探してほしい", "に当たるものを探しています", "を特定して", "を突き合わせたい", "の原本を確認したい", "はどれ", "はどれですか", "について教えてください", "を確認したいので、該当するページを出してください"]
JOIN = ["の", "の", "、", "で", "に関する", "についての", "について", "と", "や", "および", "、それと", "で、", "かつ", "に対応する", "が載っている", "が書かれた", "を含む", "分の", "付の", "宛の", "からの", "における", "のうち", " ", " ", "/", "・"]
PRE = {"id": ["", "", "", "番号", "No.", "ID ", "ID:", "UUID ", "SHA256 ", "登録番号 ", "コード", "対象は"], "date": ["", "", "", "日付が", "期間は"], "amt": ["", "", "金額", "合計"], "name": ["", "", "", ""], "doc": ["", "", "", ""]}
POST = {"id": ["", "", "", "番", "の件", "の分"], "date": ["", "", "", "分", "付", "時点", "の", "頃", "度", "支払", "締め", "の件で"], "amt": ["", "", "", "の", "分", "相当", "(税抜)", "(税込)"], "name": ["", "", "", "様", "さん", "宛", "向け", "の件", "担当"], "doc": ["", "", "", "など", "等", "一式", "の写し", "(控)", "(最新版)"]}
L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
HEX = "0123456789abcdef"
HOMO = "0O1IlB8S5Z2Q"
CIRCLED = [chr(0x2460 + i) for i in range(20)]
ID_KANJI = ["発", "受", "注", "伝", "請", "契", "品", "整"]
IOQ_PRE = ["INV", "ITGC", "IT", "IC", "ID", "ORD", "OP", "QA", "QTR", "AUD", "FILE", "ARCH", "VCH", "JNL", "CAM", "CTR", "PAY", "BNK", "AST", "INVCNT", "DIFF", "BIND", "GOV", "LOT", "SRV", "FA"]


def _id(rng):
    k = int(rng.integers(0, 30))
    d = lambda n: "".join(str(int(rng.integers(0, 10))) for _ in range(n))
    a = lambda n: "".join(rng.choice(list(L), n))
    hx = lambda n: "".join(rng.choice(list(HEX), n))
    hm = lambda n: "".join(rng.choice(list(HOMO), n))
    ioq = lambda: str(rng.choice(IOQ_PRE))
    return [
        lambda: a(2) + d(4) + "-" + d(4),
        lambda: a(1) + "-" + d(int(rng.integers(2, 5))),
        lambda: a(2) + "-" + d(4) + "-" + d(3),
        lambda: "No." + d(int(rng.integers(1, 4))),
        lambda: a(1) + d(4),
        lambda: a(2) + d(int(rng.integers(2, 7))),
        lambda: a(3) + d(2),
        lambda: str(rng.choice(list("SIQAB"))) + str(int(rng.integers(1, 99))),
        lambda: a(2) + "-" + d(3),
        lambda: d(int(rng.integers(5, 11))),
        lambda: a(2) + d(2) + "-" + d(3) + "-" + a(1),
        lambda: "#" + d(int(rng.integers(2, 5))),
        lambda: str(rng.choice(ID_KANJI)) + d(2) + "-" + d(4),
        lambda: ioq() + "-" + d(4) + "-" + d(4),
        lambda: ioq() + "-" + d(4) + "-" + hm(4),
        lambda: "#" + ioq() + "-" + d(int(rng.integers(2, 4))),
        lambda: "#" + a(int(rng.integers(1, 5))) + d(int(rng.integers(2, 4))),
        lambda: ioq() + "-" + d(4) + "-Q" + str(int(rng.integers(1, 5))) + "-" + d(2),
        lambda: ioq() + "-" + d(4) + "-Q" + str(int(rng.integers(1, 5))) + "-" + hm(3),
        lambda: a(int(rng.integers(4, 7))) + "-" + d(4) + "-" + hm(4) + ("-" + hm(2) if rng.random() < 0.5 else ""),
        lambda: a(int(rng.integers(2, 5))) + "-" + hm(4) + "-" + hm(4) + ("-" + hm(2) if rng.random() < 0.5 else ""),
        lambda: "T" + d(13),
        lambda: f"{hx(8)}-{hx(4)}-{hx(4)}-{hx(4)}-{hx(12)}",
        lambda: hx(64),
        lambda: "Q" + str(int(rng.integers(1, 5))) + "-" + str(int(rng.integers(1, 20))),
        lambda: hm(4),
        lambda: str(rng.choice(["普通", "当座"])) + " " + d(7),
        lambda: str(rng.choice(["議題", "項目", "注"])) + str(rng.choice(CIRCLED)),
        lambda: ioq() + "-" + d(3),
        lambda: a(3) + "-" + d(4) + "-" + a(1) + d(3),
    ][k]()


def _date(rng):
    y, m, d = int(rng.integers(2019, 2028)), int(rng.integers(1, 13)), int(rng.integers(1, 29)); k = int(rng.integers(0, 14))
    return [f"{y}/{m:02d}/{d:02d}", f"{y}/{m}/{d}", f"{y}年{m}月{d}日", f"{y}年{m}月", f"{y}年{m:02d}月", f"{y}-{m:02d}-{d:02d}", f"{y}.{m:02d}.{d:02d}", f"令和{y - 2018}年{m}月{d}日", f"令和{y - 2018}年{m}月", f"R{y - 2018}.{m}.{d}", f"{m}月{d}日", f"{y}/{m:02d}", f"{y}年{m}月度", f"{str(y)[2:]}.{m}.{d}"][k]


def _amt(rng):
    v = int(10 ** rng.uniform(3, 8.3)); v = v // int(rng.choice([1, 10, 100, 1000])) * int(rng.choice([1, 10, 100, 1000])) if rng.random() < 0.6 else v; k = int(rng.integers(0, 7)); sg = "-" if rng.random() < 0.08 else ""
    return [f"{sg}{v:,}円", f"¥{v:,}", f"{sg}{v:,}", f"{sg}{v}円", f"{v:,}円", f"\\{v:,}", f"{max(v // 10000, 1)}万円"][k]


def _with_corp(rng, c):
    r = rng.random()
    if r < 0.45: return "株式会社" + c
    if r < 0.70: return c + "株式会社"
    if r < 0.80: return "有限会社" + c
    if r < 0.85: return "(株)" + c
    return c


def _name(rng):
    k = rng.random(); sur = lambda: str(rng.choice(G.SUR))
    if k < 0.12: return _word(rng) + (" " + _word(rng) if rng.random() < 0.3 else "") + (str(rng.choice(WORKS)) if rng.random() < 0.2 else "")
    if k < 0.36:
        c = G.company(rng).replace("株式会社", "").replace("有限会社", "")
        if rng.random() < 0.35 or not c:
            c = "".join(rng.choice(S.KANJI1, int(rng.integers(2, 5)))) + str(rng.choice(G.CO_SUF))
        return _with_corp(rng, c)
    if k < 0.48: return sur() + (" " if rng.random() < 0.5 else "") + "".join(rng.choice(S.GIVEN, int(rng.integers(1, 3)))) if hasattr(S, "GIVEN") and rng.random() < 0.6 else sur()
    if k < 0.58: return str(rng.choice(DEPTS)) + (" " + sur() if rng.random() < 0.3 else "")
    if k < 0.74: it = str(rng.choice(ITEMS)); return (_id(rng) + " " if rng.random() < 0.25 else "") + it + (" " + "".join(rng.choice(list(L), 2)) + str(int(rng.integers(10, 999))) if rng.random() < 0.3 else "")
    if k < 0.88: return (G.company(rng).replace("株式会社", "") + " " if rng.random() < 0.4 else "") + str(rng.choice(PLACES)) + " " * int(rng.random() < 0.5) + str(rng.choice(ITEMS)) + str(rng.choice(WORKS))
    if k < 0.94: return str(rng.choice(["印紙税法第二号文書", "印紙税法第一号文書", "会社法第三百八十一条", "収入印紙貼付欄", "消印割印必至"]))
    return str(rng.choice(PLACES))


KATA = list("アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワンガギグゲゴザジズゼゾダデドバビブベボパピプペポーッャュョ")


def _word(rng):
    """見たことのない名詞(漢字 2〜4 字、またはカタカナ 3〜7 字)。知っている語だけを覚えないように混ぜる。"""
    return "".join(rng.choice(S.KANJI1, int(rng.integers(2, 5)))) if rng.random() < 0.6 else "".join(rng.choice(KATA, int(rng.integers(3, 8))))


def _doc(rng):
    k = rng.random()
    if k < 0.22: return _word(rng) + (_word(rng) if rng.random() < 0.3 else "") + str(rng.choice(DOC_B))
    if k < 0.70: return str(rng.choice(DOC_A)) + str(rng.choice(DOC_B))
    if k < 0.82: return str(rng.choice(DOC_A)) + " " + str(rng.choice(DOC_B))
    if k < 0.92: return str(rng.choice(DOC_B[13:]))
    return str(rng.choice(DOC_A)) + str(rng.choice(DOC_A)) + str(rng.choice(DOC_B))


GEN = {"id": _id, "date": _date, "amt": _amt, "name": _name, "doc": _doc}


def sample(rng):
    """→ (文, [(開始, 終了, 種類)])"""
    nd = int(rng.choice([0, 1, 1, 1, 2, 3])); nv = int(rng.choice([0, 1, 1, 2, 2, 3, 4, 5])); kinds = ["doc"] * nd + [str(rng.choice(["id", "id", "date", "amt", "name", "name"])) for _ in range(nv)]
    if not kinds: kinds = ["doc"]
    # 括弧で複数項目をまとめる書き方など多様な合成文を生成する(検証テンプレートは使わない)
    o = rng.permutation(len(kinds)) if rng.random() < 0.7 else np.arange(len(kinds)); kinds = [kinds[i] for i in o]; text = str(rng.choice(OPEN)); spans = []; listy = rng.random() < 0.25   # 「見出し: 値」を並べる書き方
    paren_grp = (not listy) and len(kinds) >= 3 and rng.random() < 0.15
    pg_start = int(rng.integers(1, len(kinds) - 1)) if paren_grp else -1
    for n, t in enumerate(kinds):
        if n:
            if paren_grp and n == pg_start: text += "("
            elif paren_grp and n > pg_start: text += "、"
            else: text += (str(rng.choice(["、", " ", "/", "。", ",", "\n"])) if listy else str(rng.choice(JOIN)))
        if not paren_grp and (listy or rng.random() < 0.2): text += str(rng.choice(LABELS[t])) + str(rng.choice([":", ":", "は", "が", " ", "=", "→"]))
        elif not paren_grp: text += str(rng.choice(PRE[t]))
        v = GEN[t](rng)
        if rng.random() < 0.12: v = v.translate(str.maketrans("0123456789/-", "０１２３４５６７８９／－"))   # 全角
        q = str(rng.choice(["「」", "『』", "()", "\"\"", "【】"])) if (not paren_grp and rng.random() < 0.08) else ""
        text += q[:1]; spans.append((len(text), len(text) + len(v), t)); text += v + q[1:] + (str(rng.choice(POST[t])) if not (listy or paren_grp) else "")
    if paren_grp: text += ")"
    text += str(rng.choice(CLOSE)) + str(rng.choice(["", "", "。", "?", "?", "!", " "]))
    return text, spans


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for _ in range(14): t, sp = sample(rng); print(repr(t), [(t[a:b], k) for a, b, k in sp])
