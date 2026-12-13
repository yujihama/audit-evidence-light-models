#!/usr/bin/env python3
"""管理簿(横長の一覧表)のセルに似せた行画像を作る合成器。torch は使わない。

ねらい(issue #37): 行検出の枠が字にぴったり付くセルでは、切り抜きの高さ 32 画素のうち字が 26 画素ほどを占め、
右端に余白がないことも多い。軽い読み手はこの形で字を落とす(「営業推進部」→「営業推部」)・似た字に倒す
(「主」→「圭」、「千」→「手」、「ズ」→「ス」)ので、その形の行を学習に足す。

作る行は 4 帳票・Holdout-44・SmallCrush・issue #37 の管理簿の文字列そのものとは重ならないよう、
姓・名・部門・会社名の部品を組み合わせて作る(下の _EXCLUDE は管理簿に出てくる固有の並び)。
書体は FONT_DIR の OFL-1.1 / Apache-2.0 のものだけを使う。
"""
from __future__ import annotations

import unicodedata
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocr_pipe import _finish, _polar

_TR = {ord(c): "-" for c in "‐‑‒–—―−─━"}
_TR.update({ord("〇"): "○", ord("〜"): "~", ord("∼"): "~", ord("\\"): "¥"})
_CIRCLED = frozenset("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")

_SURNAMES = (
    "佐々木 山口 松本 木村 斎藤 山崎 阿部 池上 橋本 石川 前田 藤井 小川 後藤 村上 近藤 石井 坂本 遠藤 青木 "
    "西村 福田 太田 三浦 藤原 岡本 松田 中川 中野 原田 小野 竹内 金子 和田 中山 石田 上田 森田 柴田 酒井 "
    "工藤 横山 宮崎 宮本 内田 高木 安藤 谷口 大野 丸山 今井 河野 藤本 村田 武田 上野 杉山 増田 平野 大塚 "
    "千葉 久保 松井 小島 岩崎 桜井 野口 木下 菊地 佐野 大西 杉本 新井 浜田 菅原 市川 水野 小松 島田 古川"
).split()
_GIVEN = (
    "翔太 大輔 健 誠 学 浩 剛志 拓也 直人 樹 雄一 隆 陸斗 航平 恒一 智也 達也 和也 亮 修 "
    "美咲 香織 遥 沙也加 真由美 詩 千尋 恵 愛 陽菜 由紀 裕子 智子 直美 優 彩 瞳 綾 舞 薫 "
    "圭 主税 千里 干城 拓 柘植 剛 刷新 降 隆之 陸 進 準 辰雄 振一 態 無二 低 価 抵 貸 資 賃 素 索 真 直 値"
).split()
_DEPT_HEAD = (
    "営業 経理 財務 総務 人事 法務 情報システム 生産管理 品質保証 購買 物流 経営企画 内部監査 研究開発 海外事業 広報 "
    "営業推進 事業推進 業務推進 販売促進 主管 管理 統括 戦略 開発 設計 製造 技術 保守 運用 審査 資材 施設 安全衛生"
).split()
_DEPT_TAIL = "部 課 室 本部 グループ センター 部門 チーム 支店 事業部".split()
_CO_TAIL = (
    "システムズ ソリューションズ テクノロジーズ コンサルティング サービス ホールディングス ロジスティクス パートナーズ "
    "ネットワークス エンジニアリング データサービス ラボラトリーズ リサーチ ファイナンス インダストリーズ ブレーンズ ビジネス"
).split()
_HIRA_PAIRS = ("あおぞら", "かえで", "さくら", "ひかり", "みどり", "つばさ", "のぞみ", "あさひ", "いずみ", "わかば", "こだま", "はやぶさ", "すばる", "やまと")
_STATUS = (
    "進行中 完了 遅延 未着手 保留 中止 計画中 検収済 要対応 対応済 確認中 承認待ち 差戻し 継続 新規 更改 廃止 "
    "高 中 低 大 小 有 無 済 未 要 否 可 良 優 A B C S 〇 ○ × △ - 0 1 2 3"
).split()
_HEADERS = (
    "案件名 施策名 案件・施策名 主管部門 主担当者 副担当者 責任者 委託先 契約形態 契約番号 契約金額 開始予定日 終了予定日 "
    "検収予定日 年間予算 累計実績 累計額 進捗率 予算差異 予算消化率 備考 月次実績 月次実績・見込 優先度 重要度 リスク "
    "状態 区分 種別 準委任 請負 派遣 保守契約 ライセンス 単位:千円 単位:百万円 (千円) (税抜) (税込) 千円 百万円 "
    "合計 小計 平均 前年比 計画比 達成率 年間予算合計 年間累計合計 部門別サマリー 基準日 金額単位"
).split()
_CONFUSE = (
    "千手干于", "主圭王玉", "剛刷別削", "低価抵底", "陸隆降陵", "拓柘折析", "態無熊能", "素索紫", "貸資賃賀", "辰振震農",
    "直真値置", "進準推雄", "樹橋横構", "延廷建健", "航杭抗坑", "恒垣桓但", "香杏否査", "形刑型開", "約的釣灼", "間問闇聞",
    "円内丹", "合含令", "計訂討", "額顔頭",
)
_SYM_LINES = ("{a}÷{b}", "{a}×{b}", "{a}±{b}", "※{a}", "{a}※", "注)※{a}", "{a}〜{b}", "{a}→{b}", "({a}÷{b})×100", "※{a}は{b}", "{a}・{b}")
_NOUNS = (
    "累計額 年間予算 実績 見込 単価 数量 月次 予算列 合計 平均 進捗率 前年実績 当月 当期 残高 差異 計画値 上期 下期 "
    "4月 3月 9月 10月 第1四半期 第2四半期 通期 税抜 税込"
).split()
# issue #37 の管理簿に出てくる固有の並び。評価に使うので、合成の行には入れない。
_EXCLUDE = (
    "東都システムズ", "北辰データラボ", "サイバー盾", "あおば監査コンサル", "渡辺剛", "吉田直樹", "森遥香", "田中雄大", "山本拓海",
    "長谷川陸", "藤田航", "池田恒", "林沙織", "井上真帆", "清水健太", "佐藤健一", "岡田詩織", "小林誠",
)

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
_CMAP_CACHE: Dict[str, frozenset] = {}


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, int(size))
    fo = _FONT_CACHE.get(key)
    if fo is None:
        fo = ImageFont.truetype(path, int(size))
        _FONT_CACHE[key] = fo
    return fo


def font_supports(path: str, text: str) -> bool:
    cm = _CMAP_CACHE.get(path)
    if cm is None:
        from fontTools.ttLib import TTFont

        f = TTFont(path, fontNumber=0, lazy=True)
        cm = frozenset(f.getBestCmap().keys())
        _CMAP_CACHE[path] = cm
    return all(ord(c) in cm for c in text if not c.isspace())


def norm_label(s: str) -> str:
    """読み手の正解の書き方にそろえる(NFKC、〜→~、空白なし。①〜⑳ はそのまま)。"""
    out = []
    for ch in s.translate(_TR):
        out.append(ch if ch in _CIRCLED else unicodedata.normalize("NFKC", ch).translate(_TR))
    return "".join(c for c in "".join(out).replace("\\", "¥") if not c.isspace())


_KANA_WORDS = (
    "アーカイブ バックアップ サーバー データベース ネットワーク セキュリティ クラウド インフラ プロジェクト スケジュール マスター "
    "ワークフロー ダッシュボード レポート テンプレート ポータル メンテナンス ライセンス サポート ベンダー コスト リスク タスク プラン "
    "グループ ビジネス サービス マネジメント コンプライアンス ガバナンス アカウント パスワード アクセス ログイン モニタリング トラブル "
    "リリース テスト レビュー バージョン アップデート インストール ドキュメント マニュアル フォーマット チェック リスト ステータス "
    "スコープ フェーズ リソース コード エラー アラート ジョブ バッチ ファイル フォルダ メール システム ソフトウェア ハードウェア "
    "デバイス プリンター モバイル タブレット オフィス センター ロジック ロット メーカー カード ゼロトラスト マスキング ポリシー ルール "
    "プロセス フロー ツール パッケージ モジュール インターフェース ゲートウェイ ストレージ ディスク メモリ ケーブル ラベル シート "
    "パネル ボード ベース レベル モデル タイプ サンプル コピー ペーパー キャンペーン イベント セミナー ミーティング オペレーション "
    "トレーニング コンサル アドバイザリー リサーチ マーケティング ブランド チャネル パートナー カスタマー ユーザー メンバー スタッフ "
    "リーダー マネージャー ディレクター エンジニア デザイン テクノ グローバル ローカル デジタル スマート エコ グリーン ブルー"
).split()
# 形の似たカタカナと漢字(ロ/口、カ/力、エ/工、タ/夕、ニ/二、ハ/八、ー/一)。前後の字の種類だけで決めないよう、カタカナの語と漢字の語を並べる
_HOMO_KANJI = (
    "口座 口頭 窓口 人口 出口 入口 口径 力量 能力 電力 協力 出力 入力 工事 工場 加工 工数 工程 夕方 夕刻 二次 二重 二月 八月 八件 "
    "一式 一覧 統一 一部 一括 同一"
).split()
_HOMO_KANA = "ロット ロジック ロール カード カバー カタログ エラー エリア エコ タスク タイプ タグ ニーズ ハード ハブ メーカー データ".split()


def _kana_word(rng: np.random.Generator) -> str:
    return str(rng.choice(_KANA_WORDS))


def _homoglyph_line(rng: np.random.Generator) -> str:
    """カタカナの語と、形の似た字を含む漢字の語を、順番を変えて並べる。"""
    parts = [str(rng.choice(_HOMO_KANJI)), str(rng.choice(_HOMO_KANA if rng.random() < 0.6 else _KANA_WORDS))]
    if rng.random() < 0.5:
        parts.append(str(rng.choice(_HOMO_KANJI)))
    order = rng.permutation(len(parts))
    sep = str(rng.choice(["", "", "", "の", "・", "用", "別"]))
    return sep.join(parts[int(i)] for i in order)


def _num(rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.30:
        return f"{int(rng.integers(0, 990000)):,}"
    if r < 0.42:
        return str(int(rng.choice([0, 0, 0, 1, 2, 5, 10, 100, 1000])))
    if r < 0.55:
        return f"{int(rng.integers(1, 9999)) * 100:,}千円"
    if r < 0.67:
        return f"{rng.uniform(0, 120):.1f}%"
    if r < 0.80:
        y, m, d = int(rng.integers(2019, 2031)), int(rng.integers(1, 13)), int(rng.integers(1, 29))
        return str(rng.choice([f"{y}-{m:02d}-{d:02d}", f"{y}/{m:02d}", f"{y}/{m:02d}/{d:02d}", f"{y}年{m}月", f"R{y - 2018}.{m}.{d}"]))
    if r < 0.90:
        return f"{str(rng.choice(['PRJ', 'CTR', 'REQ', 'INV', 'KZ', 'AUD']))}-{int(rng.integers(19, 31))}-{int(rng.integers(1, 999)):03d}"
    return f"{str(rng.choice(['▲', '-', '+', '△']))}{int(rng.integers(1, 99999)):,}"


def ledger_text(rng: np.random.Generator, generic: Optional[Callable[[np.random.Generator], str]] = None) -> Tuple[str, str]:
    """(描く文字列, 正解) を返す。描く文字列には空白が入ることがある(姓と名の間など)。"""
    for _ in range(8):
        r = rng.random()
        if r < 0.17:
            sp = str(rng.choice(["", " ", " ", "　"]))
            raw = f"{str(rng.choice(_SURNAMES))}{sp}{str(rng.choice(_GIVEN))}"
        elif r < 0.30:
            raw = f"{str(rng.choice(_DEPT_HEAD))}{str(rng.choice(_DEPT_TAIL))}"
            if rng.random() < 0.25:
                raw = f"{raw}{str(rng.choice(['長', '別', '計', '(主管)', '担当']))}"
        elif r < 0.43:
            head = (_kana_word(rng) + (_kana_word(rng) if rng.random() < 0.3 else "")) if rng.random() < 0.6 else str(rng.choice(_HIRA_PAIRS)) + str(rng.choice(["監査", "会計", "税理", "総研", "商事"]))
            k2 = str(rng.choice(["北斗", "東和", "西都", "南星", "中央", "大成", "新光", "共栄", "日進", "辰巳", ""]))
            raw = f"{k2}{head}{str(rng.choice(_CO_TAIL))}"
            if rng.random() < 0.25:
                raw = (raw + "株式会社") if rng.random() < 0.5 else ("株式会社" + raw)
        elif r < 0.55:
            raw = str(rng.choice(_STATUS))
        elif r < 0.68:
            raw = str(rng.choice(_HEADERS))
            if rng.random() < 0.3:
                raw = f"{int(rng.integers(1, 9))}.{raw}" if rng.random() < 0.5 else f"{raw}({str(rng.choice(['千円', '%', '件', '日', '月']))})"
        elif r < 0.80:
            raw = _num(rng)
        elif r < 0.87:
            grp = str(rng.choice(_CONFUSE)).replace(" ", "")
            n = int(rng.integers(1, 4))
            ctx = str(rng.choice(["", "", "円", "部門", "管", "田", "川", "担当", "予算", "システム", "(", ")"]))
            raw = "".join(str(rng.choice(list(grp))) for _ in range(n))
            raw = (ctx + raw) if rng.random() < 0.5 else (raw + ctx)
        elif r < 0.93:
            raw = _homoglyph_line(rng)
        elif r < 0.97:
            raw = str(rng.choice(_SYM_LINES)).format(a=str(rng.choice(_NOUNS)), b=str(rng.choice(_NOUNS)))
        else:
            raw = generic(rng) if generic is not None else str(rng.choice(_HEADERS))
            raw = raw[: int(rng.integers(2, 12))]
        lab = norm_label(raw)
        if lab and not any(e in lab for e in _EXCLUDE):
            return raw, lab
    return "合計", "合計"


def render_ledger_crop(
    rng: np.random.Generator,
    c2i: Dict[str, int],
    jp_fonts: Sequence[str],
    gothic_fonts: Sequence[str],
    generic: Optional[Callable[[np.random.Generator], str]] = None,
    supports: Callable[[str, str], bool] = font_supports,
    font: Callable[[str, int], ImageFont.FreeTypeFont] = get_font,
) -> Tuple[np.ndarray, str, List[int]]:
    """セルの切り抜きに似せた 高さ 32 の行画像、正解、正解の番号列。"""
    raw, lab = "合計", "合計"
    for _ in range(6):
        raw, lab = ledger_text(rng, generic)
        if all(c in c2i for c in lab):
            break
    else:
        raw, lab = "合計", "合計"
    ids = [c2i[c] for c in lab]

    pool = gothic_fonts if rng.random() < 0.8 else jp_fonts
    fp = None
    for idx in rng.permutation(len(pool)):
        if supports(pool[int(idx)], raw):
            fp = pool[int(idx)]
            break
    if fp is None:
        fp = next((p for p in jp_fonts if supports(p, raw)), jp_fonts[0])
    fs = int(rng.integers(12, 24))
    ss = 2 if rng.random() < 0.5 else 1   # 2 倍で描いて縮める(PDF を画像にしたときの縁のにじみに似せる)
    fo = font(fp, fs * ss)
    sw = 1 if (rng.random() < 0.22 and ((ss == 2 and fs >= 14) or fs >= 19)) else 0   # 見出しの太字(細い字がつぶれない太さまで)

    inv = rng.random() < 0.10   # 色付きのバッジ(白い字)
    r_bg = rng.random()
    bg = int(rng.integers(244, 256)) if r_bg < 0.55 else int(rng.integers(205, 244))
    ink = int(rng.integers(8, 70))
    if inv:
        bg, ink = int(rng.integers(40, 140)), int(rng.integers(235, 256))
    elif rng.random() < 0.12:
        ink = int(rng.integers(70, 130))   # 色の字(灰色に直すと薄い)

    dummy = Image.new("L", (8, 8), bg)
    bb = ImageDraw.Draw(dummy).textbbox((0, 0), raw, font=fo, stroke_width=sw)
    tw, th = max(4, bb[2] - bb[0]), max(4, bb[3] - bb[1])
    M = 14 * ss
    im = Image.new("L", (tw + 2 * M, th + 2 * M), bg)
    ImageDraw.Draw(im).text((M - bb[0], M - bb[1]), raw, fill=ink, font=fo, stroke_width=sw, stroke_fill=ink)
    arr = np.asarray(im, dtype=np.uint8)
    if ss > 1:
        arr = cv2.resize(arr, (arr.shape[1] // ss, arr.shape[0] // ss), interpolation=cv2.INTER_AREA)
        tw, th, M = tw // ss, th // ss, M // ss
    if rng.random() < 0.35:
        arr = cv2.GaussianBlur(arr, (0, 0), float(rng.uniform(0.3, 0.75)))

    return _cell_cut(rng, arr, M, tw, th, fs, bg, inv, len(ids)), lab, ids


def _cell_cut(rng, arr, M, tw, th, fs, bg, inv, n_ids):
    """余白 M つきで描いた行 arr(インクの大きさ tw×th)を、行検出の枠に似せて切り、高さ 32 の切り抜きにする。"""
    # 行検出の枠に似せて、インクのまわりを少しだけ残して切る。右端は余白なし・1〜2 画素の食い込みもある。
    h_ink = max(th, 6)
    pt = int(round(h_ink * rng.uniform(0.0, 0.20))) + int(rng.integers(0, 2))
    pb = int(round(h_ink * rng.uniform(0.0, 0.20))) + int(rng.integers(0, 2))
    pl = int(round(fs * rng.uniform(0.0, 0.55))) if rng.random() < 0.8 else 0
    pr = int(round(fs * rng.uniform(0.0, 0.55))) if rng.random() < 0.62 else int(rng.integers(-1, 2))
    y0, y1 = max(0, M - pt), min(arr.shape[0], M + th + pb)
    x0, x1 = max(0, M - pl), min(arr.shape[1], M + tw + pr)
    cut = arr[y0:y1, x0:x1].copy()

    line_g = int(np.clip(bg + (-1 if not inv else 1) * int(rng.integers(35, 110)), 0, 255))
    if rng.random() < 0.22 and cut.shape[0] >= 12:   # セルの罫線の残り
        for side in rng.permutation(4)[: int(rng.integers(1, 3))]:
            if side == 0:
                cut[0, :] = line_g
            elif side == 1:
                cut[-1, :] = line_g
            elif side == 2 and pl >= 3:
                cut[:, 0] = line_g
            elif side == 3 and pr >= 3:
                cut[:, -1] = line_g
    if rng.random() < 0.3:
        cut = np.clip(cut.astype(np.float32) + rng.normal(0.0, float(rng.uniform(0.8, 3.0)), size=cut.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        ok, enc = cv2.imencode(".jpg", cut, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 90))])
        if ok:
            cut = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    crop32 = _finish(_polar(cut, "color"))
    min_w = max(24, 4 * n_ids + 8)
    if crop32.shape[1] < min_w:
        crop32 = cv2.resize(crop32, (min_w, 32), interpolation=cv2.INTER_CUBIC)
    return crop32


def render_icon_line(
    rng: np.random.Generator,
    c2i: Dict[str, int],
    jp_fonts: Sequence[str],
    gothic_fonts: Sequence[str],
    draw_icon: Callable[..., np.ndarray],
    generic: Optional[Callable[[np.random.Generator], str]] = None,
    supports: Callable[[str, str], bool] = font_supports,
    font: Callable[[str, int], ImageFont.FreeTypeFont] = get_font,
    mark: str = "",
) -> Tuple[np.ndarray, str, List[int]]:
    """字の行の中に、読み手が知らない絵記号(アイコン)を 1〜2 個はさんだ行。
    mark が空なら正解に絵記号を入れない(読み手は絵記号の場所で何も出さない)。mark="□" なら絵記号の場所の正解を □ にする(読み手が「読めない字がある」と出す。判定側が ■ にする)。
    draw_icon(rng, 高さ, ink=, bg=) -> 灰色の画像(commercial_icon_check.draw_procedural_icon)。"""
    parts: List[Tuple[str, str]] = []
    for _ in range(int(rng.integers(1, 3))):
        for _ in range(6):
            raw, lab = ledger_text(rng, generic)
            if all(c in c2i for c in lab) and len(lab) >= 2:
                break
        else:
            raw, lab = "合計", "合計"
        parts.append((raw, lab))
    lab_all = "".join(l for _, l in parts)[:30]
    if len(parts) == 2 and len(parts[0][1]) >= 30:
        parts = parts[:1]
    ids = [c2i[c] for c in lab_all]
    raw_all = "".join(r for r, _ in parts)
    pool = gothic_fonts if rng.random() < 0.8 else jp_fonts
    fp = next((pool[int(i)] for i in rng.permutation(len(pool)) if supports(pool[int(i)], raw_all)), None) or next((q for q in jp_fonts if supports(q, raw_all)), jp_fonts[0])
    fs = int(rng.integers(13, 24))
    fo = font(fp, fs)
    bg = int(rng.integers(244, 256)) if rng.random() < 0.6 else int(rng.integers(210, 244))
    ink = int(rng.integers(8, 70))

    def text_arr(raw: str) -> np.ndarray:
        dummy = Image.new("L", (8, 8), bg)
        bb = ImageDraw.Draw(dummy).textbbox((0, 0), raw, font=fo)
        im = Image.new("L", (max(4, bb[2] - bb[0]), max(4, bb[3] - bb[1])), bg)
        ImageDraw.Draw(im).text((-bb[0], -bb[1]), raw, fill=ink, font=fo)
        return np.asarray(im, dtype=np.uint8)

    def icon_arr() -> np.ndarray:
        ih = max(9, int(round(fs * rng.uniform(0.85, 1.2))))
        ic = np.asarray(draw_icon(rng, ih, ink=int(rng.integers(0, 110)), bg=bg), dtype=np.uint8)
        return ic if ic.ndim == 2 else ic[..., 0]

    # 絵記号の位置: 行頭 / 行末 / 字の間。字のかたまり(正解の順)はそのまま
    segs: List[np.ndarray] = []
    lab_left = lab_all
    texts = []
    text_labs: List[str] = []
    for raw, lab in parts:
        take = lab_left[: len(lab)]
        lab_left = lab_left[len(lab):]
        if take == lab:
            texts.append(text_arr(raw))
            text_labs.append(lab)
    if not texts:
        texts = [text_arr("合計")]
        text_labs = ["合計"]
        ids = [c2i[c] for c in "合計"]
        lab_all = "合計"
    mk = mark if (mark and mark in c2i) else ""
    seg_labs: List[str] = []
    pos = str(rng.choice(["head", "tail", "mid", "both"], p=[0.38, 0.27, 0.25, 0.10]))
    if pos in ("head", "both"):
        segs.append(icon_arr()); seg_labs.append(mk)
    for i, t in enumerate(texts):
        if i > 0 and pos == "mid":
            segs.append(icon_arr()); seg_labs.append(mk)
        segs.append(t); seg_labs.append(text_labs[i])
    if pos == "mid" and len(texts) == 1:
        segs.append(icon_arr()); seg_labs.append(mk)
    if pos in ("tail", "both"):
        segs.append(icon_arr()); seg_labs.append(mk)
    if mk:
        lab_all = "".join(seg_labs)
        ids = [c2i[c] for c in lab_all]
    H = max(a.shape[0] for a in segs)
    row = []
    for i, a in enumerate(segs):
        top = (H - a.shape[0]) // 2
        row.append(cv2.copyMakeBorder(a, top, H - a.shape[0] - top, 0, 0, cv2.BORDER_CONSTANT, value=bg))
        if i + 1 < len(segs):
            row.append(np.full((H, int(round(fs * rng.uniform(0.08, 0.4)))+1), bg, np.uint8))
    line = np.hstack(row)
    M = 14
    arr = cv2.copyMakeBorder(line, M, M, M, M, cv2.BORDER_CONSTANT, value=bg)
    if rng.random() < 0.35:
        arr = cv2.GaussianBlur(arr, (0, 0), float(rng.uniform(0.3, 0.75)))
    return _cell_cut(rng, arr, M, line.shape[1], H, fs, bg, False, len(ids)), lab_all, ids


if __name__ == "__main__":
    import os
    import sys

    fd = sys.argv[1]
    out = sys.argv[2]
    chars = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models/g4_clean_qat_int8/chars.txt"), encoding="utf-8").read()
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    fonts = sorted(os.path.join(fd, f) for f in os.listdir(fd) if f.lower().endswith((".ttf", ".otf")))
    goth = [p for p in fonts if any(g in os.path.basename(p) for g in ("NotoSansJP", "BIZUDGothic", "BIZUDPGothic", "MPLUS1p", "ZenKakuGothicNew", "IBMPlexSansJP", "Kosugi", "SawarabiGothic"))]
    rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    def _demo_icon(rng, h, ink=0, bg=255):
        a = np.full((h, h), bg, np.uint8)
        cv2.circle(a, (h // 2, h // 2), h // 2 - 1, int(ink), -1 if rng.random() < 0.5 else 2, lineType=cv2.LINE_AA)
        return a
    rows = [render_ledger_crop(rng, c2i, goth, goth) for _ in range(24)] + [render_icon_line(rng, c2i, goth, goth, _demo_icon) for _ in range(16)]
    W = max(r[0].shape[1] for r in rows)
    sheet = np.vstack([np.pad(cv2.copyMakeBorder(r[0], 2, 2, 0, 0, cv2.BORDER_CONSTANT, value=128), ((0, 0), (0, W - r[0].shape[1])), constant_values=128) for r in rows])
    cv2.imwrite(out, sheet)
    sys.stdout.reconfigure(encoding="utf-8")
    print(" / ".join(r[1] for r in rows))
