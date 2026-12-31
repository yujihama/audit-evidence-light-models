"""Additional original Japanese strings with both natural and atypical contexts for narrow strokes."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .degrade import lost_glyphs
from .japanese import H, W, render

SAMPLES = 65536
SERIES = 86915291
DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NUMERALS = "一二三四五六七八九十"
GAPS = ("", "", "", "-", ":", ":", "・", "(", "/")
WORDS = (
    "一覧 一般 一時 一部 一人 一票 一件 一冊 一式 一番 一回 第一 一枚 統一 唯一 同一 均一 単一 一連"
    " 一行 一月 一日 一区 二部 二人 第二 二月 二行 二枚 二段 五月 十月 八月 六月 三年 八日"
    " 経理部 一次 工業 工事 加工 人口 入口 出口 小口 口数 入力 出力 動力 電力 水力 社内 日報"
    " 昨日 毎日 翌日 十年 学年 記事 分類 手帳 持出 予約 資材 実績 科目 記号 配送 車両 手続 仕入"
    " 製品 期首 帳簿 合算 日数 切手 広告 費目 午前 報告 出欠 消印 係名 営業中 作成 追加 最終"
).split()
KANA = (
    "ノート マーカー コピー ストア ニュース ニーズ シール データ アンケート リース カード"
    " コード ページ ルール センター エリア メール ロット カタログ スーパー トラック オーダー ソフト"
    " システム ネット サービス スケジュール ノルマ タクシー シート リスト メモ ログ パソコン レンタル"
).split()
CLASSES = (
    "一ー",
    "二ニ",
    "ソンシツ",
    "エ工",
    "口ロ",
    "力カ",
    "タ夕",
    "ヘへ",
    "八ハ",
    "ー一",
    "日目",
    "0OCQ",
    "6G89",
    "J」",
    "1I7",
    "23Z",
    ":・",
    ",.",
)


def compose(chars, rng, index):
    """Do not learn a spelling rule. Include visual counterexamples with independent neighbours."""

    def pick(alphabet, n):
        return "".join(rng.choices(alphabet, k=n))

    word = rng.choice(WORDS)
    kana = rng.choice(KANA)
    digits = pick(DIGITS, rng.randint(2, 6))
    code = pick(LETTERS, rng.randint(1, 4)) + rng.choice(["", "", "/", "-"]) + digits
    prefix = rng.choice([word, word, kana])
    if index % 13 < 4:
        mark = rng.choice(rng.choice(CLASSES))
        near = "一二ー三エニンロソ工口力カタ日月目" + LETTERS + DIGITS + ":.・,"

        def side():
            return rng.choice([pick(chars[60:], rng.randint(1, 6)), pick(near, rng.randint(1, 4)), word, kana])

        return side() + mark + side() + digits, "visual"
    if index % 13 < 7:
        amount = f"{rng.randrange(1, 10000000):,}"
        if rng.random() < 0.45:
            amount += "." + pick(DIGITS, rng.randint(1, 3))
        value = rng.choice(["", "", "", "+", "-"]) + amount + rng.choice(["円", "", ""])
        flavor = "amount"
    elif index % 13 < 9:
        # A long or short horizontal stroke may be inside, before or after a kana run.
        value = (
            rng.choice([word, kana, "第" + rng.choice(NUMERALS)]) + digits + rng.choice(["", "部", "行", "件"])
        )
        flavor = "mixed"
    elif index % 13 < 11:
        prefix = rng.choice(["一", "二", "十", "第" + rng.choice(NUMERALS)]) + rng.choice(WORDS)
        value = rng.choice([code, kana + digits, word + digits])
        flavor = "count"
    else:
        value = code
        flavor = "code"
    gap = rng.choice(GAPS)
    return prefix + gap + value + (")" if gap == "(" else ""), flavor


@lru_cache(maxsize=256)
def face(path, size):
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def print_line(path, text, rng):
    # Alternate our individual glyph renderer with a full string rendered at small native sizes.
    if rng.random() < 0.54:
        return render(path, text, rng)
    font = face(path, rng.choice((14, 16, 18, 20, 22, 24, 26, 28, 31, 34)))
    left, top, right, bottom = font.getbbox(text)
    pad = rng.randint(1, 4)
    w, h = right - left + 2 * pad, bottom - top + 2 * pad
    page = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(page)
    draw.text((pad - left, pad - top), text, font=font, fill=rng.randint(0, 30))
    boxes = []
    for i, c in enumerate(text):
        offset = pad - left + round(font.getlength(text[:i]))
        a, b, r, d = font.getbbox(c)
        boxes.append((max(0, offset + a), max(0, pad - top + b), min(w, offset + r), min(h, pad - top + d)))
    top_pad = rng.randint(0, 2)
    ht = H - top_pad - rng.randint(0, 2)
    wd = min(W - 10, max(5, round(w * ht / h * rng.uniform(0.87, 1.07))))
    x0 = rng.randint(1, min(10, W - wd))
    a = np.full((H, W), 255, np.uint8)
    a[top_pad : top_pad + ht, x0 : x0 + wd] = cv2.resize(
        np.asarray(page), (wd, ht), interpolation=cv2.INTER_AREA if h > ht else cv2.INTER_CUBIC
    )
    rects = np.rint(np.array(boxes) * [wd / w, ht / h, wd / w, ht / h]).astype(int)
    rects += [x0, top_pad, x0, top_pad]
    if lost_glyphs(a, 255 - a, rects):
        return None
    return a, rects
