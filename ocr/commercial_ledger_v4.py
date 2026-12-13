#!/usr/bin/env python3
"""管理簿のセル向けの追加学習(Ledger-v4)。3 つの読み手を今の重みから続けて学習する。

  Stage 1: models/g4_clean_qat_int8        (commercial)
  Stage 2: models/g3f_clean_lite_p70       (commercial_lite。Stage 1 の読み手から蒸留)
  Stage 3: models/g3f_clean_lite_p70_int8  (commercial_lite_int8)

学習の手順そのもの(今の読みを保つ蒸留、量子化、候補の選び方)は commercial_crush_v3.py をそのまま使い、
「小さい字・つぶれた字」の行の半分を、ledger_synth.py が作る管理簿のセルの行に置き換える。
今の重みは丸数字の行をすでに学習済みなので、丸数字の初期化(バイアスの持ち上げ)は行わない。

使い方:
  FONT_DIR=/path/to/fonts_free python3 commercial_ledger_v4.py OUT_DIR [--g4-steps 2200] [--lite-steps 4200] [--lite-qat-steps 2000] [--ledger-share 0.5] [--icon-share 0.2] [--smoke]
  --g4-steps 0 にすると、commercial の読み手は変えずに lite の 2 つだけを学習する(2026-12-14 の採用版はこの形)。
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_crush_v3 as C3
import commercial_icon_check as IC
import commercial_qat_v2 as CQV2
import commercial_synth as CS
import ledger_synth as LS


def install(ledger_share: float = 0.5, icon_share: float = 0.2, icon_mark: str = "") -> None:
    """commercial_crush_v3 の行の作り方を、管理簿のセルの行を混ぜるものに差し替える。"""
    orig_render = C3._render_small_or_crushed_crop
    orig_warm = C3._warmstart_circled_head_rows

    def generic(rng):
        return CS.rand_line_clean(rng, p_code=0.3)

    def render(rng, c2i, jp_fonts, gothic_fonts, force_mode: str = ""):
        # 学習の行(force_mode なし)は ledger_share の割合で、確認用の行(force_mode あり)は 40% を管理簿のセルにする
        if rng.random() < (0.40 if force_mode else ledger_share):
            if icon_share > 0 and rng.random() < icon_share:
                # 知らない絵記号をはさんだ行(正解に絵記号は入れない)。絵記号を字に当てはめないように教える
                return LS.render_icon_line(
                    rng, c2i, jp_fonts, gothic_fonts, IC.draw_procedural_icon, generic=generic,
                    supports=CQV2._font_supports_text, font=CQV2._get_font, mark=icon_mark,
                )
            return LS.render_ledger_crop(
                rng, c2i, jp_fonts, gothic_fonts, generic=generic,
                supports=CQV2._font_supports_text, font=CQV2._get_font,
            )
        return orig_render(rng, c2i, jp_fonts, gothic_fonts, force_mode=force_mode)

    def warm(W_base, b_base, chars, bias_lift: float = 10.0):
        return orig_warm(W_base, b_base, chars, bias_lift=0.0)

    C3._render_small_or_crushed_crop = render
    C3._warmstart_circled_head_rows = warm


def main() -> int:
    ap = argparse.ArgumentParser(description="Ledger-v4: fine-tune the 3 commercial readers on ledger-cell style lines.")
    ap.add_argument("out_dir")
    ap.add_argument("--g4-steps", type=int, default=2200)
    ap.add_argument("--lite-steps", type=int, default=4200)
    ap.add_argument("--lite-qat-steps", type=int, default=2000)
    ap.add_argument("--ledger-share", type=float, default=0.5)
    ap.add_argument("--icon-share", type=float, default=0.2, help="管理簿の行のうち、知らない絵記号をはさんだ行の割合")
    ap.add_argument("--icon-mark", default="", help="絵記号の場所の正解にする字(空 = 何も出さない、□ = 読めない字として出す)")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    install(args.ledger_share, args.icon_share, args.icon_mark)
    C3.train_crush_v3(
        out_root=os.path.abspath(args.out_dir),
        g4_steps=10 if args.smoke else args.g4_steps,
        lite_steps=12 if args.smoke else args.lite_steps,
        lite_qat_steps=10 if args.smoke else args.lite_qat_steps,
        bs_clean=8 if args.smoke else 24,
        bs_crush=8 if args.smoke else 24,
        bs_replay=6 if args.smoke else 24,
        bs_blank=4 if args.smoke else 8,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
