#!/usr/bin/env python3
"""100% Commercial-Clean Complementary Specialist Line Reader (`models/comp_clean`) Trainer & Exporter.

Strict Commercial-Clean Lineage Guarantees:
  - Fonts: ONLY the 38 SIL OFL-1.1 / Apache-2.0 open fonts in `FONT_DIR` (`ocr/free_fonts.py`),
    verified at startup via `CS.verify_clean_lineage()`. ZERO Windows/Office system fonts.
  - Real Data: ONLY `ocr/demo_samples/*` detector crops + verified permissive pools in `prep_clean.pkl`
    (`EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc`), verified via `CS.assert_clean_keys()`.
    ZERO `u_ir`, `u_rvl`, `u_jdoc`, `wordfreq`, Wikipedia, or non-permissive corpora.
  - Base Checkpoint: Initialized ONLY from 100% commercial-clean `models/h1_clean` (2px-stride
    `LineNetClean(w=2.0, emb=192)`, trained from-scratch `g3f_clean`), expanding its head to
    `COMP_CLEAN_CHARS` (all 3,459 `clean_v3` chars + open-font-verified traditional/document glyphs).
  - Rule-Zero: Trained for 100% rule-free CTC inference (`read.fixes == []`, `chk_norule.py` passes).

Complementary Specialization (designed to pair with fast INT8 `g4_clean_qat_int8`):
  1. Thin-stroke Mincho/Serif small-point (8..14px) anti-aliased PDF rasterization + stroke thinning.
  2. Copier toner-fade, spatial illumination dropout, and horizontal streak degradation (`copyfx`).
  3. FAX adaptive-threshold bilevel crush + salt-and-pepper noise (`fax`) without rare-kanji prior shift.
  4. Defocus blur + low-res downsampling + aggressive JPEG compression (`Q=14..32`).
  5. Mixed CJK + mixed-case / italic-sheared Latin technical headers & `0/O`, `1/I` identifiers.
  6. Open handwriting fonts (`KleeOne`, `Yomogi`, `YujiSyuku`, `ZenKurenaido`) + red/blue seal bleed + blank borders.

Usage:
  FONT_DIR=/path/to/fonts_free python3 ocr/commercial_comp.py --out-dir ocr/models/comp_clean --steps 3600
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import pickle
import sys
import time
import unicodedata
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnx
from onnx import numpy_helper as nh
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("EXCLUDE_POOLS", "u_ir,u_rvl,u_jdoc")

import commercial_line as CL
import commercial_lite_v2 as CLV2
import commercial_qat_v2 as CQV2
import commercial_synth as CS
import distill_net as D
import free_fonts
import noisesynth as NS
from ocr_pipe import LineReader, _finish

S = CS.S

CIRCLED_CHARS = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
CIRCLED_SET = frozenset(CIRCLED_CHARS)
LIGATURE_CANDIDATES = "㈱㈲㈳㈴㈵㈶㈹㈻㈼㈽㍾㍽㍼㍻㋿⑴⑵⑶⑷⑸⑹⑺⑻⑼⑽⑾⑿"
COMP_EXTRA_CANDIDATES = "錢鐵“”《》〈〉『』〔〕±×÷§¶" + LIGATURE_CANDIDATES
PRESERVE_NO_NFKC = CIRCLED_SET | frozenset(COMP_EXTRA_CANDIDATES)

# Combinatorial everyday administrative / academic / audit vocabulary blocks
# (100% code-authored building blocks, strictly disjoint from benchmark sentences, zero wordfreq)
_ROLE_TITLES: Tuple[str, ...] = (
    "大学教授", "客員教授", "准教授", "名誉教授", "大学院教授", "法学部教授", "経済学部教授", "商学部教授",
    "部会長", "委員長", "臨時委員", "専門委員", "幹事", "公認会計士", "常任監査役", "社外監査役",
    "代表取締役社長", "代表執行役社長", "執行役副社長", "専務取締役", "常務執行役員", "内部監査室長",
)
_ORG_STEMS: Tuple[str, ...] = (
    "東京", "一橋", "京都", "早稲田", "慶應", "法政", "明治", "中央", "青山", "神戸", "大阪", "東北",
    "新日本", "野村", "大和", "三菱", "三井", "住友", "東洋", "第一", "中央", "日本", "国際", "総合",
)
_ORG_TYPES: Tuple[str, ...] = (
    "大学", "大学院", "研究所", "機構", "審議会", "委員会", "アセットマネジメント", "ホールディングス",
    "システムズ", "製鐵", "製鉄", "商事", "電機", "銀行", "証券", "監査法人", "コンサルティング",
)
_SURNAMES: Tuple[str, ...] = (
    "佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村", "小林", "加藤",
    "吉田", "山田", "佐々木", "山口", "松本", "井上", "木村", "林", "斎藤", "清水",
    "大田", "太田", "柴田", "安藤", "岩原", "竹内", "長友", "銭高", "関", "荒谷",
)
_GIVENNAMES: Tuple[str, ...] = (
    "英義", "進二", "裕子", "紳作", "拓美", "哲夫", "一善", "佐和子", "英資", "健一",
    "美咲", "誠", "恒一", "裕介", "彩花", "浩二", "直樹", "真由美", "隆", "陽子",
)

# Contrastive everyday vs rare-audit kanji compounds (eliminates rare-kanji prior-shift hallucinations)
_CONTRAST_COMPOUNDS: Tuple[str, ...] = (
    "制度が開始されます", "運用を開始した", "受付開始日時", "承認閾値の設定", "閾値超過アラート",
    "仕入税額控除の要件", "控除対象外消費税", "数値捏造の防止", "データ捏造検知",
    "適格請求書発行事業者", "課税事業者と免税事業者", "納品証憑の原本確認", "外部証憑との突合",
    "一定の事項が記載された書類", "記載内容の照合", "帳簿と実地数量の齟齬", "認識の齟齬を解消",
    "売手の留意点と買手の留意点", "実務上の留意事項", "監査上の審査要点", "ログ改竄防止措置", "決裁稟議書の承認",
    "課税資産の譲渡等", "債権譲渡契約", "規約に謳う保全義務", "複数税率に対応した方式",
    "原則として保存が必要", "例外規定と原則処理", "発注側と受注側の確認", "適格請求書等保存方式",
    "インボイス制度の登録申請", "インボイス発行事業者の義務", "バックアップとパラメータ設定",
    "ペナルティ条項とリベート計算", "ポータル権限とパスワード管理", "ベースラインと処理ペース",
    "処理の流れを図1に示す", "システムの概要を表2に示す", "同じシーンを2台のカメラで撮影",
    "モジュール(右上点線枠内)と対話処理", "動画像情報を受け取って言語表現を生成",
    "株式会社銭高組", "新日本製鐵株式会社", "(平成19年2月15日現在)", "(令和8年12月18日現在)",
    "企業会計審議会内部統制部会", "企業統治と情報開示", "サイバー攻撃の脅威と対策", "プロンプトインジェクション攻撃",
    "不正侵入を手助けするリクエスト", "外部由来の危険なデータで汚染されない配慮", "そこに含まれる情報の一部を変換",
    "AIコンパニオンアプリの基盤", "サプライチェーンや委託先を狙った攻撃", "野村アセットマネジメント㈱執行役社長",
    "新日本製鐵㈱常任監査役", "大和証券㈱監査役", "⑴適格請求書等の保存⑵帳簿の記載⑶登録番号の確認",
)

_EN_ACADEMIC_TOKENS: Tuple[str, ...] = (
    "The", "25th", "Annual", "Conference", "of", "the", "Japanese", "Society", "for",
    "Artificial", "Intelligence", "Information", "Processing", "Journal", "Transactions",
    "System", "Architecture", "Evaluation", "Document", "Recognition", "PointGrey",
    "SwissRanger", "Bumblebee2", "OAuth2.0", "ISO-27001", "REST-API", "SHA256", "2011", "2026",
)


def norm_keep_circled(s: str) -> str:
    out: List[str] = []
    for ch in s:
        if ch in PRESERVE_NO_NFKC:
            out.append(ch)
        else:
            out.append(unicodedata.normalize("NFKC", ch))
    return "".join(out)


def build_comp_charset(font_dir: str) -> str:
    base = CS.build_clean_v3_chars()
    core = base[:-1] if base.endswith(S.OTHER) else base
    seen = set(core) | {S.OTHER}
    # Verify every extra glyph is genuinely supported by at least 2 open fonts in FONT_DIR
    jp_raw, _, _ = free_fonts.listing(font_dir)
    fpaths = [p for p, _ in jp_raw]
    added = []
    for ch in COMP_EXTRA_CANDIDATES:
        if ch in seen:
            continue
        n_sup = sum(1 for fp in fpaths if CQV2._font_supports_text(fp, ch))
        if n_sup >= 2:
            added.append(ch)
            seen.add(ch)
    return core + "".join(added) + S.OTHER


def _load_permissive_pool_texts(prep_pkl: str, c2i: Dict[str, int]) -> List[str]:
    if not prep_pkl or not os.path.isfile(prep_pkl):
        return []
    teach = pickle.load(open(prep_pkl, "rb"))
    CS.assert_clean_keys(teach.keys())
    texts: List[str] = []
    seen = set()
    for k, v in teach.items():
        tm = v.get("tm")
        for idx, (sc, tx) in enumerate(zip(v.get("s", []), v.get("t", []))):
            if not tx or not tx.strip():
                continue
            ok = (sc >= 0.95) if tm is None else (sc >= 0.75 and norm_keep_circled(tx) == norm_keep_circled(tm[idx]))
            if not ok:
                continue
            cl = "".join(c for c in norm_keep_circled(tx.strip()) if c in c2i)
            if 3 <= len(cl) <= 46 and cl not in seen:
                seen.add(cl)
                texts.append(cl)
    return texts


def _gen_comp_text(rng: np.random.Generator, c2i: Dict[str, int], pool_texts: List[str], kind: str, added_chars: str = "") -> str:
    if added_chars and rng.random() < 0.14:
        k_add = int(rng.integers(1, 4))
        picked = "".join(added_chars[int(rng.integers(len(added_chars)))] for _ in range(k_add))
        c1 = str(rng.choice(_CONTRAST_COMPOUNDS))
        pos = int(rng.integers(0, len(c1) + 1))
        raw = f"{c1[:pos]}{picked}{c1[pos:]}"
        clean = "".join(c for c in norm_keep_circled(raw) if c in c2i)[:46]
        if len(clean) >= 2:
            return clean
    if kind == "roster_serif":
        r = rng.random()
        sur = str(rng.choice(_SURNAMES))
        giv = str(rng.choice(_GIVENNAMES))
        org = str(rng.choice(_ORG_STEMS)) + str(rng.choice(_ORG_TYPES))
        role = str(rng.choice(_ROLE_TITLES))
        if r < 0.44:
            corp = str(rng.choice(["", "(株)", "株式会社", "㈱", "㈱", "㈲", "㈳"]))
            raw = f"{sur}{giv}{org}{corp}{role}" if rng.random() < 0.5 else f"{sur}{giv}{corp}{org}{role}"
        elif r < 0.76:
            c1 = str(rng.choice(_CONTRAST_COMPOUNDS))
            c2 = str(rng.choice(_CONTRAST_COMPOUNDS))
            sep = str(rng.choice(["、", "。", "・", "（", "）", " "]))
            raw = f"{c1}{sep}{c2}"
        else:
            n1 = int(rng.integers(1, 13))
            p_enc = "⑴⑵⑶⑷⑸⑹⑺⑻⑼⑽⑾⑿"[n1 - 1] if rng.random() < 0.5 else f"({n1})"
            c1 = str(rng.choice(_CONTRAST_COMPOUNDS))
            raw = f"{p_enc}{c1}「{org}」"
    elif kind == "latin_academic":
        r = rng.random()
        if r < 0.55:
            n_w = int(rng.integers(6, 13))
            toks = [str(rng.choice(_EN_ACADEMIC_TOKENS)) for _ in range(n_w)]
            raw = " ".join(toks)
        else:
            c1 = str(rng.choice(_CONTRAST_COMPOUNDS))
            e1 = str(rng.choice(_EN_ACADEMIC_TOKENS))
            e2 = str(rng.choice(_EN_ACADEMIC_TOKENS))
            ref_n = int(rng.integers(1, 25))
            raw = f"{c1}({e1}社{e2})[{sur_or_word(rng)}{ref_n:02d}]"
    elif kind == "wide_long":
        if rng.random() < 0.45:
            n_w = int(rng.integers(9, 14))
            raw = " ".join(str(rng.choice(_EN_ACADEMIC_TOKENS)) for _ in range(n_w)) + ", 2011"
        else:
            c1 = str(rng.choice(_CONTRAST_COMPOUNDS))
            c2 = str(rng.choice(_CONTRAST_COMPOUNDS))
            c3 = str(rng.choice(_CONTRAST_COMPOUNDS))
            raw = f"{c1}、{c2}および{c3}。"
    elif kind == "contrast_fax_copy":
        r = rng.random()
        if r < 0.55:
            c1 = str(rng.choice(_CONTRAST_COMPOUNDS))
            c2 = str(rng.choice(_CONTRAST_COMPOUNDS))
            p_num = str(rng.choice(["1)", "2)", "3)", "(1)", "(2)", "①", "②", "※", ""]))
            raw = f"{p_num}{c1}、{c2}。"
        elif r < 0.80 and pool_texts:
            raw = pool_texts[int(rng.integers(len(pool_texts)))]
        else:
            raw = CS.rand_line_clean(rng, p_code=0.30, max_chars=42)
    else:
        if pool_texts and rng.random() < 0.35:
            raw = pool_texts[int(rng.integers(len(pool_texts)))]
        elif rng.random() < 0.25:
            idx = int(rng.integers(0, 20))
            raw = f"{CIRCLED_CHARS[idx]}{str(rng.choice(_CONTRAST_COMPOUNDS))}"
        else:
            raw = CS.rand_line_clean(rng, p_code=0.38, max_chars=40)

    max_ch = 84 if kind in ("wide_long", "latin_academic") else 52
    clean = "".join(c for c in norm_keep_circled(raw) if c in c2i)[:max_ch]
    return clean if len(clean) >= 2 else "適格請求書等保存方式が開始されます"


def sur_or_word(rng: np.random.Generator) -> str:
    return str(rng.choice(("野田", "山田", "佐藤", "田中", "図", "表", "式")))


def _render_comp_crop(
    rng: np.random.Generator,
    regime: str,
    c2i: Dict[str, int],
    all_fonts: List[str],
    serif_fonts: List[str],
    gothic_fonts: List[str],
    hand_fonts: List[str],
    mono_fonts: List[str],
    pool_texts: List[str],
    added_chars: str = "",
) -> Tuple[np.ndarray, str, List[int]]:
    if regime == "serif_small":
        txt = _gen_comp_text(rng, c2i, pool_texts, "roster_serif", added_chars)
        pool = serif_fonts
        fs = int(rng.integers(9, 17))
    elif regime == "copier_fade":
        txt = _gen_comp_text(rng, c2i, pool_texts, "contrast_fax_copy", added_chars)
        pool = serif_fonts if rng.random() < 0.55 else all_fonts
        fs = int(rng.integers(11, 22))
    elif regime == "fax_bilevel":
        txt = _gen_comp_text(rng, c2i, pool_texts, "contrast_fax_copy", added_chars)
        pool = gothic_fonts if rng.random() < 0.50 else serif_fonts
        fs = int(rng.integers(11, 21))
    elif regime == "blur_lowres":
        txt = _gen_comp_text(rng, c2i, pool_texts, "roster_serif" if rng.random() < 0.5 else "general", added_chars)
        pool = all_fonts
        fs = int(rng.integers(9, 18))
    elif regime == "latin_italic":
        txt = _gen_comp_text(rng, c2i, pool_texts, "latin_academic", added_chars)
        pool = mono_fonts if rng.random() < 0.25 else (serif_fonts if rng.random() < 0.5 else gothic_fonts)
        fs = int(rng.integers(11, 21))
    elif regime == "hand_seal":
        txt = _gen_comp_text(rng, c2i, pool_texts, "general", added_chars)
        pool = hand_fonts if (hand_fonts and rng.random() < 0.70) else all_fonts
        fs = int(rng.integers(15, 24))
    elif regime == "wide_dense":
        txt = _gen_comp_text(rng, c2i, pool_texts, "wide_long", added_chars)
        pool = serif_fonts if rng.random() < 0.50 else gothic_fonts
        fs = int(rng.integers(10, 18))
    else:
        txt = _gen_comp_text(rng, c2i, pool_texts, "general", added_chars)
        pool = all_fonts
        fs = int(rng.integers(14, 26))

    ids = [c2i[c] for c in txt]
    fp = None
    for idx in rng.permutation(len(pool)):
        if CQV2._font_supports_text(pool[int(idx)], txt):
            fp = pool[int(idx)]
            break
    if fp is None:
        for idx in rng.permutation(len(all_fonts)):
            if CQV2._font_supports_text(all_fonts[int(idx)], txt):
                fp = all_fonts[int(idx)]
                break
    if fp is None:
        fp = all_fonts[0]
        txt = "".join(c for c in txt if CQV2._font_supports_text(fp, c)) or "監査証跡"
        ids = [c2i[c] for c in txt]

    render_fs = max(14, fs * 2) if fs <= 12 else fs
    fo = CQV2._get_font(fp, render_fs)
    bg = int(rng.integers(236, 255))
    fg = int(rng.integers(10, 65))
    pad_x = max(5, int(round(render_fs * rng.uniform(0.30, 0.55))))
    pad_y = max(3, int(round(render_fs * rng.uniform(0.16, 0.34))))
    w_est = max(64, int(fo.getlength(txt)) + 2 * pad_x + 20)
    h_est = max(24, int(render_fs * 1.95) + 2 * pad_y)

    im = Image.new("L", (w_est, h_est), bg)
    ImageDraw.Draw(im).text((pad_x, pad_y), txt, fill=fg, font=fo)
    arr = np.asarray(im, dtype=np.uint8)
    mask = arr < (bg - 6)
    if mask.any():
        ys, xs = np.where(mask)
        y0 = max(0, int(ys.min()) - max(1, pad_y // 2))
        y1 = min(arr.shape[0], int(ys.max()) + max(2, pad_y // 2 + 1))
        x0 = max(0, int(xs.min()) - max(3, pad_x // 2))
        x1 = min(arr.shape[1], int(xs.max()) + max(3, pad_x // 2) + 1)
        arr = arr[y0:y1, x0:x1]

    # Downsample to true small-pt target height before 32px normalization when simulating 8..13px PDF text
    if render_fs != fs:
        th = max(8, int(round(arr.shape[0] * (fs / float(render_fs)))))
        tw = max(16, int(round(arr.shape[1] * (fs / float(render_fs)))))
        arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)

    # Optional italic / slant shear for academic headers
    if regime == "latin_italic" and rng.random() < 0.55:
        sh = float(rng.uniform(-0.26, -0.12))
        h0, w0 = arr.shape
        x_shift = abs(sh) * h0
        M = np.float32([[1.0, sh, x_shift if sh < 0 else 0.0], [0.0, 1.0, 0.0]])
        arr = cv2.warpAffine(arr, M, (int(w0 + x_shift + 4), h0), flags=cv2.INTER_LINEAR, borderValue=bg)

    # Optional mild skew
    if rng.random() < 0.35:
        ang = float(rng.uniform(-1.9, 1.9))
        h0, w0 = arr.shape
        M = cv2.getRotationMatrix2D((w0 * 0.5, h0 * 0.5), ang, 1.0)
        arr = cv2.warpAffine(arr, M, (w0, h0), flags=cv2.INTER_LINEAR, borderValue=bg)

    # Regime-specific physical degradations
    f = arr.astype(np.float32)
    if regime == "serif_small":
        # Simulate thin horizontal Mincho stroke erosion in PDF-to-image rasterization
        if rng.random() < 0.65:
            norm01 = np.clip((bg - f) / max(float(bg - fg), 1.0), 0.0, 1.0)
            norm01 = np.power(norm01, float(rng.uniform(1.15, 1.55)))
            f = bg - norm01 * (bg - fg)
        if rng.random() < 0.45:
            f = cv2.GaussianBlur(f, (0, 0), float(rng.uniform(0.45, 0.85)))
    elif regime == "copier_fade":
        # Repeated photocopy fade + spatial toner density gradient + grain
        f = cv2.GaussianBlur(f, (0, 0), float(rng.uniform(0.55, 1.05)))
        keep_contrast = float(rng.uniform(0.24, 0.62))
        f = 252.0 - (float(bg) - f) * keep_contrast
        xx = np.linspace(0.0, 1.0, f.shape[1], dtype=np.float32)[None, :]
        grad = float(rng.uniform(-28.0, 28.0)) * xx
        f = f + grad + rng.normal(0.0, float(rng.uniform(6.0, 15.0)), f.shape).astype(np.float32)
        if rng.random() < 0.40 and f.shape[0] >= 12:
            sy = int(rng.integers(2, f.shape[0] - 3))
            f[sy : sy + 2, :] = f[sy : sy + 2, :] * 0.35 + 248.0 * 0.65
    elif regime == "fax_bilevel":
        h0, w0 = f.shape
        sc = float(rng.uniform(0.62, 0.84))
        sm = cv2.resize(np.clip(f, 0, 255).astype(np.uint8), (max(16, int(w0 * sc)), max(8, int(h0 * sc))), interpolation=cv2.INTER_AREA)
        bsz = int(rng.choice([19, 23, 25, 29]))
        c_off = int(rng.integers(8, 17))
        bw = cv2.adaptiveThreshold(sm, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bsz, c_off)
        nz = rng.random(bw.shape)
        bw[nz < float(rng.uniform(0.001, 0.0035))] = 0
        bw[nz > float(rng.uniform(0.994, 0.998))] = 255
        interp = cv2.INTER_NEAREST if rng.random() < 0.45 else cv2.INTER_LINEAR
        f = cv2.resize(bw, (w0, h0), interpolation=interp).astype(np.float32)
    elif regime == "blur_lowres":
        h0, w0 = f.shape
        if rng.random() < 0.65:
            sc = float(rng.uniform(0.46, 0.72))
            f = cv2.resize(cv2.resize(f, (max(16, int(w0 * sc)), max(7, int(h0 * sc))), interpolation=cv2.INTER_AREA), (w0, h0), interpolation=cv2.INTER_LINEAR)
        f = cv2.GaussianBlur(f, (0, 0), float(rng.uniform(0.75, 1.45)))
        q = int(rng.integers(14, 34))
        _, enc = cv2.imencode(".jpg", np.clip(f, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
        f = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    elif regime == "hand_seal":
        # Add partial red/blue hanko ring trace in grayscale
        u8 = np.clip(f, 0, 255).astype(np.uint8)
        cx = int(rng.integers(u8.shape[1] // 5, max(u8.shape[1] // 5 + 1, (4 * u8.shape[1]) // 5)))
        cy = int(rng.integers(-6, u8.shape[0] + 6))
        rad = int(rng.integers(14, 32))
        cv2.circle(u8, (cx, cy), rad, int(rng.integers(105, 175)), int(rng.choice([1, 2])), lineType=cv2.LINE_AA)
        f = u8.astype(np.float32)

    u8_out = np.clip(f, 0, 255).astype(np.uint8)
    nw = max(24, min(1408, int(round(u8_out.shape[1] * (32.0 / max(u8_out.shape[0], 1))))))
    interp_f = cv2.INTER_CUBIC if u8_out.shape[0] < 24 else cv2.INTER_AREA
    crop32 = cv2.resize(u8_out, (nw, 32), interpolation=interp_f)
    min_w_ctc = max(24, 4 * len(ids) + 8)
    if crop32.shape[1] < min_w_ctc:
        crop32 = cv2.resize(crop32, (min_w_ctc, 32), interpolation=cv2.INTER_CUBIC)
    return crop32, txt, ids


@torch.no_grad()
def _init_comp_head(
    net: D.PrunedNet,
    old_head_npz: str,
    old_chars_path: str,
    new_chars: str,
    jp_fonts: List[str],
    bg_crops: List[Tuple[np.ndarray, str]],
    dev: str,
) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
    """Copy all existing 3,352 rows + blank + tofu from `h1_clean` and ridge-discriminant-initialize added rows."""
    net.eval()
    h_old = np.load(old_head_npz)
    W_old = h_old["W"].astype(np.float32)
    b_old = h_old["b"].astype(np.float32)
    old_chars = open(old_chars_path, encoding="utf-8").read().rstrip("\n")
    assert old_chars.endswith(S.OTHER) and new_chars.endswith(S.OTHER)

    old_c2i = {c: i + 1 for i, c in enumerate(old_chars[:-1])}
    emb_dim = W_old.shape[1]
    n_new_total = len(new_chars) + 1
    W_new = np.zeros((n_new_total, emb_dim), dtype=np.float32)
    b_new = np.zeros((n_new_total,), dtype=np.float32)

    # Blank (0) and Tofu (last)
    W_new[0] = W_old[0]
    b_new[0] = b_old[0]
    W_new[-1] = W_old[-1]
    b_new[-1] = b_old[-1]

    old_rows: List[int] = [0]
    added_rows: List[int] = []
    missing_chars: List[Tuple[int, str]] = []

    for i, ch in enumerate(new_chars[:-1]):
        row_i = i + 1
        if ch in old_c2i:
            src_i = old_c2i[ch]
            W_new[row_i] = W_old[src_i]
            b_new[row_i] = b_old[src_i]
            old_rows.append(row_i)
        else:
            added_rows.append(row_i)
            missing_chars.append((row_i, ch))

    if missing_chars:
        # Collect background / existing-character frames so newly added rows never fire on blank/existing strokes at Step 0
        xs_list: List[np.ndarray] = []
        for i in range(0, len(bg_crops), 32):
            x, _, ws = CL.collate(bg_crops[i : i + 32])
            x_d = x.to(dev)
            fS = net.feat(x_d).float()
            Tn = fS.shape[2]
            nv = torch.clamp((ws.to(dev) * Tn + x_d.shape[3] - 1) // x_d.shape[3] + 1, max=Tn)
            m = torch.arange(Tn, device=dev)[None] < nv[:, None]
            xs_list.append(fS.transpose(1, 2)[m].cpu().numpy())
        F_bg = np.concatenate(xs_list, axis=0).astype(np.float64)
        rng_bg = np.random.default_rng(20261218)
        if F_bg.shape[0] > 3200:
            F_bg = F_bg[rng_bg.choice(F_bg.shape[0], size=3200, replace=False)]

        pos_feats_list: List[np.ndarray] = []
        pos_labels: List[int] = []
        for j, (_, ch) in enumerate(missing_chars):
            covering = [fp for fp in jp_fonts if CQV2._font_supports_text(fp, ch)] or jp_fonts[:4]
            crops_g: List[np.ndarray] = []
            for fp in covering[:8]:
                for fs in (15, 19, 23):
                    fo = CQV2._get_font(fp, fs)
                    w_c = max(28, int(fo.getlength(ch)) + 16)
                    h_c = max(24, int(fs * 1.75) + 8)
                    im = Image.new("L", (w_c, h_c), 252)
                    ImageDraw.Draw(im).text((8, 4), ch, fill=24, font=fo)
                    arr = np.asarray(im, dtype=np.uint8)
                    nw = max(24, int(round(arr.shape[1] * (32.0 / arr.shape[0]))))
                    crops_g.append(cv2.resize(arr, (nw, 32), interpolation=cv2.INTER_CUBIC))
            w_pad = max(32, ((max(c.shape[1] for c in crops_g) + 15) // 16) * 16)
            xg = np.ones((len(crops_g), 1, 32, w_pad), dtype=np.float32)
            for bi, c in enumerate(crops_g):
                xg[bi, 0, :, : c.shape[1]] = c.astype(np.float32) / 255.0
            f_c, zb_c = net(torch.from_numpy(xg).to(dev))
            f_c = f_c.float()
            for bi, c in enumerate(crops_g):
                n_t = max(2, min(zb_c.shape[1], (c.shape[1] * zb_c.shape[1] + w_pad - 1) // w_pad))
                peak_t = int(zb_c[bi, :n_t].argmax().item())
                pos_feats_list.append(f_c[bi, :, peak_t].cpu().numpy())
                pos_labels.append(j)

        F_pos = np.stack(pos_feats_list, axis=0).astype(np.float64)
        pos_lab_arr = np.array(pos_labels, dtype=np.int32)
        F_all = np.concatenate([F_pos, F_bg], axis=0)
        z_old_max = (F_all @ W_old.T.astype(np.float64) + b_old.astype(np.float64)).max(axis=1)
        M_tot = F_all.shape[0]
        N_pos = F_pos.shape[0]
        X_rd = np.concatenate([F_all, np.ones((M_tot, 1), dtype=np.float64)], axis=1)
        reg = np.eye(emb_dim + 1, dtype=np.float64) * 35.0
        reg[emb_dim, emb_dim] = 1e-3
        med_old_norm = float(np.median(np.linalg.norm(W_old[1:-1], axis=1)))
        z_bg_old_max = z_old_max[N_pos:]
        for j, (row_i, _) in enumerate(missing_chars):
            is_pos = np.zeros(M_tot, dtype=bool)
            is_pos[:N_pos] = pos_lab_arr == j
            weights = np.where(is_pos, 6.0, 1.0)
            targets = np.where(is_pos, z_old_max + 2.0, np.minimum(z_old_max - 6.0, -4.0))
            Xw = X_rd * weights[:, None]
            theta = np.linalg.solve(Xw.T @ X_rd + reg * 4.0, Xw.T @ targets)
            w_j = theta[:emb_dim]
            wn = float(np.linalg.norm(w_j))
            cap_norm = 0.85 * med_old_norm
            if wn > cap_norm:
                w_j = w_j * (cap_norm / (wn + 1e-8))
            bg_excess = (F_bg @ w_j) - z_bg_old_max
            b_cal = -float(np.max(bg_excess)) - 4.5
            W_new[row_i] = w_j.astype(np.float32)
            b_new[row_i] = np.float32(b_cal)

    old_rows.append(n_new_total - 1)
    return W_new, b_new, sorted(old_rows), sorted(added_rows)


def train_complementary(
    out_dir: str,
    base_dir: str = "models/h1_clean",
    det_onnx: str = "models/d4_clean/det.onnx",
    prep_pkl: str = "",
    steps: int = 3200,
    bs_hard: int = 26,
    bs_clean: int = 10,
    bs_blank: int = 8,
    lr: float = 3.2e-4,
    seed: int = 20261218,
) -> Dict[str, object]:
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    font_dir = os.path.abspath(os.environ["FONT_DIR"])
    new_chars = build_comp_charset(font_dir)
    c2i = {c: i + 1 for i, c in enumerate(new_chars[:-1])}
    S.CHARS = new_chars
    S.C2I = {c: i + 1 for i, c in enumerate(new_chars)}
    S.KEEPSET = set(new_chars) - {S.OTHER}

    jp_raw, _, _ = free_fonts.listing(font_dir)
    all_fonts = [p for p, _ in jp_raw]
    serif_fonts = [p for p in all_fonts if any(k in os.path.basename(p).lower() for k in ("serif", "mincho", "shippori", "hina"))] or all_fonts
    gothic_fonts = [p for p in all_fonts if any(k in os.path.basename(p).lower() for k in ("gothic", "sans", "plex", "mplus1p", "kosugi", "zenkaku"))] or all_fonts
    hand_fonts = [p for p in all_fonts if any(k in os.path.basename(p).lower() for k in ("klee", "yomogi", "yuji", "kurenaido", "maru"))]
    mono_fonts = [p for p in all_fonts if any(k in os.path.basename(p).lower() for k in ("code", "mono", "cousine", "inconsolata"))] or gothic_fonts

    if not prep_pkl:
        cand_pkl = os.path.abspath(os.path.join(HERE, "..", "data", "clean_scratch", "prep_clean.pkl"))
        if os.path.isfile(cand_pkl):
            prep_pkl = cand_pkl
        else:
            cand_pkl2 = "/mnt/c/Users/nyham/work/audit-evidence-light-models/data/clean_scratch/prep_clean.pkl"
            if os.path.isfile(cand_pkl2):
                prep_pkl = cand_pkl2

    pool_texts = _load_permissive_pool_texts(prep_pkl, c2i)
    b_dir = os.path.join(HERE, base_dir) if not os.path.isabs(base_dir) else base_dir
    d_path = os.path.join(HERE, det_onnx) if not os.path.isabs(det_onnx) else det_onnx

    print(
        f"[Comp-Clean] dev={dev} | vocab={len(new_chars)} | fonts={len(all_fonts)} (serif={len(serif_fonts)}, hand={len(hand_fonts)}) | "
        f"permissive_texts={len(pool_texts)} | steps={steps}",
        flush=True,
    )

    net = CLV2._load_trainable_lite_student(os.path.join(b_dir, "line_body.onnx"), dev)
    anchor_net = copy.deepcopy(net).eval()
    for p in anchor_net.parameters():
        p.requires_grad_(False)

    rng = np.random.default_rng(seed)
    real_crops = list(CQV2._harvest_demo_detector_crops(d_path))
    val_real = sorted(real_crops[:160], key=lambda x: x[0].shape[1]) if real_crops else []
    rng_val = np.random.default_rng(seed + 777)
    val_blank = [CLV2._render_blank_or_border_crop(rng_val) for _ in range(32)]
    bg_calib = (val_real[:96] if val_real else []) + [(b, "") for b in val_blank] + [
        ( _render_comp_crop(rng_val, "clean_mix", c2i, all_fonts, serif_fonts, gothic_fonts, hand_fonts, mono_fonts, pool_texts)[0], "" )
        for _ in range(48)
    ]

    W_init, b_init, old_rows, added_rows = _init_comp_head(
        net,
        os.path.join(b_dir, "line_head.npz"),
        os.path.join(b_dir, "chars.txt"),
        new_chars,
        all_fonts,
        bg_calib,
        dev,
    )
    added_chars_str = "".join(new_chars[r - 1] for r in added_rows if 1 <= r <= len(new_chars) - 1)
    print(f"[Comp-Clean] Head initialized: preserved={len(old_rows)} rows, newly_added={len(added_rows)} rows", flush=True)

    # Freeze early stem convs so low-level edge filters stay crisp; train mid/deep CNN + T1d + emb + full head
    body_params = [p for p in net.body.P.values() if p.requires_grad]
    n_freeze = min(6, len(body_params) // 4)
    for p in body_params[:n_freeze]:
        p.requires_grad_(False)
    for p in net.gate.parameters():
        p.requires_grad_(False)

    W_p = nn.Parameter(torch.from_numpy(W_init).to(dev), requires_grad=True)
    b_p = nn.Parameter(torch.from_numpy(b_init).to(dev), requires_grad=True)
    W_anc = torch.from_numpy(W_init[old_rows]).to(dev)
    b_anc = torch.from_numpy(b_init[old_rows]).to(dev)
    old_idx_t = torch.tensor(old_rows, dtype=torch.long, device=dev)

    regimes = ("serif_small", "copier_fade", "fax_bilevel", "blur_lowres", "latin_italic", "wide_dense", "hand_seal", "clean_mix")
    reg_probs = np.array([0.22, 0.18, 0.18, 0.12, 0.10, 0.10, 0.05, 0.05], dtype=np.float64)
    reg_probs /= reg_probs.sum()

    val_comp = [
        _render_comp_crop(rng_val, regimes[i % len(regimes)], c2i, all_fonts, serif_fonts, gothic_fonts, hand_fonts, mono_fonts, pool_texts, added_chars_str)
        for i in range(210)
    ]

    # Pre-decode clean anchor reference on demo real crops
    @torch.no_grad()
    def decode_items(m_net, hW, hb, items):
        m_net.eval()
        out = []
        for i in range(0, len(items), 32):
            x, _, ws = CL.collate(items[i : i + 32])
            f = m_net.feat(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            out.extend(CL.decode(lg, ws, new_chars, stride=2))
        return out

    ref_real = decode_items(anchor_net, torch.from_numpy(W_init).to(dev), torch.from_numpy(b_init).to(dev), val_real) if val_real else []

    @torch.no_grad()
    def eval_val(m_net, hW, hb):
        m_net.eval()
        # 1. Val comp char accuracy (1 - CER)
        sims = []
        for i in range(0, len(val_comp), 32):
            sub = val_comp[i : i + 32]
            x, ws, _, _ = CQV2._collate_hard(sub)
            f = m_net.feat(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            prs = CL.decode(lg, ws, new_chars, stride=2)
            for pr, (_, gt_s, _) in zip(prs, sub):
                sims.append(1.0 if pr == gt_s else max(0.0, 1.0 - CL.Levenshtein.distance(pr, gt_s) / max(len(gt_s), 1)))
        comp_acc = float(np.mean(sims))
        # 2. Clean real anchor agreement
        if val_real:
            prs_r = decode_items(m_net, hW, hb, val_real)
            real_ag = float(np.mean([1.0 if a == b else max(0.0, 1.0 - CL.Levenshtein.distance(a, b) / max(len(b), 1)) for a, b in zip(prs_r, ref_real)]))
        else:
            real_ag = 1.0
        # 3. Blank border cleanliness
        xb, _, wsb = CL.collate([(a, "") for a in val_blank])
        fb = m_net.feat(xb.to(dev)).float()
        lgb = (fb.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
        prb = CL.decode(lgb, wsb, new_chars, stride=2)
        bk_ok = float(np.mean([p == "" for p in prb]))
        m_net.train()
        return comp_acc, real_ag, bk_ok

    c0, r0, b0 = eval_val(net, W_p, b_p)
    print(f"[Step 0] val_comp_char={c0:.4f} | real_anchor={r0:.4f} | blank_clean={b0:.3f}", flush=True)

    # Rolling synthesis buffer refreshed continuously for high GPU utilization
    hard_buf = [
        _render_comp_crop(rng, str(rng.choice(regimes, p=reg_probs)), c2i, all_fonts, serif_fonts, gothic_fonts, hand_fonts, mono_fonts, pool_texts, added_chars_str)
        for _ in range(768)
    ]
    clean_buf = [
        _render_comp_crop(rng, "clean_mix", c2i, all_fonts, serif_fonts, gothic_fonts, hand_fonts, mono_fonts, pool_texts, added_chars_str)
        for _ in range(256)
    ]
    blank_buf = [CLV2._render_blank_or_border_crop(rng) for _ in range(96)]

    train_body_ps = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": train_body_ps, "lr": lr * 0.65, "weight_decay": 1e-4},
            {"params": [W_p, b_p], "lr": lr, "weight_decay": 5e-5},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.08)
    ctc_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    ema_net = copy.deepcopy(net).eval()
    ema_W = W_p.detach().clone()
    ema_b = b_p.detach().clone()
    ema_decay = 0.995 if steps >= 1000 else 0.990

    best_score = c0 + 0.25 * r0
    best_state = {"net": copy.deepcopy(net.state_dict()), "W": W_p.detach().cpu().clone(), "b": b_p.detach().cpu().clone()}

    t_start = time.time()
    net.train()
    for step in range(1, steps + 1):
        # Refresh 20 crops per step so model sees ~64,000+ fresh synthetic/degraded lines over 3200 steps
        for _ in range(16):
            hard_buf[int(rng.integers(len(hard_buf)))] = _render_comp_crop(
                rng, str(rng.choice(regimes, p=reg_probs)), c2i, all_fonts, serif_fonts, gothic_fonts, hand_fonts, mono_fonts, pool_texts, added_chars_str
            )
        for _ in range(4):
            clean_buf[int(rng.integers(len(clean_buf)))] = _render_comp_crop(
                rng, "clean_mix", c2i, all_fonts, serif_fonts, gothic_fonts, hand_fonts, mono_fonts, pool_texts, added_chars_str
            )
        if step % 8 == 0:
            blank_buf[int(rng.integers(len(blank_buf)))] = CLV2._render_blank_or_border_crop(rng)

        batch_items = [hard_buf[int(rng.integers(len(hard_buf)))] for _ in range(bs_hard)] + [
            clean_buf[int(rng.integers(len(clean_buf)))] for _ in range(bs_clean)
        ]
        x_h, ws_h, flat_t, t_lens = CQV2._collate_hard(batch_items)
        x_h = x_h.to(dev, non_blocking=True)
        ws_h = ws_h.to(dev)
        flat_t = flat_t.to(dev)
        t_lens = t_lens.to(dev)

        f_h = net.feat(x_h).float()
        lg_h = f_h.transpose(1, 2) @ W_p.T + b_p
        Tn_h = f_h.shape[2]
        in_lens = torch.clamp((ws_h * Tn_h + x_h.shape[3] - 1) // x_h.shape[3] + 1, max=Tn_h)
        logp_ctc = F.log_softmax(lg_h, dim=-1).transpose(0, 1)
        loss_ctc = ctc_fn(logp_ctc, flat_t, in_lens, t_lens)

        # Suppress spurious tofu '□' on valid in-vocab strokes
        m_h = torch.arange(Tn_h, device=dev)[None] < in_lens[:, None]
        max_valid = lg_h[m_h][:, :-1].detach().amax(dim=-1)
        tofu_lg = lg_h[m_h][:, -1]
        loss_no_tofu = (F.relu(tofu_lg - (max_valid - 2.2)) ** 2).mean()

        # Blank / ruled-border negative supervision
        b_batch = [(blank_buf[int(rng.integers(len(blank_buf)))], "") for _ in range(bs_blank)]
        x_b, _, ws_b = CL.collate(b_batch)
        f_b = net.feat(x_b.to(dev, non_blocking=True)).float()
        lg_b = f_b.transpose(1, 2) @ W_p.T + b_p
        Tn_b = f_b.shape[2]
        nv_b = torch.clamp((ws_b.to(dev) * Tn_b + x_b.shape[3] - 1) // x_b.shape[3] + 1, max=Tn_b)
        m_b = torch.arange(Tn_b, device=dev)[None] < nv_b[:, None]
        loss_blank = F.cross_entropy(lg_b[m_b], torch.zeros(int(m_b.sum().item()), dtype=torch.long, device=dev))

        # Mild feature + head anchor on clean real crops every 2nd step so clean typography stays rock-solid
        if val_real and step % 2 == 0:
            r_sub = [real_crops[int(rng.integers(len(real_crops)))] for _ in range(16)]
            xr, _, _ = CL.collate(r_sub)
            xr = xr.to(dev, non_blocking=True)
            with torch.no_grad():
                f_anc = anchor_net.feat(xr).float()
            f_cur = net.feat(xr).float()
            loss_feat_anc = F.mse_loss(f_cur, f_anc)
        else:
            loss_feat_anc = loss_ctc * 0.0

        loss_head_anc = ((W_p.index_select(0, old_idx_t) - W_anc) ** 2).mean() + 0.15 * ((b_p.index_select(0, old_idx_t) - b_anc) ** 2).mean()
        loss = loss_ctc + 0.25 * loss_no_tofu + 0.45 * loss_blank + 0.28 * loss_feat_anc + 1.0e-2 * loss_head_anc

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(train_body_ps + [W_p, b_p], 2.5)
        opt.step()
        sched.step()

        with torch.no_grad():
            for pe, ps in zip(ema_net.parameters(), net.parameters()):
                if ps.is_floating_point():
                    pe.mul_(ema_decay).add_(ps, alpha=1.0 - ema_decay)
                else:
                    pe.copy_(ps)
            ema_W.mul_(ema_decay).add_(W_p, alpha=1.0 - ema_decay)
            ema_b.mul_(ema_decay).add_(b_p, alpha=1.0 - ema_decay)

        if step % 200 == 0 or step == steps:
            ca, ra, ba = eval_val(ema_net, ema_W, ema_b)
            sc = ca + 0.25 * ra
            dt = time.time() - t_start
            print(
                f"[Step {step:4d}/{steps}] loss={float(loss.item()):.4f} (ctc={float(loss_ctc.item()):.4f}) | "
                f"ema_comp_char={ca:.4f} real_anc={ra:.4f} blank={ba:.3f} | {dt:.1f}s",
                flush=True,
            )
            if ba >= 0.90 and sc >= best_score:
                best_score = sc
                best_state = {
                    "net": copy.deepcopy(ema_net.state_dict()),
                    "W": ema_W.detach().cpu().clone(),
                    "b": ema_b.detach().cpu().clone(),
                }
                print(f"  -> saved new best complementary checkpoint (score={best_score:.4f})", flush=True)
            net.train()

    net.load_state_dict(best_state["net"])
    net.eval()
    W_best = best_state["W"].to(dev)
    b_best = best_state["b"].to(dev)

    gate_pool = [a for a, _ in val_real[:100]] + [a for a, _, _ in val_comp[:140]]
    tau_cal = CLV2._recalibrate_student_gate(
        net,
        W_best,
        b_best,
        gate_pool,
        blank_buf[:48],
        dev,
        gate_steps=800 if steps >= 400 else 120,
    )

    body_onnx_p = os.path.join(out_dir, "line_body.onnx")
    D.export_body(
        copy.deepcopy(net).cpu().float(),
        body_onnx_p,
        {
            "tau": f"{tau_cal:.6f}",
            "head": "line_head.npz",
            "role": "complementary_specialist",
            "base": "h1_clean",
            "lineage": "100pct_commercial_clean",
        },
    )
    W_np = best_state["W"].numpy().astype(np.float32)
    b_np = best_state["b"].numpy().astype(np.float32)
    np.savez(os.path.join(out_dir, "line_head.npz"), W=W_np, b=b_np, tau=np.float32(tau_cal))
    open(os.path.join(out_dir, "chars.txt"), "w", encoding="utf-8").write(new_chars)

    rd = LineReader(body_onnx_p, threads=4)
    _ = rd([a for a, _, _ in val_comp[:32]])
    mb_body = os.path.getsize(body_onnx_p) / (1024 * 1024)
    mb_head = os.path.getsize(os.path.join(out_dir, "line_head.npz")) / (1024 * 1024)
    meta = {
        "out_dir": out_dir,
        "vocab_size": len(new_chars),
        "body_mb": round(mb_body, 3),
        "head_mb": round(mb_head, 3),
        "tau": round(float(tau_cal), 5),
        "sparse_head_frac": round(float(rd.frac), 3),
        "step0_comp_char": round(c0, 4),
        "final_comp_char": round(float(eval_val(net, W_best, b_best)[0]), 4),
        "lineage": "100% commercial-clean (SIL OFL-1.1 / Apache-2.0 FONT_DIR + permissive prep_clean.pkl + rule-free)",
    }
    json.dump(meta, open(os.path.join(out_dir, "train_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[Comp-Clean EXPORTED] {json.dumps(meta, ensure_ascii=False)}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Train 100% commercial-clean complementary specialist OCR reader.")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "models", "comp_clean"))
    ap.add_argument("--base-dir", default="models/h1_clean")
    ap.add_argument("--prep-pkl", default="")
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    steps = 120 if args.smoke else args.steps
    train_complementary(
        out_dir=os.path.abspath(args.out_dir),
        base_dir=args.base_dir,
        prep_pkl=args.prep_pkl,
        steps=steps,
        lr=args.lr,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
