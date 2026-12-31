"""Automated triage & consensus tests (print-consensus-4). Run from ocr/ with unittest."""

from contextlib import redirect_stderr
from copy import deepcopy
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import demo_assist
import demo_autofill as policy

DATE = "2033.09.27"
RAW = "2033.0927"


def edit(before, after, kind="date", **kwargs):
    return policy.edit_type(dict(source=before, candidate=after, kind=kind, **kwargs))


def fixture(turn=0):
    data = np.full((40, 165), 255, dtype=np.uint8)
    positions = []
    for n, c in enumerate(DATE):
        left = 8 + 15 * n
        if c == ".":
            data[25:28, left + 3 : left + 6] = 0
        else:
            data[8:28, left : left + 9] = 0
        x, y = left + 4.5, 18
        positions.append(((x, y), (40 - y, x), (165 - x, 40 - y), (y, 165 - x))[turn])
    im = np.rot90(data, -turn).copy()
    h, w = im.shape
    box = [0, 0, w, h]
    info = dict(
        ink_box=[8, 8, 144, 20],
        shape=list(data.shape),
        contrast=255.0,
        effective_rows=19,
        edge=False,
        low_contrast=False,
        stamp=False,
        blank=False,
        binary=False,
        unexplained_rule=False,
    )
    peaks = [dict(ch=c, p=0.995, xy=xy) for c, xy in zip(DATE, positions)]
    reads = [
        dict(
            reader=i,
            mode="original",
            text=DATE,
            reject=0.01,
            count=10.02,
            centers=positions,
            peaks=deepcopy(peaks),
            min_conf=0.995,
        )
        for i in (0, 1)
    ]
    field = dict(
        image=info,
        rotation=turn * 90,
        box=box,
        candidate=DATE,
        readings=reads,
        reasons=[],
    )
    item = dict(
        id=0,
        source=RAW,
        candidate=DATE,
        box=box,
        kind="date",
        origin="expected",
        line_ids=[0],
        duplicate_ids=[],
        alternatives=[],
        safe=True,
        conflict=False,
        unknown=False,
        partial=False,
        different=True,
        status="読み違い候補",
        action="replace",
        needs_review=True,
        auto_value=None,
        reasons=[],
        _crop_field=field,
    )
    reader = SimpleNamespace(
        reviewer=SimpleNamespace(reader=Mock(return_value=([DATE, DATE], [0.95, 0.96])))
    )
    result = dict(
        w=w,
        h=h,
        lines=[dict(text=RAW, kind="印字", box=[[0, 0], [w, 0], [w, h], [0, h]])],
    )
    review = dict(items=[item], state="done", errors=[], rotation=turn * 90)
    return im, reader, item, field, result, review


class FormatTests(unittest.TestCase):
    def test_date_digit_and_separator_rules(self):
        self.assertEqual(edit(RAW, DATE), "date_marks")
        self.assertEqual(edit("2024.02,29", "2024.02.29"), "date_marks")
        for a, b in [
            ("022/10/31", "2022/10/31"),
            ("2020.02.0", "2020.02.01"),
            ("2043-04-0", "2043-04-01"),
            ("2043-04-O1", "2043-04-01"),
            ("2011.0229", "2011.02.29"),
            ("2100/0229", "2100/02/29"),
            ("2001/03/19", "2001/03/09"),
            ("2001/3/19", "2001/03/19"),
            ("2001/03/1", "2001/03/11"),
            ("2001/03/O1", "2001/03/01"),
            ("20010319", "2001/03/19"),
            ("2001,03,19", "2001.03.19"),
            ("2001年3月19日", "2001/03/19"),
            ("2001/0319", "2001/03/19\n"),
        ]:
            self.assertIsNone(edit(a, b), (a, b))
        self.assertEqual(edit(RAW, DATE, "id", origin="line"), "date_marks")
        for origin in ("cell", "expected"):
            self.assertIsNone(edit(RAW, DATE, "id", origin=origin))
        self.assertIsNone(edit(RAW, DATE, "id", origin="line", typed_column=True))

    def test_classify_candidate_recovers_corrupted_source_kind(self):
        self.assertEqual(
            policy.classify_candidate(dict(kind="id", origin="line"), "8,617,178.14"),
            "amount",
        )
        self.assertEqual(
            policy.classify_candidate(dict(kind="account", origin="line"), "2033.10.04"),
            "date",
        )
        self.assertEqual(
            policy.classify_candidate(dict(kind="id", origin="expected"), "8,617,178.14"),
            None,
        )
        self.assertEqual(
            policy.classify_candidate(dict(kind="date", origin="expected"), "2021-02-29"),
            None,
        )

    def test_no_sign_scale_or_amount_change(self):
        for a, b in [
            ("-6,281.436.25", "-6,281,436.25"),
            ("8617,178.14", "8,617,178.14"),
            ("24261,466", "24,261,466"),
        ]:
            self.assertEqual(edit(a, b, "amount"), "amount_group")
        for text in (
            "6,281.436.25",
            "+6,281.436.25",
            "-6,281.436.52",
            "-6,281.436",
            "-6,281.436,25",
            "-6,281,436.35",
            "-6,281,436.25",
            "-6,281436.255",
            "-6,281.437.25",
            "-6,281,43625",
        ):
            self.assertIsNone(edit(text, "-6,281,436.25", "amount"), text)

    def test_auto_action_classification(self):
        base = dict(action="replace", line_ids=[0], different=True, origin="line")
        self.assertEqual(policy._auto_action(base), "single_replace")
        self.assertEqual(
            policy._auto_action(dict(base, line_ids=[0, 1])), "fragment_replace"
        )
        self.assertEqual(
            policy._auto_action(dict(base, pieces=[dict(box=[0, 0, 10, 10])])),
            "spanning_split",
        )
        self.assertEqual(
            policy._auto_action(dict(action="add", line_ids=[], origin="label")),
            "missing_add",
        )
        self.assertIsNone(
            policy._auto_action(dict(action="add", line_ids=[], origin="residual"))
        )
        self.assertIsNone(
            policy._auto_action(dict(action="add", line_ids=[], origin="dropped"))
        )


class EvidenceTests(unittest.TestCase):
    def test_pair_evidence_helper(self):
        f = fixture()[3]
        self.assertIsNotNone(policy.pair_evidence(f, DATE, "date_marks"))
        for bad in [
            dict(text="2032.09.27"),
            dict(reject=0.101),
            dict(reject=float("nan")),
            dict(count=10.36),
            dict(centers=range(9)),
            dict(peaks=[]),
            dict(mode="padded"),
        ]:
            ff = fixture()[3]
            ff["readings"][1].update(bad)
            self.assertIsNone(policy.pair_evidence(ff, DATE, "date_marks"), bad)

    def test_precheck_vetoes_ambiguous_or_incomplete_targets(self):
        for invalid in [
            dict(action=None),
            dict(alternatives=[DATE]),
            dict(duplicate_ids=[1]),
            dict(context=["row"]),
            dict(candidate="203■.09.27"),
            dict(partial=True),
            dict(safe=False),
            dict(conflict=True),
            dict(detached_mark=True),
            dict(status="符号の確認"),
        ]:
            im, reader, item, _, _, _ = fixture()
            item.update(invalid)
            policy.assess(im, reader, [item], 0)
            self.assertFalse(item["verification"]["passed"], invalid)
            reader.reviewer.reader.assert_not_called()

    def test_stage1_unknown_resolved_by_consensus_while_partial_or_leading_unknown_amount_rejected(self):
        im, reader, item, field, result, review = fixture()
        item.update(
            source="203■.09.27",
            unknown=True,
            partial=False,
            status="部分不明",
        )
        result["lines"][0].update(
            text="203■.09.27", has_unknown=True, unknown_spans=[[3, 4]]
        )
        # Mock secondary readers/guards cleanly
        ok_read = dict(
            text=DATE,
            min_conf=0.98,
            reject=0.01,
            centers=[[10 + i * 10, 20] for i in range(len(DATE))],
            peaks=[dict(ch=c, p=0.98, xy=[10 + i * 10, 20]) for i, c in enumerate(DATE)],
        )
        fake_meta = dict(
            stamp=False,
            blank=False,
            unexplained_rule=False,
            edge=False,
            contrast=200.0,
            effective_rows=18,
            binary=False,
            ink_box=[4, 4, 160, 24],
        )
        fake_ink = np.full((32, 180), 200, dtype=np.uint8)
        ext_len = len(policy.EXTENDED)
        probs = []
        for ch in DATE:
            row = [0.0] * ext_len
            row[policy.EXTENDED.index(ch)] = 0.99
            probs.append(row)
        with (
            patch.object(policy, "prepare", return_value=(fake_meta, fake_ink, None)),
            patch.object(policy, "_third_field", return_value=SimpleNamespace(run=lambda jobs: [ok_read])),
            patch.object(policy, "_compact", return_value=SimpleNamespace(run=lambda jobs: [ok_read])),
            patch.object(policy, "_shape_guard", return_value=SimpleNamespace(run=lambda jobs: [dict(score=0.01, threshold=0.8)])),
            patch.object(policy, "_pair_guard", return_value=SimpleNamespace(predict=lambda patches: probs)),
        ):
            # 1) All 4 models agree -> adopted on Stage-1 has_unknown line
            policy.assess(im, reader, [item], 0)
            self.assertTrue(item["verification"]["passed"], item["verification"])
            policy.apply_edits(result, review, enabled=True)
            self.assertEqual(review["auto_applied"], 1)
            self.assertEqual(review["text"], DATE)

            # 2) Only 3 models agree on Stage-1 unknown -> rejected
            item2 = deepcopy(item)
            item2.pop("verification", None)
            item2["auto_value"] = None
            with patch.object(
                policy, "_compact", return_value=SimpleNamespace(run=lambda jobs: [dict(ok_read, text="2038.09.27")])
            ):
                policy.assess(im, reader, [item2], 0)
            self.assertFalse(item2["verification"]["passed"])
            self.assertEqual(item2["verification"]["reason"], "追加モデルが揃わないため自動不採用")

        # 3) Unsigned amount starting with Stage-1 unknown -> vetoed; signed -> allowed through sign guard
        amt_item = deepcopy(item)
        amt_item.update(kind="amount", source="■12,300", candidate="12,300")
        amt_field = deepcopy(field)
        amt_field["readings"] = [
            dict(
                reader=i,
                mode="original",
                text="12,300",
                reject=0.01,
                count=6.0,
                centers=[[10 * j, 20] for j in range(6)],
                peaks=[dict(ch=c, p=0.99, xy=[10 * j, 20]) for j, c in enumerate("12,300")],
                min_conf=0.99,
            )
            for i in (0, 1)
        ]
        amt_item["_crop_field"] = amt_field
        policy.assess(im, reader, [amt_item], 0)
        self.assertFalse(amt_item["verification"]["passed"])
        self.assertEqual(amt_item["verification"]["reason"], "負号または先頭不明記号が変化するため自動不採用")

        gray_page = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
        dark = gray_page < 200
        signed_field = deepcopy(amt_field)
        signed_field["readings"] = [
            dict(
                reader=i,
                mode="original",
                text="-12,300",
                reject=0.01,
                count=7.0,
                centers=[[10 * j, 20] for j in range(7)],
                peaks=[dict(ch=c, p=0.99, xy=[10 * j, 20]) for j, c in enumerate("-12,300")],
                min_conf=0.99,
            )
            for i in (0, 1)
        ]
        with patch.object(policy, "prepare", return_value=(fake_meta, fake_ink, None)):
            ae, err = policy._prepare_alnum_crop(
                im, gray_page, dark, amt_item["box"], 0, "amount", "amount", "■12,300", "-12,300", signed_field, strict_kind=True
            )
        self.assertIsNone(err)
        self.assertTrue(ae["src_has_unknown"])

        # 4) partial=True or candidate containing ■ stays rejected in _precheck
        self.assertIsNotNone(policy._precheck(dict(item, partial=True), "single_replace"))
        self.assertIsNotNone(policy._precheck(dict(item, candidate="203■.09.27"), "single_replace"))

    def test_faint_left_margin_ink_vetoes_unsigned_amount(self):
        gray = np.full((60, 220), 250, dtype=np.uint8)
        gray[29:32, 32:44] = 225  # Faint minus (contrast ~25 < old 38 threshold!)
        gray[16:44, 60:190:14] = 20
        self.assertTrue(policy.has_left_ink(gray, [56, 12, 200, 48], 0))
        # Clear margin -> False
        clean = np.full((60, 220), 250, dtype=np.uint8)
        clean[16:44, 60:190:14] = 20
        self.assertFalse(policy.has_left_ink(clean, [56, 12, 200, 48], 0))

    def test_jp_confusable_and_currency_vetoes(self):
        im = np.full((50, 200, 3), 255, dtype=np.uint8)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        dark = gray < 200
        self.assertIsNotNone(
            policy._jp_precheck(im, gray, dark, [0, 0, 200, 50], 0, "口座番号", "ロ座番号", is_piece=False)[1]
        )
        self.assertIsNotNone(
            policy._jp_precheck(im, gray, dark, [0, 0, 200, 50], 0, "¥12,500", "Y12,500", is_piece=False)[1]
        )

    def test_jp_ctc_forced_fast_path_and_advisory_lattice(self):
        fake_chars = "新聞図書費閲関"
        fake_rdr = SimpleNamespace(
            head=(np.zeros((1, 1), dtype=np.float32), np.zeros(1, dtype=np.float32), 0.0),
            head_sess=object(),
            sess=object(),
            chars=fake_chars,
        )
        views = (np.full((32, 80), 255, dtype=np.uint8), np.full((32, 96), 255, dtype=np.uint8))
        entry = dict(
            src="新■図書費",
            cand="新聞図書費",
            views=views,
            is_piece=False,
            geom=dict(text_w=85, text_h=18, eff_rows=17, char_width=17.0, char_aspect=0.944, squashed=False),
        )

        # 1) Fast-path 6/6 >= 0.96 adopts without calling _forward_jp_views
        with (
            patch.object(policy, "_jp_verifiers", return_value=(fake_rdr, fake_rdr)),
            patch.object(policy, "checked_read", return_value=(["新聞図書費", "新聞図書費"], [0.97, 0.98])),
            patch.object(policy, "_forward_jp_views", side_effect=AssertionError("fast-path must skip CTC")) as fwd,
        ):
            res = policy._verify_jp_batch([entry], fake_rdr)
            fwd.assert_not_called()
        ok, _reason, meta, extra = res[0]
        self.assertTrue(ok)
        self.assertEqual(meta["jp_method"], "consensus_fast")
        self.assertIsNone(extra)

        # 2) Disagreed greedy triggers forced CTC; all 6 views agree with delta >= 2.0 & nll <= 1.0
        fake_fwd = [
            dict(emb=np.zeros((4, 1), dtype=np.float32), lse=np.zeros(4), greedy="新聞図書費", peaks=[]),
            dict(emb=np.zeros((4, 1), dtype=np.float32), lse=np.zeros(4), greedy="新聞図書費", peaks=[]),
        ]
        read_seq = [
            (["新聞図書費", "新聞図書費"], [0.75, 0.80]),
            (["新閲図書費", "新聞図書費"], [0.60, 0.72]),
            (["新聞図書費", "新聞図書費"], [0.81, 0.82]),
        ]
        with (
            patch.object(policy, "_jp_verifiers", return_value=(fake_rdr, fake_rdr)),
            patch.object(policy, "checked_read", side_effect=read_seq),
            patch.object(policy, "_forward_jp_views", return_value=fake_fwd),
            patch.object(policy, "_ctc_score_pool", return_value={"新聞図書費": -0.5, "新閲図書費": -3.1}),
        ):
            ok, reason, meta, extra = policy._verify_jp_batch([entry], fake_rdr)[0]
        self.assertTrue(ok, reason)
        self.assertEqual(meta["jp_method"], "ctc_forced")
        self.assertEqual(meta["ctc_views_agreed"], 6)
        self.assertAlmostEqual(meta["ctc_min_margin"], 2.6, places=3)
        self.assertAlmostEqual(meta["ctc_max_nll"], 0.1, places=3)
        self.assertIsNone(extra)

        # 3) Undecided (delta < 2.0) rejects and emits Rule-Zero visual_lattice + advisory master_reference
        read_seq2 = [
            (["新聞図書費", "新聞図書費"], [0.75, 0.80]),
            (["新閲図書費", "新聞図書費"], [0.60, 0.72]),
            (["新聞図書費", "新聞図書費"], [0.81, 0.82]),
        ]
        with (
            patch.object(policy, "_jp_verifiers", return_value=(fake_rdr, fake_rdr)),
            patch.object(policy, "checked_read", side_effect=read_seq2),
            patch.object(policy, "_forward_jp_views", return_value=fake_fwd),
            patch.object(policy, "_ctc_score_pool", return_value={"新聞図書費": -0.5, "新閲図書費": -1.1}),
        ):
            ok, reason, meta, extra = policy._verify_jp_batch([entry], fake_rdr)[0]
        self.assertFalse(ok)
        self.assertIn("スコア差", reason)
        self.assertEqual(extra["visual_lattice"], "新{聞|閲}図書費")
        self.assertEqual(extra["master_reference"]["term"], "新聞図書費")
        self.assertFalse(extra["master_reference"]["applied_to_text"])
        self.assertEqual(policy._format_visual_lattice([dict(text="新閲図書費"), dict(text="新聞図書費")]), "新{閲|聞}図書費")

        # 4) apply_edits never rewrites body text from master_reference
        result = dict(w=200, h=40, lines=[dict(text="新■図書費", kind="印字", box=[[0, 0], [180, 0], [180, 32], [0, 32]])])
        item = dict(
            id=0, origin="line", kind="jp_line", box=[0, 0, 180, 32],
            source="新■図書費", candidate="新聞図書費", line_ids=[0], duplicate_ids=[],
            alternatives=[], safe=True, conflict=False, unknown=True, partial=False,
            different=True, status="部分不明", action="replace", needs_review=True, auto_value=None, reasons=[],
            verification=dict(passed=False, auto_action="single_replace", reason=reason, **(meta or {})),
            **extra,
        )
        review = dict(items=[item], state="done", errors=[], rotation=0)
        policy.apply_edits(result, review, enabled=True)
        self.assertEqual(review["text"], "新■図書費")
        self.assertIsNone(item["auto_value"])
        self.assertEqual(review["advisory_master_count"], 1)
        self.assertEqual(item["master_reference"]["term"], "新聞図書費")

        # 5) 6-view non-averaging checks (average would pass, single view fails)
        def run_6views(score_seq):
            reads = [
                (["新聞図書費", "新聞図書費"], [0.75, 0.80]),
                (["新閲図書費", "新聞図書費"], [0.60, 0.72]),
                (["新聞図書費", "新聞図書費"], [0.81, 0.82]),
            ]
            with (
                patch.object(policy, "_jp_verifiers", return_value=(fake_rdr, fake_rdr)),
                patch.object(policy, "checked_read", side_effect=reads),
                patch.object(policy, "_forward_jp_views", return_value=fake_fwd),
                patch.object(policy, "_ctc_score_pool", side_effect=score_seq),
            ):
                return policy._verify_jp_batch([entry], fake_rdr)[0]

        # Case A: 1 of 6 views ranks wrong candidate #1, though 2-view avg margin is +2.60 >= 2.0
        ok_a, reason_a, meta_a, _ = run_6views([
            {"新聞図書費": -0.5, "新閲図書費": -3.1},
            {"新聞図書費": -0.5, "新閲図書費": -3.1},
            {"新聞図書費": -1.2, "新閲図書費": -0.9},  # view fails #1
            {"新聞図書費": -0.3, "新閲図書費": -5.8},  # avg = (-0.75 vs -3.35) => +2.60
            {"新聞図書費": -0.5, "新閲図書費": -3.1},
            {"新聞図書費": -0.5, "新閲図書費": -3.1},
        ])
        self.assertFalse(ok_a)
        self.assertEqual(meta_a["ctc_views_agreed"], 5)
        self.assertEqual(meta_a["models_agreed"], 2)
        self.assertLess(meta_a["ctc_min_margin"], 0.0)
        self.assertIn("全6ビュー", reason_a)

        # Case B: all 6 rank #1, 1 view margin = +1.85 < 2.0, though 2-view avg margin is +2.525
        ok_b, reason_b, meta_b, _ = run_6views([
            {"新聞図書費": -0.5, "新閲図書費": -3.7},
            {"新聞図書費": -0.5, "新閲図書費": -3.7},
            {"新聞図書費": -0.5, "新閲図書費": -2.35},  # margin = +1.85
            {"新聞図書費": -0.5, "新閲図書費": -3.7},   # avg margin = +2.525
            {"新聞図書費": -0.5, "新閲図書費": -3.7},
            {"新聞図書費": -0.5, "新閲図書費": -3.7},
        ])
        self.assertFalse(ok_b)
        self.assertEqual(meta_b["ctc_views_agreed"], 6)
        self.assertAlmostEqual(meta_b["ctc_min_margin"], 1.85, places=3)
        self.assertIn("最小スコア差", reason_b)

        # Case C: all 6 rank #1 with margin >= 2.5, 1 view NLL = 1.10 > 1.0, though 2-view avg NLL is 0.60
        ok_c, reason_c, meta_c, _ = run_6views([
            {"新聞図書費": -0.5, "新閲図書費": -3.1},
            {"新聞図書費": -0.5, "新閲図書費": -3.1},
            {"新聞図書費": -5.5, "新閲図書費": -8.2},  # NLL = 5.5/5 = 1.10
            {"新聞図書費": -0.5, "新閲図書費": -3.1},  # avg NLL = 0.60
            {"新聞図書費": -0.5, "新閲図書費": -3.1},
            {"新聞図書費": -0.5, "新閲図書費": -3.1},
        ])
        self.assertFalse(ok_c)
        self.assertAlmostEqual(meta_c["ctc_max_nll"], 1.1, places=3)
        self.assertIn("最大負対数尤度", reason_c)

    def test_jp_ctc_missing_geom_rejects_without_fake_metrics(self):
        self.assertIsNone(
            policy._jp_text_geometry(
                np.full((20, 60), 255, dtype=np.uint8),
                np.zeros((20, 60), dtype=np.uint8),
                "新聞図書費",
            )
        )
        fake_chars = "新聞図書費閲関"
        fake_rdr = SimpleNamespace(
            head=(np.zeros((1, 1), dtype=np.float32), np.zeros(1, dtype=np.float32), 0.0),
            head_sess=object(),
            sess=object(),
            chars=fake_chars,
        )
        views = (np.full((32, 80), 255, dtype=np.uint8), np.full((32, 96), 255, dtype=np.uint8))
        fake_fwd = [
            dict(emb=np.zeros((4, 1), dtype=np.float32), lse=np.zeros(4), greedy="新聞図書費", peaks=[]),
            dict(emb=np.zeros((4, 1), dtype=np.float32), lse=np.zeros(4), greedy="新聞図書費", peaks=[]),
        ]
        for entry in (
            dict(src="新■図書費", cand="新聞図書費", views=views, is_piece=False, geom=None),
            dict(src="新■図書費", cand="新聞図書費", views=views, is_piece=False),
        ):
            # consensus_fast still adopts when geom is absent
            with (
                patch.object(policy, "_jp_verifiers", return_value=(fake_rdr, fake_rdr)),
                patch.object(policy, "checked_read", return_value=(["新聞図書費", "新聞図書費"], [0.97, 0.98])),
                patch.object(policy, "_forward_jp_views", side_effect=AssertionError("fast-path must skip CTC")),
            ):
                ok_f, _rf, meta_f, _xf = policy._verify_jp_batch([entry], fake_rdr)[0]
            self.assertTrue(ok_f)
            self.assertEqual(meta_f["jp_method"], "consensus_fast")

            # ctc_forced must reject with no fabricated geometry values
            reads = [
                (["新聞図書費", "新聞図書費"], [0.75, 0.80]),
                (["新閲図書費", "新聞図書費"], [0.60, 0.72]),
                (["新聞図書費", "新聞図書費"], [0.81, 0.82]),
            ]
            with (
                patch.object(policy, "_jp_verifiers", return_value=(fake_rdr, fake_rdr)),
                patch.object(policy, "checked_read", side_effect=reads),
                patch.object(policy, "_forward_jp_views", return_value=fake_fwd),
                patch.object(policy, "_ctc_score_pool", return_value={"新聞図書費": -0.5, "新閲図書費": -3.1}),
            ):
                ok_c, reason_c, meta_c, _xc = policy._verify_jp_batch([entry], fake_rdr)[0]
            self.assertFalse(ok_c)
            self.assertIn("計測値がない", reason_c)
            self.assertTrue(meta_c["geom_missing"])
            self.assertTrue(meta_c["blocked_by_squash"])
            for k in ("char_width", "char_aspect", "effective_rows", "squashed"):
                self.assertNotIn(k, meta_c)

    def test_jp_ctc_forced_squash_guard_leaves_fast_path_intact(self):
        fake_chars = "新聞図書費閲関"
        fake_rdr = SimpleNamespace(
            head=(np.zeros((1, 1), dtype=np.float32), np.zeros(1, dtype=np.float32), 0.0),
            head_sess=object(),
            sess=object(),
            chars=fake_chars,
        )

        # Synthetic 5-kanji narrow/squashed crop: 58px wide, 18px high -> char_width=11.6 < 13.5
        im_sq = np.full((34, 90, 3), 255, dtype=np.uint8)
        for gx in range(16, 74, 6):
            im_sq[8:26, gx : gx + 2] = 20
        for gy in range(8, 26, 2):
            im_sq[gy : gy + 1, 16:74] = 20
        gray_sq = cv2.cvtColor(im_sq, cv2.COLOR_BGR2GRAY)
        je_sq, err_sq = policy._jp_precheck(
            im_sq, gray_sq, gray_sq < 200, [0, 0, 90, 34], 0, "新■図書費", "新聞図書費", is_piece=False
        )
        self.assertIsNone(err_sq)
        self.assertTrue(je_sq["geom"]["squashed"])
        self.assertLess(je_sq["geom"]["char_width"], policy.JP_CTC_MIN_CHAR_W)
        self.assertGreaterEqual(je_sq["geom"]["eff_rows"], policy.JP_CTC_MIN_EFF_ROWS)

        # 1) consensus_fast STILL adopts the exact same squashed crop unchanged
        with (
            patch.object(policy, "_jp_verifiers", return_value=(fake_rdr, fake_rdr)),
            patch.object(policy, "checked_read", return_value=(["新聞図書費", "新聞図書費"], [0.97, 0.98])),
            patch.object(policy, "_forward_jp_views", side_effect=AssertionError("fast-path must skip CTC")),
        ):
            ok_fast, _r, meta_fast, _x = policy._verify_jp_batch([je_sq], fake_rdr)[0]
        self.assertTrue(ok_fast)
        self.assertEqual(meta_fast["jp_method"], "consensus_fast")

        # 2) ctc_forced BLOCKS the squashed crop even with strong CTC margin/NLL, keeping lattice + master ref
        fake_fwd = [
            dict(emb=np.zeros((4, 1), dtype=np.float32), lse=np.zeros(4), greedy="新聞図書費", peaks=[]),
            dict(emb=np.zeros((4, 1), dtype=np.float32), lse=np.zeros(4), greedy="新聞図書費", peaks=[]),
        ]
        read_seq = [
            (["新聞図書費", "新聞図書費"], [0.75, 0.80]),
            (["新閲図書費", "新聞図書費"], [0.60, 0.72]),
            (["新聞図書費", "新聞図書費"], [0.81, 0.82]),
        ]
        with (
            patch.object(policy, "_jp_verifiers", return_value=(fake_rdr, fake_rdr)),
            patch.object(policy, "checked_read", side_effect=read_seq),
            patch.object(policy, "_forward_jp_views", return_value=fake_fwd),
            patch.object(policy, "_ctc_score_pool", return_value={"新聞図書費": -0.5, "新閲図書費": -3.1}),
        ):
            ok_ctc, reason_ctc, meta_ctc, extra_ctc = policy._verify_jp_batch([je_sq], fake_rdr)[0]
        self.assertFalse(ok_ctc)
        self.assertIn("横潰れ", reason_ctc)
        self.assertTrue(meta_ctc["squashed"])
        self.assertTrue(meta_ctc["blocked_by_squash"])
        self.assertEqual(extra_ctc["visual_lattice"], "新{聞|閲}図書費")
        self.assertEqual(extra_ctc["master_reference"]["term"], "新聞図書費")
        self.assertFalse(extra_ctc["master_reference"]["applied_to_text"])

        # 3) Normal-width 5-kanji crop (85px wide, 18px high -> char_width=17.0) adopts via ctc_forced
        im_ok = np.full((34, 120, 3), 255, dtype=np.uint8)
        for gx in range(18, 103, 9):
            im_ok[8:26, gx : gx + 2] = 20
        for gy in range(8, 26, 2):
            im_ok[gy : gy + 1, 18:103] = 20
        gray_ok = cv2.cvtColor(im_ok, cv2.COLOR_BGR2GRAY)
        je_ok, err_ok = policy._jp_precheck(
            im_ok, gray_ok, gray_ok < 200, [0, 0, 120, 34], 0, "新■図書費", "新聞図書費", is_piece=False
        )
        self.assertIsNone(err_ok)
        self.assertFalse(je_ok["geom"]["squashed"])
        read_seq_ok = [
            (["新聞図書費", "新聞図書費"], [0.75, 0.80]),
            (["新閲図書費", "新聞図書費"], [0.60, 0.72]),
            (["新聞図書費", "新聞図書費"], [0.81, 0.82]),
        ]
        with (
            patch.object(policy, "_jp_verifiers", return_value=(fake_rdr, fake_rdr)),
            patch.object(policy, "checked_read", side_effect=read_seq_ok),
            patch.object(policy, "_forward_jp_views", return_value=fake_fwd),
            patch.object(policy, "_ctc_score_pool", return_value={"新聞図書費": -0.5, "新閲図書費": -3.1}),
        ):
            ok_norm, reason_norm, meta_norm, _extra_norm = policy._verify_jp_batch([je_ok], fake_rdr)[0]
        self.assertTrue(ok_norm, reason_norm)
        self.assertEqual(meta_norm["jp_method"], "ctc_forced")
        self.assertAlmostEqual(meta_norm["char_width"], je_ok["geom"]["char_width"], places=3)
        self.assertEqual(meta_norm["effective_rows"], je_ok["geom"]["eff_rows"])

    def test_apply_edits_populates_triage_and_handles_missing_add_and_fragment(self):
        im = np.full((120, 300, 3), 255, dtype=np.uint8)
        result = dict(
            w=300,
            h=120,
            lines=[
                dict(text="円", kind="印字", box=[[10, 10], [40, 10], [40, 35], [10, 35]]),
                dict(text="4", kind="印字", box=[[45, 10], [70, 10], [70, 35], [45, 35]]),
                dict(text="通常行", kind="印字", box=[[10, 50], [100, 50], [100, 75], [10, 75]]),
            ],
        )
        common_v = dict(
            passed=True,
            rule="verified_value",
            reason="複数モデル・字形検証が一致",
            char_count=10,
            models_agreed=4,
            views=1,
            min_peak=0.99,
            max_reject=0.02,
            max_count_error=0.05,
            shape_score=0.05,
            shape_threshold=0.20,
            pair_min=0.98,
            binary=False,
        )
        items = [
            dict(
                id=0,
                origin="label",
                kind="date",
                box=[10, 10, 140, 35],
                source="円4",
                candidate="2021-06-24",
                line_ids=[0, 1],
                duplicate_ids=[],
                alternatives=[],
                safe=True,
                conflict=False,
                unknown=False,
                partial=False,
                different=True,
                status="読み違い候補",
                action="replace",
                needs_review=True,
                auto_value=None,
                reasons=[],
                verification=dict(common_v, auto_action="fragment_replace"),
            ),
            dict(
                id=1,
                origin="label",
                kind="date",
                box=[10, 85, 150, 110],
                source="",
                candidate="2026.08.18",
                line_ids=[],
                duplicate_ids=[],
                alternatives=[],
                safe=True,
                conflict=False,
                unknown=False,
                partial=False,
                different=False,
                status="未検出",
                action="add",
                needs_review=True,
                auto_value=None,
                reasons=[],
                verification=dict(common_v, auto_action="missing_add"),
            ),
            dict(
                id=2,
                origin="line",
                kind="jp_line",
                box=[10, 50, 100, 75],
                source="通常行",
                candidate="通常行",
                line_ids=[2],
                duplicate_ids=[],
                alternatives=[],
                safe=True,
                conflict=False,
                unknown=False,
                partial=False,
                different=False,
                status="一致",
                action=None,
                needs_review=False,
                auto_value=None,
                reasons=[],
            ),
        ]
        review = dict(items=items, state="done", errors=[], rotation=0)
        policy.apply_edits(result, review, True)
        self.assertEqual(review["auto_policy"], "print-consensus-4")
        self.assertEqual(review["auto_applied"], 2)
        self.assertEqual(review["text"], "2021-06-24\n通常行\n2026.08.18")
        self.assertEqual(review["triage_counts"], dict(adopted=2, matched=1, rejected=0))
        self.assertEqual([i["triage"] for i in items], ["adopted", "adopted", "matched"])


class RegisteredPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = demo_assist.SAMPLES[0].read_bytes()
        cls.im = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), 1)
        cls.ref = demo_assist.reference(raw)
        h, w = cls.im.shape[:2]
        page = demo_assist.match(cls.ref, w, h)
        fields = {i["id"]: i["box"] for i in page["fields"]}
        cls.base = dict(w=w, h=h, lines=[], profile="commercial_int8")
        for key, text in (
            ("r5c3", RAW),
            ("r6c4", "Y-1524600"),
            ("r6c2", "-6,281.436.25"),
            ("r3c4", "C-6553312"),
            ("r5c4", "IW-9351875"),
        ):
            x, y, r, b = fields[key]
            cls.base["lines"].append(
                dict(
                    text=text,
                    kind="印字",
                    box=[[x, y], [r, y], [r, b], [x, b]],
                    src="det",
                    check=False,
                    conf=0.999,
                )
            )

    def test_single_isolated_code_lacks_column_support(self):
        for n in (3, 4):
            result = dict(self.base, lines=self.base["lines"][:n])
            a = demo_assist.review(self.im, result, self.ref)
            code = next(i for i in a["items"] if i["field_id"] == "r6c4")
            self.assertEqual(code["verification"]["column_support"], n - 3)
            self.assertIsNone(code["auto_value"])
            self.assertEqual(code["triage"], "rejected")

    def test_registered_fax_and_original_line_scores(self):
        before = deepcopy(self.base)
        a = demo_assist.review(self.im, self.base, self.ref)
        self.assertEqual(a["state"], "done")
        self.assertEqual(a["auto_policy"], "print-consensus-4")
        # r5c3 date_marks, r6c4 missing_character (column supported), r6c2 explicit-minus amount_group,
        # plus 14 omitted expected fields recovered via missing_add (partial self.base has 5/36 lines)
        self.assertEqual(a["auto_applied"], 17)
        self.assertEqual(
            a["text"].splitlines()[:5],
            ["2033.09.27", "VY-1524600", "-6,281,436.25", "C-6553312", "IW-9351875"],
        )
        self.assertEqual(len(a["text"].splitlines()), 19)
        self.assertEqual(a["triage_counts"]["adopted"], 17)
        self.assertFalse(a["coverage_verified"])
        self.assertEqual(self.base, before)
        with patch.object(
            policy, "assess", side_effect=AssertionError("must not be called")
        ) as check:
            b = demo_assist.review(self.im, self.base, self.ref, auto_apply=False)
            check.assert_not_called()
        self.assertEqual(b["text"], "\n".join(i["text"] for i in before["lines"]))
        self.assertFalse(b["auto_enabled"])
        self.assertEqual(b["triage_counts"]["adopted"], 0)
        self.assertEqual(b["needs_review"], a["needs_review"] + 17)

    def test_verifier_failures_keep_all_candidates_and_original_output(self):
        for target, effect in (
            ("checked_read", dict(side_effect=RuntimeError("model unavailable"))),
            ("load_recheck", dict(return_value=SimpleNamespace(sha256="wrong model"))),
        ):
            with self.subTest(target=target):
                policy._compact.cache_clear()
                self.addCleanup(policy._compact.cache_clear)
                with (
                    patch.object(policy, target, **effect) as verifier,
                    redirect_stderr(io.StringIO()),
                ):
                    a = demo_assist.review(self.im, self.base, self.ref)
                verifier.assert_called()
                self.assertEqual(a["state"], "partial")
                self.assertEqual(a["auto_applied"], 0)
                self.assertTrue(a["errors"])
                self.assertEqual(
                    a["text"], "\n".join(i["text"] for i in self.base["lines"])
                )
                self.assertTrue(all(i["auto_value"] is None for i in a["items"]))

    def test_incomplete_inventory_and_zero_detections_never_publish_a_guess(self):
        result = dict(self.base, lines=[])
        page = deepcopy(demo_assist.match(self.ref, result["w"], result["h"]))
        with (
            patch.object(demo_assist, "match", return_value=page),
            patch.object(
                demo_assist, "_missing", return_value=[{"row": 9, "field": "X"}]
            ),
        ):
            a = demo_assist.review(self.im, self.base, self.ref)
        self.assertEqual(a["state"], "partial")
        self.assertEqual(a["auto_applied"], 0)
        a = demo_assist.review(self.im, result, self.ref)
        self.assertEqual(a["matched_fields"], a["expected"])
        self.assertEqual(a["matched_fields"], 36)
        self.assertEqual(a["auto_applied"], 18)
        self.assertTrue(
            {"2033/09/12", "-6,281,436.25", "VY-1524600"} <= set(a["text"].splitlines())
        )
        blank_im = np.full_like(self.im, 255)
        b_blank = demo_assist.review(blank_im, result, self.ref)
        self.assertEqual(b_blank["auto_applied"], 0)
        self.assertEqual(b_blank["text"], "")


if __name__ == "__main__":
    unittest.main()
