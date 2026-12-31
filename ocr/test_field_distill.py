"""Offline checks for paired distortions, label masking and strictly opt-in audit decisions."""

import copy
import csv
import importlib.util
import io
import json
import random
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from field_audit import bundle, line_review
from field_audit.confirmation import NUMBER, confirm, plausible_date
from field_audit.decision import decide
from field_audit.illumination import compensate
from field_audit.pair_check import EXTENDED, LABELS, groups, hold_ambiguous, relative_x
from field_audit.provenance import fingerprint, optional_heads
from field_distill import cache
from field_distill.degrade import MODES, lost_glyphs, simulate
from field_distill.materials import MODEL_ID, REV
from field_distill.paper import load_bank
from field_distill.sources import read_json, risk_sources

ROOT = Path(__file__).resolve().parent / "field_distill"
TORCH = importlib.util.find_spec("torch") is not None


def approved(text="12,300.00", kind="amount"):
    return dict(
        auto_value=text,
        candidate=text,
        display=text,
        source_text=text,
        image={"binary": True, "effective_rows": 12},
        status="確定",
        kind=kind,
        reasons=[],
        coverage_verified=True,
        readings=[{"text": text}],
    )


class Paper(unittest.TestCase):
    def test_diagnostic_font_never_used_for_print_retraining(self):
        from field_distill.sources import checked
        from field_distill.styles import HELD, LOCK, PIN

        spec = read_json(checked(LOCK, PIN))
        train = {k for k, e in spec["faces"].items() if e["usage"] != "diagnostic"}
        reserved = spec["faces"].keys() - train
        self.assertEqual(reserved, {HELD})
        self.assertEqual(len(train), 7)
        self.assertEqual({e["license"] for e in spec["faces"].values()}, {"OFL-1.1"})
        self.assertEqual(len({e["sha256"] for e in spec["faces"].values()}), 8)
        for key in ("newprint", "newstyles"):
            self.assertEqual(len(read_json(ROOT / (key + ".lock.json"))["sha256"]), 64)

    def test_alternate_print_is_disjoint_and_has_a_zero_ink_control(self):
        from field_distill.reprint import MODES, H, W, indices, recopy, N, LINES

        choice = indices()
        self.assertEqual(len(set(choice)), N)
        self.assertGreaterEqual(choice.min(), 0)
        self.assertLess(choice.max(), LINES)
        np.testing.assert_array_equal(indices(), choice)
        clear = np.full((H, W), 255, dtype=np.uint8)
        material = np.random.default_rng(9).normal(size=(3, 24, 40)).astype(np.float32)
        for mode in sorted(set(MODES)):
            for paper in (None, material):
                im, ink = recopy(clear, mode, 875, paper)
                self.assertEqual(clear.shape, im.shape)
                self.assertFalse(np.any(ink))
                filled = clear.copy()
                filled[8:16, 10:20] = 0
                image, ink = recopy(filled, mode, 875, paper)
                self.assertGreater(ink.max(), 30)
                np.testing.assert_array_equal(ink, cv2.subtract(im, image))

    @classmethod
    def setUpClass(cls):
        cls.sha = read_json(ROOT / "paper.lock.json")["sha256"]
        cls.bank = load_bank(ROOT / "material_bank", cls.sha)

    def test_material_digest_and_size(self):
        self.assertEqual(self.bank.shape, (128, 3, 24, 40))
        meta = read_json(ROOT / "material_bank" / "paper.json")
        self.assertEqual(meta["generator"], MODEL_ID)
        self.assertEqual(meta["revision"], REV)
        self.assertGreater(len({p.tobytes() for p in self.bank}), 120)

    def test_only_registered_training_inputs_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "manifest.json").write_text('{"documents":[]}')
            with self.assertRaises(ValueError):
                risk_sources(p)
            for name in ["paper.json", "paper.npy"]:
                shutil.copyfile(ROOT / "material_bank" / name, p / name)
            with (p / "paper.npy").open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                load_bank(p, self.sha)

    def test_counterfactual_removes_background_for_every_mode(self):
        a = np.full((48, 256), 255, np.uint8)
        for i, mode in enumerate(MODES):
            for material in [None, self.bank[11]]:
                first, signal = simulate(a, mode, 27491 + i, material)
                self.assertEqual(first.shape, a.shape)
                self.assertFalse(signal.any(), mode)
                self.assertTrue(np.array_equal(first, simulate(a, mode, 27491 + i, material)[0]))

    def test_small_print_is_paired_and_missing_ink_is_masked(self):
        from field_distill import microprint as mp

        values = [mp.alternatives(random.Random(i)) for i in range(800)]
        self.assertTrue(all(x != y and max(len(x), len(y)) <= 24 for x, y in values))
        self.assertTrue(any(a == "-" + b for a, b in values))
        self.assertTrue(any("00" in a and "88" in b for a, b in values))
        page = np.full((72, 300), 255, np.uint8)
        a = page.copy()
        a[25:32, 20:54] = a[16:52, 70:88] = 0
        boxes = np.array([[20, 25, 54, 32], [70, 16, 88, 52]])
        hidden = 255 - a
        hidden[26:32, 20:54] = 0
        self.assertTrue(mp.uncertain(a, hidden, boxes))
        self.assertFalse(mp.uncertain(a, 255 - a, boxes))
        for mode in set(mp.MODES):
            params = (mode, 6, 1.1, 99, 19543797, self.bank[3])
            read, blank = mp.scan(a, *params)
            other, _ = mp.scan(page, *params)
            self.assertTrue(np.array_equal(blank, other))
            self.assertFalse(np.any(cv2.absdiff(read, blank)[:, 222:]))
            self.assertGreater(cv2.subtract(blank, read)[:, 18:60].max(), 60)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "input.json").write_text("{}")
            with self.assertRaises(ValueError):
                mp.load(p)

    def test_identical_scan_cannot_teach_both_labels(self):
        from unittest.mock import patch
        from field_distill import microprint as mp

        example = np.full((72, 300), 255, np.uint8)
        example[15:55, 18:112] = 3
        boxes = np.array([[18, 15, 112, 55]])
        with (
            patch.object(mp, "alternatives", return_value=("6", "8")),
            patch.object(mp, "render", return_value=(example, boxes)),
        ):
            rows, _, equal = mp.create(83, ["dummy"], self.bank)
        self.assertTrue(equal)
        self.assertEqual(rows["reject"].tolist(), [1, 1])
        self.assertEqual(rows["length"].tolist(), [-1, -1])
        self.assertGreater(int(rows["image"].sum()), 0)
        for col in ("label", "center", "reference"):
            self.assertFalse(rows[col].any())

    def test_second_exposure_uses_the_identical_scanner_for_its_blank(self):
        from field_distill.jp_press import H, MODE, W, exposure

        empty = np.full((H, W), 255, np.uint8)
        original = empty.copy()
        original[5:25, 30:39] = 0
        for i, mode in enumerate(MODE):
            seed = 17491 + i
            blank, none = exposure(empty, mode, seed, self.bank[i])
            scanned, evidence = exposure(original, mode, seed, self.bank[i])
            self.assertFalse(none.any(), mode)
            self.assertTrue(np.array_equal(evidence, cv2.subtract(blank, scanned)), mode)
            self.assertGreater(evidence[8:21, 32:36].max(), 25, mode)
            self.assertFalse(evidence[:, 160:].any(), mode)
        with self.assertRaises(ValueError):
            exposure(empty, "unused", 0, self.bank[0])

    def test_letter_controls_share_ink_position_and_hide_the_evaluation_fonts(self):
        from PIL import Image
        from field_distill import jp_short, jp_singles

        self.assertTrue(set(jp_short.HOLD["dev"]).isdisjoint(jp_short.HOLD["exam"]))
        self.assertEqual(dict(jp_short.SEEDS).keys(), {"dev", "exam"})
        for name in ("dev", "exam"):
            controls = list(jp_short.entries(name))
            self.assertEqual(len(controls), len(set(controls)))
            self.assertEqual({r[0] for r in controls}, set(jp_short.HOLD[name]))
        for i in range(16):
            canvas = jp_singles.borders(random.Random(i))
            self.assertTrue(np.array_equal(canvas, jp_singles.borders(random.Random(i))))
            self.assertTrue(np.all(canvas[13:19, 9:] == 255))
        empty = np.full((32, 144), 255, np.uint8)
        one = empty.copy()
        one[15:18, 46:72] = 13

        def render(image):
            return {
                mode: data.copy() for mode, data in jp_short.views(random.Random(768), Image.fromarray(image))
            }

        visible, blank = render(one), render(empty)
        self.assertEqual(tuple(visible), jp_short.STYLES)
        for mode in visible:
            delta = cv2.subtract(blank[mode], visible[mode])
            self.assertGreater(delta.max(), 32)
            self.assertFalse(delta[:, 100:].any())

    def test_material_changes_appearance_but_does_not_introduce_ink(self):
        a = np.full((32, 320), 255, np.uint8)
        a[9:23, 35:65] = 0
        image, signal = simulate(a, "camera", 9822, self.bank[3])
        plain, _ = simulate(a, "camera", 9822)
        self.assertFalse(np.array_equal(image, plain))
        self.assertGreater(signal[10:22, 40:60].max(), 30)
        self.assertFalse(signal[:, 150:].any())

    def test_erased_sign_has_no_transcript_density_or_teacher_label(self):
        original = np.full((40, 180), 255, np.uint8)
        original[18:21, 12:24] = 0
        original[6:32, 35:48] = 0
        boxes = np.array([[12, 18, 24, 21], [35, 6, 48, 32]])
        signal = 255 - original
        signal[:, :30] = 0
        self.assertEqual(lost_glyphs(original, signal, boxes), [0])
        self.assertEqual(lost_glyphs(original, 255 - original, boxes), [])
        sample = np.zeros(1, dtype=cache.DTYPE)
        cache.pair(sample[0], signal, 255 - original, "-1", boxes, True, "normal")
        self.assertEqual(int(sample["length"][0]), -1)
        self.assertEqual(int(sample["reject"][0]), 1)
        for key in ("label", "reference", "center"):
            self.assertFalse(sample[key].any())

    def test_light_preserves_paper_checks_and_geometry(self):
        a = np.tile(np.linspace(145, 249, 244, dtype=np.uint8), (52, 1))
        a[13:38, 55:61] = 8
        ink = cv2.absdiff(a, int(np.median(a)))
        before = ink.copy()
        meta = dict(blank=False, binary=False, stamp=False, ink_pixels=200, edge=False)
        for reason in ["blank", "binary", "stamp"]:
            self.assertIs(compensate(a, 0, None, {**meta, reason: True}, ink), ink)
        mask = np.zeros_like(a, dtype=bool)
        mask[20:23, 55:61] = 1
        adj = compensate(a, 0, mask, meta, ink)
        self.assertFalse(np.shares_memory(adj, ink))
        self.assertFalse(adj[mask].any())
        self.assertTrue(np.array_equal(ink, before))
        self.assertTrue(np.array_equal(adj, compensate(np.rot90(a, -1), 90, np.rot90(mask, -1), meta, ink)))


class HumanReview(unittest.TestCase):
    def test_repeat_grid_loses_no_observed_pixel_in_any_orientation(self):
        rng = np.random.default_rng(81391)
        source = rng.integers(0, 2, (20, 97), np.uint8) * 255
        fax = cv2.resize(source, (173, 32), interpolation=cv2.INTER_NEAREST)
        grid = line_review.fax_grid(fax)
        self.assertIsNotNone(grid)
        small = line_review.samples(fax, grid)
        self.assertTrue(np.array_equal(small, source))
        self.assertTrue(np.array_equal(small[np.ix_(*grid)], fax))
        box = (7, 3, 160, 29)
        for turn in range(4):
            raw = np.rot90(fax[3:29, 7:160], turn)[1:-1]
            compact = line_review.samples(raw, grid, box, turn, (1, len(raw) + 1))
            ids = np.rot90(np.arange(fax.size).reshape(fax.shape)[3:29, 7:160], turn)[1:-1]
            y, x = np.unravel_index(ids, fax.shape)
            ref = source[grid[0][y], grid[1][x]]
            self.assertTrue(np.array_equal(raw, ref))
            key = grid[0][y] * 97 + grid[1][x]
            keep_row = np.r_[True, np.diff(key[:, 0]) != 0]
            keep_col = np.r_[True, np.diff(key[0]) != 0]
            self.assertTrue(np.array_equal(compact, raw[np.ix_(keep_row, keep_col)]))
        self.assertEqual([s for s, v in line_review.retry_crops(fax)], ["fax", "fax_narrow", "fax_wide"])
        fax[6, 1] = 254
        self.assertIsNone(line_review.fax_grid(fax))
        self.assertIsNone(line_review.fax_grid(source))
        self.assertIsNone(line_review.fax_grid(np.zeros_like(fax)))

    def test_visible_spacing_is_a_hint_only_and_needs_consistent_split_reads(self):
        im = np.full((32, 112), 255, np.uint8)
        for x in (6, 13, 20, 26, 55, 62, 69, 75):
            im[5:27, x : x + 4] = 0
        self.assertEqual(line_review.spacing(im), [(30, 55)])
        self.assertFalse(line_review.spacing(im[:, :49]))
        for labels, reliability, expected in [
            (["区", "分"], 0.90, True),
            (["取", "分"], 0.96, False),
            (["区", "分"], 0.54, False),
            (["区分", ""], 0.91, False),
        ]:
            entry = dict(candidate="区分", auto_value=None)
            line_review.layout_hints([im], [entry], lambda parts: (labels, [reliability] * len(parts)))
            self.assertEqual(entry["candidate"], "区分")
            self.assertIsNone(entry["auto_value"])
            self.assertEqual(entry.get("layout_candidate"), "区　分" if expected else None)

    def test_line_focus_keeps_whole_width_and_isolated_dots(self):
        sheet = np.full((85, 185), 255, np.uint8)
        sheet[32:52, 31:78:6] = 0
        sheet[22, 140] = 0
        sub, (y, b) = line_review.focus_line(sheet)
        self.assertGreater(y, 0)
        self.assertLess(b, len(sheet))
        self.assertLess(y, 22)
        np.testing.assert_array_equal(sub, sheet[y:b])
        self.assertEqual(np.sum(sub == 0), np.sum(sheet == 0))
        # A horizontal minus or a plain background must not be enlarged into a letter.
        sheet[:] = 255
        self.assertEqual(line_review.focus_line(sheet)[1], (0, 85))
        sheet[41:43, 12:52] = 0
        self.assertEqual(line_review.focus_line(sheet)[1], (0, 85))

    def test_japanese_review_preserves_ledger_states_and_escapes_suggestions(self):
        from field_audit.__main__ import review_csv
        from field_audit.ledger import process_page, reconcile_document, reconcile_intake
        from field_audit.review import write_review
        from test_field_audit import fixture, Policy, Reader

        image, spec, raw = fixture()
        spec["rotation"] = 90
        spec["fields"][0].update(kind="jp_line")
        spec["fields"][1].update(kind="jp_line")
        spec["fields"][3].update(kind="jp_line")
        raw["lines"].pop(1)
        value = "  =<img src=external>"

        def review(crops):
            self.assertEqual(len(crops), 2)
            rot = np.rot90(cv2.cvtColor(image[:40, :80], cv2.COLOR_BGR2GRAY))
            np.testing.assert_array_equal(crops[0], line_review.prepare_line(rot))
            return [dict(original="@original", candidate=value, auto_value=None, readings=[]) for _ in crops]

        original = process_page(image, spec, raw, Reader(), Policy())
        page = process_page(image, spec, raw, Reader(), Policy(), line_reviewer=review)
        for f, g in zip(original["fields"], page["fields"], strict=True):
            for k in ("status", "auto_value", "source_text", "candidate", "coverage_verified", "display"):
                self.assertEqual(f.get(k), g.get(k))
        first, missing, num, blank = page["fields"]
        self.assertEqual(first["source_text"], "1")
        self.assertEqual(missing["status"], "未検出")
        self.assertEqual(missing["line_review"]["candidate"], value)
        self.assertIsNone(missing["auto_value"])
        self.assertEqual(blank["status"], "確認済み空欄")
        self.assertNotIn("line_review", blank)
        self.assertNotIn("line_review", num)
        doc = dict(id="jp", pages=[spec], file="missing.png")
        manifest = dict(documents=[doc])
        report = reconcile_intake(manifest, [reconcile_document(doc, [page], actual_count=1)])
        report["run"] = dict(
            dpi=216, engine="python", profile="commercial_int8", line_review={"student": "unit"}
        )
        stream = io.StringIO()
        review_csv(report, stream)
        rows = list(csv.reader(io.StringIO(stream.getvalue())))
        self.assertTrue(all(len(row) == 12 for row in rows))
        self.assertEqual(rows[2][-2:], ["'" + value, "'@original"])
        self.assertEqual(rows[4][-2:], ["", ""])
        stream = io.StringIO()
        write_review(report, manifest, Path.cwd(), stream)
        self.assertIn("和文再読の参考候補", stream.getvalue())
        self.assertNotIn("<img src=external>", stream.getvalue())

    def test_skip_unavailable_japanese_line_and_keep_invalid_crop(self):
        bad = dict(kind="jp_line", status="処理失敗", reasons=[], image=None)
        tiny = dict(
            kind="jp_line",
            status="要確認",
            auto_value=None,
            rotation=0,
            box=[0, 0, 8, 1],
            reasons=[],
            image={"blank": False},
        )
        line_review.attach(
            np.zeros((1, 8, 3), np.uint8), [bad, tiny], lambda x: self.fail("invalid line submitted")
        )
        self.assertNotIn("line_review", bad)
        self.assertEqual(tiny["reasons"], ["line_crop_unavailable"])
        self.assertIsNone(tiny["auto_value"])

    policy = {"reprint_limit": 0.005}

    def test_amount_locales_and_conflicts_only_veto(self):
        for amount in ("-1,203.48", "1234", "+10.233.554,5", "0,99", "5.647"):
            item = approved(amount)
            self.assertIs(confirm(item, self.policy), item)
        for amount in ("5,643,77", "1.66.2", "1,", "8-100", "1.008,002,65"):
            self.assertFalse(NUMBER.fullmatch(amount))
            field = approved(amount)
            revised = confirm(field, self.policy)
            self.assertEqual(revised["candidate"], amount)
            self.assertIsNone(revised["auto_value"])
            self.assertFalse(revised["coverage_verified"])
        item = dict(approved("10.010"), source_text="10,010")
        self.assertIn("scan_amount_conflict", confirm(item, self.policy)["reasons"])

    def test_reprinted_missing_sign_and_earlier_reviews(self):
        scan = dict(score=0.92, threshold=0.11, phase_loss=0.008, stroke_loss=0.004)
        f = dict(approved("81,900"), image=dict(binary=False, rescan=scan))
        before = copy.deepcopy(f)
        r = confirm(f, self.policy)
        self.assertEqual(f, before)
        self.assertIn("reprocessed_sign_risk", r["reasons"])
        self.assertEqual(r["candidate"], "81,900")
        self.assertIsNone(r["auto_value"])
        for score in (None, float("nan"), 1.1):
            scan["score"] = score
            self.assertIn("unverified_scan", confirm(f, self.policy)["reasons"])
        for status in ("部分不明", "未検出", "要確認", "読取不能", "確認済み空欄", "処理失敗"):
            hold = dict(f, status=status, auto_value=None)
            self.assertIs(confirm(hold, self.policy), hold)

    def test_date_and_account_validation_never_selects_a_format(self):
        for date in ("2024-02-29", "10.12.1993", "02/29/2024", "20261219"):
            self.assertTrue(plausible_date(date))
        for bad in ("2023-02-29", "99/99/2023", "2019-01/01", "2024/81/14", "2023-0B-21"):
            self.assertIsNone(confirm(approved(bad, "date"), self.policy)["auto_value"])
        account = approved("4/0451/049", "account")
        self.assertIsNone(confirm(account, self.policy)["auto_value"])
        account["allowed_chars"] = "0123456789/"
        self.assertIs(confirm(account, self.policy), account)

    def test_binary_scan_resolution_can_only_withhold(self):
        from field_distill.release import EXTENDED_REVIEW

        policy = EXTENDED_REVIEW["confirmation"]
        f = approved("670083928", "account")
        self.assertIs(confirm(f, policy), f)
        for rows in (None, 4, 7, True, float("nan")):
            f["image"].update(binary=True, band_height=28, effective_rows=rows)
            result = confirm(f, policy)
            self.assertIn("undersampled_binary", result["reasons"])
            self.assertIsNone(result["auto_value"])
            self.assertEqual(f["auto_value"], result["candidate"])
            self.assertIs(confirm(f, self.policy), f)
        f["image"].update(binary=False, effective_rows=6)
        self.assertIs(confirm(f, policy), f)
        f["image"].update(binary=True, effective_rows=8)
        self.assertIs(confirm(f, policy), f)

    def test_id_needs_all_views_and_independent_shape(self):
        from field_distill.release import EXTENDED_REVIEW

        policy = EXTENDED_REVIEW["confirmation"]
        f = approved("A2", "id")
        f["shape_check"] = {"score": 0.08}
        f["readings"] = [dict(text="A2", reject=0.01, peaks=[{"p": 0.99}, {"p": 0.99}])] * 2
        self.assertIs(confirm(f, policy), f)
        for changes in (
            dict(image=dict(binary=False)),
            dict(source_text="42"),
            dict(shape_check={"score": 0.90}),
            dict(shape_check={"score": float("nan")}),
            dict(readings=[]),
            dict(readings=[dict(f["readings"][0], reject=0.9)]),
            dict(readings=[dict(f["readings"][0], peaks=[{"p": 0.999}])]),
            dict(readings=[dict(f["readings"][0], text="AZ"), *f["readings"]]),
        ):
            held = confirm(dict(f, **changes), policy)
            self.assertIsNone(held["auto_value"])
            self.assertEqual(held["candidate"], "A2")
            self.assertIn(held["reasons"][0], {"unverified_id_read", "unverified_id_shape"})

    def test_id_margins_and_weak_letters_do_not_rewrite_a_reference(self):
        from field_distill.release import EXTENDED_REVIEW

        policy = EXTENDED_REVIEW["confirmation"]
        for text, confidence, expected in (
            ("A,", 0.99, False),
            (".A", 0.99, False),
            ("A.O", 0.8, False),
            ("A0", 0.8, False),
            ("A.Z", 0.99, True),
        ):
            f = approved(text, "id")
            f["shape_check"] = {"score": 0.01}
            f["readings"] = [dict(text=text, reject=0.001, peaks=[{"p": confidence} for _ in text])]
            out = confirm(f, policy)
            self.assertEqual(out["auto_value"], text if expected else None)
            self.assertEqual(out["candidate"], text)

    def test_account_disagreement_tightens_only_the_local_check(self):
        rule = dict(model="h", alphabet=EXTENDED, thresholds={"0123456789": 0.1}, disputed_account=0.8)
        f = approved("0", "account")
        p = [0.0] * (1 + len(EXTENDED))
        p[EXTENDED.index("0")], p[EXTENDED.index("O")] = 0.7, 0.3
        f["pair_check"] = dict(model="h", slots=[dict(index=0, p=p)])
        self.assertIs(hold_ambiguous(f, rule), f)
        held = hold_ambiguous(dict(f, source_text="O"), rule)
        self.assertIsNone(held["auto_value"])
        self.assertEqual(held["candidate"], "0")

    def test_missing_observation_does_not_become_a_blank(self):
        risk = SimpleNamespace(
            config=dict(shapes={"view": "tests"}, pairs={"alphabet": EXTENDED}, confirmation=self.policy)
        )
        held = decide({"source_text": "", "error": "missing_crop"}, risk)
        self.assertEqual(held["status"], "未検出")
        self.assertIsNone(held["auto_value"])

    def test_malformed_local_vote_cannot_change_spelling(self):
        f = approved("O", "id")
        rule = dict(alphabet=LABELS, model="h", thresholds={"0O": 0.8})
        f["pair_check"] = dict(model="h", slots=[{"index": 0, "p": [0.01, 0.99, 0, 0, 0, 0, 0]}])
        self.assertIs(hold_ambiguous(f, rule), f)
        for values in (
            [0.98, 0.02, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1],
            [0, float("nan"), 0, 0, 0, 0, 0],
            [],
        ):
            f["pair_check"]["slots"][0]["p"] = values
            held = hold_ambiguous(f, rule)
            self.assertEqual(held["ambiguous_indices"], [0])
            self.assertIsNone(held["auto_value"])
            self.assertEqual(held["display"], "O")
        f["pair_check"]["slots"] = []
        self.assertIsNone(hold_ambiguous(f, rule)["auto_value"])

    def test_rotated_centers_and_inapplicable_labels(self):
        self.assertEqual(
            [relative_x((20, 30), (10, 15, 100, 70), a) for a in (0, 90, 180, 270)], [10, 15, 80, 40]
        )
        self.assertEqual(groups("date", EXTENDED), ())
        self.assertIn("0123456789", groups("account", EXTENDED))
        previous = dict(approved("0", "id"), status="要確認", auto_value=None)
        self.assertIs(hold_ambiguous(previous, {}), previous)

    def test_line_review_never_auto_accepts_even_agreement_or_blank(self):
        def fake(crops):
            return ["同じ", ""], [0.999, 1.0]

        results = list(line_review.suggest([0, 1], fake, fake))
        self.assertTrue(all(r["auto_value"] is None and r["agree"] for r in results))
        self.assertEqual(line_review.prepare_line(np.zeros((50, 165), np.uint8)).shape, (32, 106))
        with self.assertRaises(ValueError):
            line_review.prepare_line(np.zeros((1, 10), np.uint8))
        with self.assertRaises(ValueError):
            list(line_review.suggest([0], fake, fake))

    def test_retry_never_invents_text_or_breaks_a_tie(self):
        image = np.full((32, 61), 255, np.uint8)
        calls = []

        def reader(crops):
            calls.append(len(crops))
            if len(calls) == 1:
                return ["", "確", "未", "誤", "有"], [0.12, 0.99, 0.81, 0.84, 0.9]
            return ["末", "未", "末", "正", "正", "証", "", "", ""], [0.90] * 9

        strings, scores, audit = line_review.read_lines(reader, [image] * 5, retry=True)
        self.assertEqual(calls, [5, 9])
        self.assertEqual(strings, ["", "確", "未", "正", "有"])
        self.assertEqual([len(a) for a in audit], [0, 0, 4, 4, 4])
        self.assertEqual(scores[3], 0.9)
        self.assertEqual(audit[3][0]["text"], "誤")
        self.assertEqual(audit[2][0]["confidence"], 0.81)

    def test_interior_retry_can_find_a_missed_glyph_without_declaring_a_blank(self):
        crop = np.full((32, 160), 255, np.uint8)
        crop[14:16, 61:84] = 0
        self.assertIsNone(line_review.between_rules(crop))
        crop[2:4] = 0
        self.assertIsNone(line_review.between_rules(crop))
        crop[28:30] = 0
        self.assertIsNotNone(line_review.between_rules(crop))

        def votes(first, retry, score):
            def reader(arr):
                return ([first], [0.3]) if len(arr) == 1 else ([retry] * 3, [score] * 3)

            return line_review.read_lines(reader, [crop], retry=True)

        self.assertEqual(votes("", "一", 0.84)[0], ["一"])
        self.assertEqual(votes("", "一", 0.24)[0], [""])
        self.assertEqual(votes("一", "", 0.97)[0], ["一"])
        crop[14:16] = 255
        self.assertEqual(votes("", "工", 0.96)[2], [[]])
        result, scores, evidence = votes("二", "", 0.0)
        self.assertEqual(result, [""])
        self.assertEqual(scores, [0])
        self.assertEqual(evidence[0][0]["withheld"], "rule_only")
        self.assertEqual(evidence[0][0]["text"], "二")
        self.assertEqual(votes("二", "二", 0.6)[0], ["二"])
        crop[13, 50] = 237
        self.assertEqual(votes("二", "", 0.0)[0], ["二"])

    def test_missing_or_nonfinite_line_votes(self):
        image = np.zeros((32, 61), np.uint8)

        def weaker(x):
            return (["日"], [0.93]) if len(x) == 1 else (["目"] * 3, [0.89] * 3)

        self.assertEqual(line_review.read_lines(weaker, [image], retry=True)[0], ["日"])
        for invalid in [([], []), (["仮"], [float("nan")]), (["仮"], [1.2]), (["仮"], [-0.3])]:
            with self.assertRaises(ValueError):
                line_review.read_lines(lambda crops: invalid, [image], retry=True)
            with self.assertRaises(ValueError):
                line_review.read_lines(
                    lambda crops: (["仮"], [0.9]) if len(crops) == 1 else invalid, [image], retry=True
                )

    def test_incomplete_student_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            pin = Path(tmp) / "empty.json"
            pin.write_text(json.dumps({"student": {}, "shared": {}}))
            with self.assertRaises(ValueError):
                bundle.check_student(Path(tmp), pin)


class SanityChecks(unittest.TestCase):
    def test_count_drift_uses_full_map_and_independent_label_check(self):
        from field_distill.density_guard import compare

        ref = np.zeros((30, 144), dtype=np.float32)
        ref[:, :4] = 1
        lengths = np.full(30, 4)
        self.assertTrue(compare(ref, ref, lengths)["pass"])
        # Small errors at each background position can add up to many extra characters.
        self.assertFalse(compare(ref, np.maximum(ref, 0.03125), lengths)["pass"])
        self.assertFalse(compare(ref, ref, 2 * lengths)["pass"])
        with self.assertRaises(ValueError):
            compare(ref, np.zeros((30, 145)), lengths)
        with self.assertRaises(ValueError):
            compare(ref, np.full_like(ref, np.nan), lengths)

    def test_punctuation_teacher_requires_both_originals(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Teacher verification is only used in training")
        from field_distill.printed import require_twins

        original = torch.tensor([True, False, False, True, True, True, True])
        self.assertEqual(require_twins(original, 6).tolist(), [False] * 4 + [True] * 3)
        self.assertTrue(original[0])
        with self.assertRaises(ValueError):
            require_twins(original, 5)


class PrintOnly(unittest.TestCase):
    def test_average_requires_five_distinct_matched_children(self):
        from field_audit.print_only import verify_average

        members = {
            "print_" + k: dict(parts=1, steps=20000, recipe=str(i) * 64, checkpoint="a" * 64, body="b" * 64)
            for i, k in enumerate(("keep", "flat", "paper", "style", "varied"))
        }
        data = dict(teacher="self_ema", steps=0, average=dict(rule="mean", members=members))
        verify_average(data)
        data["average"]["rule"] = "anchor"
        with self.assertRaises(ValueError):
            verify_average(data)
        members["print_kd"] = dict(parts=5, steps=48000, recipe="8" * 64, checkpoint="a" * 64, body="b" * 64)
        verify_average(data)
        members["print_flat"]["recipe"] = members["print_keep"]["recipe"]
        with self.assertRaises(ValueError):
            verify_average(data)

    def test_average_respects_anchor_and_rejects_incompatible_tensors(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is only needed for training")
        from field_distill.print_mean import combine

        self.assertEqual(
            combine([({"w": torch.tensor(5.0)}, 5), ({"w": torch.tensor(-1.0)}, 1)])["w"].item(), 4.0
        )
        with self.assertRaises(ValueError):
            combine([({"w": torch.tensor(float("nan"))}, 1)])
        with self.assertRaises(ValueError):
            combine([({"w": torch.tensor([5.0])}, 1), ({"w": torch.tensor(4.0)}, 1)])

    def test_single_reader_never_claims_independent_verification(self):
        from field_audit.print_only import PrintReviewer

        obj = PrintReviewer.__new__(PrintReviewer)
        obj.retry = False
        obj.reader = lambda a: (["期末"] * len(a), np.ones(len(a)))
        (proposed,) = obj([np.full((32, 121), 245, np.uint8)])
        self.assertIsNone(proposed["agree"])
        self.assertIsNone(proposed["original"])
        self.assertIsNone(proposed["auto_value"])
        self.assertEqual(proposed["status"], "要確認")
        self.assertEqual(proposed["candidate"], "期末")

    def test_no_unverified_print_weights_or_external_initialization(self):
        from field_audit.print_only import SOURCES, PARTS, validate
        from field_audit.provenance import digest

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for name in PARTS:
                (path / name).write_bytes(b"local")
            alphabet = "".join(chr(i) for i in range(0x4E00, 0x4E00 + 3352))
            (path / "chars.txt").write_bytes(alphabet.encode("utf8"))
            sources = {k: "a" * 64 for k in SOURCES}
            obj = dict(
                **sources,
                initial="random",
                teacher=None,
                models={k: digest(path / k) for k in PARTS},
                characters=len(alphabet),
                stats=[dict(step=10, match=0)],
                steps=10,
                draws=dict(primary=30),
                hard=3,
            )
            metadata = path / "training.json"
            for change in (
                dict(initial="h1"),
                dict(parent="prior"),
                dict(teacher="self_ema"),
                dict(paper="b" * 64),
            ):
                metadata.write_text(json.dumps({**obj, **change}), encoding="utf8")
                with self.assertRaises(ValueError):
                    validate(path, sources, None)
            metadata.write_text(json.dumps(obj), encoding="utf8")
            self.assertEqual(validate(path, sources, None), obj)
            (path / "line_head_delta.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                validate(path, sources, None)


class MatchedPrints(unittest.TestCase):
    def test_counts_collisions_only_within_mark_groups(self):
        try:
            from field_distill.jp_slots import collisions
        except ImportError:
            self.skipTest("Optional training packages missing")
        pairs = {(0, "a"): 9, (0, "b"): 9, (0, "c"): 9, (1, "a"): 9, (1, "b"): 4}
        summary = collisions(pairs)
        self.assertEqual((summary["groups"], summary["rows"], summary["unavoidable"]), (1, 3, 2))

    def test_control_sheet_has_every_mark_and_its_unprinted_reference(self):
        try:
            from field_distill.jp_slots import controls, faces, TOKENS, COUNT

            table = faces("dev")
        except (FileNotFoundError, RuntimeError, OSError, ImportError):
            self.skipTest("Reserved font check requires the training setup")
        for index in (0, 1, 8, 17, 25, COUNT):
            cases = list(controls(index, table, "dev"))
            self.assertEqual([r["mode"] for r, _ in cases], list(TOKENS))
            self.assertEqual(len({r["text"] for r, _ in cases}), len(TOKENS) if index < COUNT else 1)
            if index < COUNT:
                self.assertEqual(len({a.tobytes() for _, a in cases}), len(TOKENS))

    def test_gap_and_sign_share_original_character_positions(self):
        try:
            from field_distill.jp_marks import render, PAIR, eligible
            from field_audit.synth import fonts

            path = next(p for p in fonts() if Path(p).name == "BIZUDGothic-Regular.ttf")
        except (ImportError, FileNotFoundError, RuntimeError, OSError):
            self.skipTest("Requires the registered training font")
        pair, _, _ = render("出庫", "701", ("", "一"), (path, None, ()), random.Random(20261219))
        (a, boxes), (b, other) = pair
        np.testing.assert_array_equal(boxes, np.delete(other, 2, axis=0))
        self.assertEqual(len(boxes), 5)
        diff = cv2.absdiff(a, b)
        x, y, r, bottom = other[2]
        self.assertGreater(np.count_nonzero(diff[y:bottom, x:r] > 30), 3)
        self.assertFalse(diff[:, : max(0, x - 3)].any())
        self.assertFalse(diff[:, r + 3 :].any())
        records = np.zeros(4, dtype=PAIR)
        records["ok"][:] = [[True, True], [True, False], [False, True], [True, True]]
        records["distinct"][:] = [True, True, True, False]
        self.assertEqual(eligible(records).tolist(), [True, False, False, False])

    def test_rank_is_over_held_sets_instead_of_pooled_rows(self):
        try:
            from field_distill.print_selection import rank, WEIGHTS
        except ImportError:
            self.skipTest("Development measurements require training tools")
        rows = {name: dict(exact=0, n=2000, blank=10, false_spots=0) for name in WEIGHTS}
        rows["forms_dev"].update(n=320, exact=320)
        self.assertEqual(rank(rows), dict(score=50, blank=40, spurious=0))
        rows["dev"].update(exact=1000, false_spots=2)
        self.assertEqual(rank(rows), dict(score=62.5, blank=40, spurious=2))
        del rows["dev"]
        with self.assertRaises(ValueError):
            rank(rows)

    def test_a_single_swap_shares_all_neighbour_ink(self):
        try:
            from field_distill.contrast import challenge, render_pair
            from field_audit.corpus import face
            from field_audit.synth import fonts

            paths = fonts()
        except (ImportError, FileNotFoundError, RuntimeError, OSError):
            self.skipTest("Only the training setup ships audited fonts")
        pools = dict(amount=["-7,506.98", "1"], id=["A0-8988991"], account=["123456789"])
        for seed in range(40):
            labels, idx, group = challenge(random.Random(seed), pools)
            self.assertEqual([j for j, (a, b) in enumerate(zip(*labels, strict=True)) if a != b], [idx])
            self.assertEqual("".join(t[idx] for t in labels), group)
            path = paths[seed % len(paths)]
            (a, boxes), (b, boxes_alt) = render_pair(labels, idx, path, 26)
            self.assertEqual(a.shape, b.shape)
            outside = np.ones_like(a, dtype=bool)
            for t, pos in zip(labels, (boxes, boxes_alt), strict=True):
                left, top, right, bottom = pos[idx]
                self.assertGreater(face(path, 26).getlength(t[idx]), 0)
                outside[top:bottom, left:right] = False
            np.testing.assert_array_equal(a[outside], b[outside])
            np.testing.assert_array_equal(np.delete(boxes, idx, axis=0), np.delete(boxes_alt, idx, axis=0))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Training only")
    def test_paired_margin_requires_two_visible_targets_and_a_verified_teacher(self):
        from field_distill.train import paired_transfer, pair_margin, torch

        peaks = torch.tensor([[True, False], [False, True], [True, True], [False, False]])
        self.assertEqual(
            paired_transfer(peaks).tolist(), [[True, False], [False, True], [False, False], [False, False]]
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(501)
            z = torch.randn(4, 9, 4, requires_grad=True)
            t = torch.tensor([[3, 1], [3, 2], [0, 0], [2, 3]])
            n = torch.tensor([2, 2, -1, 2])
            reject = torch.tensor([0.0, 0.0, 1.0, 0.0])
            cost = pair_margin(z, t, n, reject)
            cost.backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertGreater(z.grad[0].abs().sum().item(), 0)
            self.assertEqual(z.grad[2:].abs().sum().item(), 0)
            self.assertLess(pair_margin(z - 0.01 * z.grad, t, n, reject).item(), cost.item())
            self.assertEqual(pair_margin(z, t, n, torch.ones_like(reject)).item(), 0)
            with self.assertRaises(ValueError):
                pair_margin(z[:3], t[:3], n[:3], reject[:3])


class PrintedFields(unittest.TestCase):
    def test_space_is_a_geometric_gap_even_with_missing_blank_glyph(self):
        from field_distill.jp_forms import typeset

        class Font:
            size = 17

            def getbbox(self, t):
                if "　" in t:
                    raise AssertionError("Rendered a .notdef space")
                return 0, 3, 15, 18

            def getlength(self, t):
                return 15.2

        self.assertEqual(typeset(Font(), "借　方"), ([(0, "借"), (32, "方")], (0, 3, 47, 18)))
        self.assertEqual(typeset(Font(), "借　　方")[0][-1], (49, "方"))
        with self.assertRaises(ValueError):
            typeset(Font(), "　")

    def test_fast_path_requires_two_confident_full_readings(self):
        from field_audit.crop_reader import decisive, withholding

        a = dict(text="008", count=3.08, confidence=[0.99] * 3, reject=0.012)
        self.assertTrue(decisive(a, a))
        for change in (
            dict(confidence=[]),
            dict(text="088"),
            dict(confidence=[0.84]),
            dict(count=4.04),
            dict(reject=0.5),
        ):
            self.assertFalse(decisive(a, dict(a, **change)))
        self.assertFalse(decisive(dict(a, text="0□8"), dict(a, text="0□8")))
        empty = dict(mode="original", text="")
        alt = dict(mode="resized", text="1")
        self.assertTrue(withholding(dict(readings=[empty, empty, alt, alt])))
        self.assertFalse(withholding(dict(readings=[empty, dict(empty, text="1"), alt])))
        self.assertFalse(withholding(dict(readings=[])))

    def test_selector_can_only_order_observed_strings_and_ignores_page_hints(self):
        from field_audit import printed
        from field_audit.crop_reader import compact, candidate_matrix, Ranker

        def reading(k, text):
            return dict(
                reader=k,
                text=text,
                mode="original",
                reject=0.035,
                count=3.1,
                peaks=[{"p": 0.98}] * 3,
                gap=0.2,
                centers=[1, 3, 5],
            )

        field = dict(
            id="opaque-id",
            kind="id",
            image=dict(
                blank=False,
                binary=False,
                contrast=220,
                band_height=21,
                effective_rows=19,
                ink_pixels=222,
                edge=False,
                stamp=False,
            ),
            readings=[reading(0, "I80"), reading(1, "180")],
        )
        clean = compact(field)
        alt = dict(field, expected="182", page_text="182", id="180", region=[0, 0, 3, 4], row="I80")
        self.assertEqual(clean, compact(alt))
        self.assertEqual(candidate_matrix(clean)[0], ["I80", "180"])
        self.assertRaises(ValueError, candidate_matrix, dict(clean, readings=clean["readings"][:1]))
        rank = Ranker(printed.verify()[1])
        result = printed.suggestion(alt, rank)
        self.assertIn(result["candidate"], ["I80", "180"])
        self.assertIsNone(result["auto_value"])
        self.assertFalse(result["coverage_verified"])
        self.assertIn("crop_dispute", result["reasons"])
        self.assertEqual(result["status"], "要確認")
        result = printed.suggestion(dict(field, readings=[], image=dict(field["image"], blank=True)), rank)
        self.assertEqual(result["status"], "要確認")
        self.assertFalse(result["candidate"])

    def test_control_labels_are_training_only(self):
        from field_distill.visibility import blocked

        fields = {
            "c": {"control": "obscured"},
            "u": {"control": "unknown"},
            "missing": {},
            "dark": {"control": "known"},
            "normal": {},
        }
        refs = {"p": {"fields": fields, "rejected": ["missing"]}}
        self.assertEqual(blocked(None, [], refs), {("p", "c"), ("p", "u"), ("p", "missing")})
        if importlib.util.find_spec("torch"):
            from field_audit.fit import target

            self.assertEqual(target("100", "100", True), [1, 0])
            self.assertEqual(target("100", "10", True), [1, 1])
            self.assertEqual(target("100", "100"), [0, 0])

    def test_lock_and_hidden_truth_are_checked(self):
        from field_audit import printed

        with tempfile.TemporaryDirectory() as tmp:
            pin = Path(tmp) / "invalid.json"
            d = read_json(printed.LOCK)
            d["selector"] = "0" * 64
            pin.write_text(json.dumps(d), encoding="utf8")
            self.assertRaises(ValueError, printed.verify, lock=pin)
            field = dict(coverage_verified=False, auto_value="00", status="要確認")
            if importlib.util.find_spec("rapidfuzz"):
                from field_distill.crop_eval import record

                self.assertRaises(ValueError, record, field)

    def test_startup_failure_retains_every_expected_row(self):
        from field_audit import printed
        from unittest.mock import patch

        folder = Path(__file__).parent / "examples" / "field_distill"
        doc = read_json(folder / "manifest.json")
        with patch.object(printed, "Regions", side_effect=ValueError("not registered")):
            report = printed.execute(doc, folder)
        self.assertEqual(report["expected_fields"], 46)
        self.assertEqual(report["statuses"], {"処理失敗": 46})
        self.assertEqual(len(report["documents"]), 2)
        for d in report["documents"]:
            for p in d["pages"]:
                self.assertFalse(p["complete"])

    def test_positive_example_requires_a_visible_signal(self):
        if not importlib.util.find_spec("torch"):
            self.skipTest("Only the training setup has PyTorch")
        from field_distill import crop_train
        from unittest.mock import patch

        observations = [(0, {}, None), (1, {}, "180")]
        with (
            patch.object(crop_train, "samples", return_value=observations),
            patch.object(crop_train, "candidate_matrix", return_value=(["180", "I80"], [[1.0], [2.0]])),
        ):
            _, t, pairs, stats = crop_train.arrays(None, "base")
        self.assertEqual(t.tolist(), [0, 0, 1, 0])
        self.assertEqual(pairs.tolist(), [[2, 3]])
        self.assertEqual(stats["negative_only"], 1)


class Measurement(unittest.TestCase):
    def test_sign_errors_must_match_the_whole_sibling_line(self):
        try:
            from field_distill.report import slot_outcomes
            from field_distill.jp_slots import TOKENS
        except ImportError:
            self.skipTest("Evaluation dependencies are optional")
        rows = {(ix, k): ("文" + v + "07", 0, "文" + v + "07") for ix in (0, 1) for k, v in TOKENS.items()}
        rows[0, "minus"] = ("文07", 1, "文-07")
        rows[0, "gap"] = ("文+07", 1, "文07")
        rows[0, "comma"] = ("文.07", 1, "文,07")
        rows[0, "middle"] = ("立07", 2, "文・07")
        out = slot_outcomes(rows)
        self.assertEqual(out["groups"], 2)
        self.assertEqual(out["complete"], 1)
        for group in ("dropped", "added", "confused", "not_a_sibling", "minus_as_gap"):
            self.assertEqual(out[group], 1)
        del rows[1, "plus"]
        with self.assertRaises(ValueError):
            slot_outcomes(rows)

    def test_exact_length_is_not_evidence_of_correct_text(self):
        from field_distill.report import field_item, field_pair

        y = {"text": "-123.45"}
        ok = field_item(y, approved("-123.45"), "amount")
        bad = field_item(y, approved("123.450"), "amount")
        self.assertEqual([bad[k] for k in ("same_length_wrong", "D", "I", "silent_D", "offset")], [1] * 5)
        self.assertEqual(
            [bad[k] for k in ("amount_wrong_auto", "amount_digits_wrong_auto", "lost_minus_auto")], [1] * 3
        )
        self.assertEqual(field_pair(bad, ok)["prevented_wrong_auto"], 1)
        self.assertEqual(field_pair(ok, bad)["regressed"], 1)
        punctuation = field_item(y, approved("-123,45"), "amount")
        self.assertEqual(punctuation["amount_digits_wrong_auto"], 0)
        self.assertEqual(punctuation["amount_wrong_auto"], 1)
        with self.assertRaises(ValueError):
            field_item(y, dict(approved("-123.45"), auto_value="12345"), "amount")

    def test_paired_intervals_group_views_and_retain_regressions(self):
        from field_distill.report import line_pairs

        before = {
            (0, "a"): ("本", 0, "本"),
            (0, "b"): ("木", 1, "本"),
            (1, "a"): ("文", 0, "文"),
            (1, "b"): ("丈", 1, "文"),
            (2, "a"): ("", 0, ""),
        }
        after = dict(before)
        after[0, "b"] = ("本", 0, "本")
        after[1, "a"] = ("丈", 1, "文")
        change = line_pairs(before, after)
        self.assertEqual(change["sources"], 2)
        self.assertEqual(change["exact"], dict(total=0, rate=0.0, ci95=[-0.5, 0.5]))
        self.assertEqual(change["fixed"], 1)
        self.assertEqual(change["regressed"], 1)
        del after[2, "a"]
        with self.assertRaises(ValueError):
            line_pairs(before, after)


@unittest.skipUnless(TORCH, "Training dependencies are optional on inference hosts")
class Training(unittest.TestCase):
    def test_punctuation_slots_rotate_as_whole_pairs_and_keep_inactive_tail(self):
        import torch
        from field_distill.printed import Prints

        source = Prints.__new__(Prints)
        source.twin_count = 10
        source.twin_slots = 6
        source.twin_index = torch.arange(6)
        source.twin_label = source.twin_ink = source.twin_len = source.twin_x = torch.arange(10)
        work = [torch.full((9,), -1) for _ in range(4)]
        mask = torch.zeros(9, dtype=torch.bool)
        params = torch.arange(9 * 8).reshape(9, 8)
        source.use_twins(48002, *work, mask, params)
        for vec in work:
            self.assertEqual(vec.tolist(), [6, 7, 8, 9, 0, 1, -1, -1, -1])
        self.assertTrue(torch.equal(params[:6:2], params[1:6:2]))
        self.assertTrue(torch.equal(params[6:], torch.arange(48, 72).reshape(3, 8)))
        self.assertEqual(mask.tolist(), [True] * 6 + [False] * 3)

    def test_mixed_reprint_holds_both_exposures_and_both_fonts_fixed(self):
        from field_distill.printed import enrolled

        orig = np.zeros(10, dtype=[("original", "<i4"), ("ok", "?", (2,))])
        orig["original"] = np.arange(10) + 18
        orig["ok"] = True
        other = orig.copy()
        orig["ok"][0, 0] = orig["ok"][1, 1] = False
        other["ok"][4, 1] = other["ok"][6, 0] = False
        rows = [2, 3, 5, 7, 8, 9]
        for mode, count in (("keep", 0), ("flat", 0), ("paper", 0), ("style", 6), ("varied", 3)):
            kept, use_other = enrolled(orig, other, mode)
            self.assertEqual(list(kept), rows)
            self.assertEqual(int(use_other.sum()), count)
            self.assertFalse(set(np.flatnonzero(use_other)) - set(rows))
            self.assertTrue(np.array_equal(enrolled(orig, other, mode)[1], use_other))
        with self.assertRaises(ValueError):
            enrolled(orig, other[::-1], "style")
        with self.assertRaises(ValueError):
            enrolled(orig, other, "unvetted")

    def test_new_print_pairs_do_not_change_labels_or_unmatched_rows(self):
        import torch
        from field_distill.printed import Prints, HARD, NORMAL, H, W

        obj = Prints.__new__(Prints)
        obj.lookup = torch.tensor([0, -1, 1])
        obj.recentres = torch.full((2, 20), 56.0)
        obj.extra = torch.full((2, 2, H, W), 12, dtype=torch.uint8)
        obj.extra[:, 1] = 13
        obj.alt_count = torch.zeros(2, dtype=torch.long)
        n = HARD + NORMAL
        pairs = torch.arange(n) % 3
        active = torch.ones(HARD, dtype=torch.bool)
        active[0] = False
        p = torch.zeros(n, 8)
        p[2, 7] = 0.99
        loc = torch.zeros(n + 2, 20)
        primary = torch.zeros(n + 2, 2, H, W, dtype=torch.uint8)
        obj.treatment = "keep"
        obj.replace(pairs, primary, loc, active, p)
        count = obj.alt_count.clone()
        self.assertFalse(primary.any())
        self.assertFalse(loc.any())
        obj.treatment = "paper"
        obj.replace(pairs, primary, loc, active, p)
        self.assertTrue(torch.equal(count * 2, obj.alt_count))
        self.assertFalse(primary[:3].any())
        self.assertFalse(primary[n:].any())
        self.assertEqual(primary[3, 0, 0, 0].item(), 12)
        self.assertEqual(primary[3, 1, 0, 0].item(), 13)
        self.assertEqual(primary[HARD, 1, 0, 0].item(), 12)
        self.assertTrue(torch.equal(loc[:, 0] > 0, primary[:, 0, 0, 0] > 0))
        self.assertEqual(obj.extra[0, 1, 0, 0].item(), 13)

    def test_self_distillation_keeps_only_matching_complete_legible_clean_words(self):
        import torch
        from field_distill.printed import verified, transfer

        # Greedy CTC collapse must keep separated copies. A silent deletion,
        # an insertion, a substitution and an uncertain peak each disqualify a pair.
        seq = torch.tensor(
            [[2, 2, 0, 2], [2, 2, 0, 0], [2, 1, 0, 2], [1, 0, 0, 2], [2, 0, 0, 2], [2, 0, 2, 0]]
        )
        logits = torch.nn.functional.one_hot(seq, 4).float() * 9
        logits[4, 0] = torch.tensor([0.9, 0.7, 1.0, 0.8])
        labels = torch.tensor([[2, 2, 0]] * 6)
        lengths = torch.full((6,), 2)
        good, peaks = verified(logits, labels, lengths)
        self.assertEqual(good.tolist(), [True, False, False, False, False, True])
        self.assertEqual(peaks[0].tolist(), [True, False, False, True])

        def teacher(crops):
            return logits, None, torch.ones(6, 4, 4)

        student = torch.arange(96, dtype=torch.float32).view(6, 4, 4).requires_grad_()
        value, n = transfer(teacher, None, labels, lengths, student, torch.tensor([True] * 5 + [False]))
        self.assertEqual(int(n), 1)
        value.backward()
        self.assertGreater(float(student.grad[0].abs().sum()), 0.0)
        self.assertTrue((student.grad[1:] == 0.0).all())

    def test_print_geometry_does_not_create_a_new_label_or_separate_views(self):
        import torch
        from field_distill.printed import anchors, dense_targets, transform, H, W
        from field_distill.ink_grid import POS

        rows = np.zeros(1, dtype=POS)
        rows["label"][0, :2] = [4, 4]
        rows["length"][0] = 2
        rows["box"][0, :2] = [[1, 2, 5, 30], [W - 4, 3, W, H - 1]]
        labels, lens, x = anchors(rows)
        self.assertEqual(int(lens[0]), 2)
        inp = torch.ones(1, 2, H, W)
        inp[:, :, 2:-3, 1:6] = 0
        for shift in (0.0, 0.25, 1.0):
            a, coords = transform(inp, torch.from_numpy(x), torch.full((1, 8), shift))
            self.assertTrue(torch.equal(a[:, 0], a[:, 1]))
            self.assertGreater(float(coords[:, :2].min()), 0)
            self.assertLess(float(coords.max()), W)
            dense = dense_targets(coords, torch.from_numpy(labels))
            self.assertEqual(dense[dense > 0].tolist(), [4, 4])
        rows["label"][0, 2] = 12
        with self.assertRaises(ValueError):
            anchors(rows)

    def test_supplement_draws_whole_pairs_from_the_same_permutation(self):
        from field_distill.train import schedule_pairs

        smaller = schedule_pairs(11, 2, 8)
        larger = schedule_pairs(11, 2, 16)
        self.assertTrue(np.array_equal(smaller.ravel(), larger[0]))
        self.assertTrue(np.all(larger[:, 1::2] == larger[:, ::2] + 1))
        self.assertEqual(sorted(larger.ravel()[:22]), list(range(22)))
        self.assertTrue(np.all(larger[:, ::2] % 2 == 0))
        for n in (0, 3, -2):
            with self.assertRaises(ValueError):
                schedule_pairs(11, 2, n)

    def test_reference_control_changes_only_eligible_field_pixels(self):
        from field_distill.train import sample

        rows = np.zeros(4, dtype=cache.DTYPE)
        rows["image"] = 120
        rows["reference"] = 220
        rows["length"] = [3, 0, -1, 1]
        rows["reject"] = [0, 0, 1, 1]
        standard, ref = sample(rows)
        control, clean = sample(rows, reference_control=True)
        self.assertEqual(control[0][:, 0, 0, 0].tolist(), [220, 120, 120, 120])
        self.assertTrue(ref.equal(clean))
        self.assertTrue(all(a.equal(b) for a, b in zip(standard[1:], control[1:], strict=True)))

    def test_matching_transfer_order_and_shared_legibility(self):
        from field_distill.jp_train import select_views

        def data(n, value):
            a = np.zeros(n, dtype=[(k, "u1") for k in ("clean", "paper", "uniform")])
            a["clean"] = value + np.arange(n)
            a["paper"] = a["clean"] + 10
            a["uniform"] = a["clean"] + 20
            return a

        pair = data(3, 1)
        fresh = (data(2, 40), np.array([1]))
        scans = {
            "scans": {
                "ok": np.array([[True, False], [True, True], [False, False]]),
                "copies": np.array([[61, 62], [63, 64], [65, 66]]),
            },
            "flat": {
                "ok": np.array([[True, False], [False, True], [False, False]]),
                "copies": np.array([[71, 72], [73, 74], [75, 76]]),
            },
        }
        for arm in ("paper", "uniform", "mixed"):
            get, ids = select_views(pair, np.array([0, 2]), arm, scans, fresh)
            self.assertEqual(ids.tolist(), [0, 2, 0, 1, 4])
            ix = np.arange(len(ids))[::-1]
            clean, hard = get(ix, ids[ix])
            self.assertEqual(clean.tolist(), [41, 2, 1, 3, 1])
            if arm == "mixed":
                self.assertEqual(hard.tolist()[1:3], [64, 71])
            else:
                self.assertEqual(
                    hard.tolist(), [51, 64, 61, 13, 11] if arm == "paper" else [61, 74, 71, 23, 21]
                )

        final = (data(5, 88), np.array([0, 2, 4]))
        get, ids = select_views(pair, np.array([1]), "paper", scans, fresh, final)
        self.assertEqual(ids.tolist(), [1, 0, 1, 4, 5, 7, 9])
        clean, hard = get(np.array([6, 3, 0, 4]), np.array([9, 4, 1, 5, 6]))
        self.assertEqual(clean.tolist(), [92, 41, 2, 88, 89])
        self.assertEqual(hard.tolist(), [102, 51, 12, 98])

    def test_clean_reference_must_match_whole_label(self):
        import torch
        from field_distill.train import verified_peaks

        scores = torch.zeros(5, 4, 4)
        scores[:, :2, 1] = 20
        scores[:, 2, 0] = 20
        scores[:, 3, 2] = 20
        scores[4, 3, 2] = 0.1
        target = torch.tensor([[1, 2], [1, 3], [1, 2], [1, 2], [1, 2]])
        keep = verified_peaks(
            scores,
            torch.tensor([-10.0, -10.0, 3.0, -10.0, -10.0]),
            target,
            torch.tensor([2, 2, 2, -1, 2]),
            torch.zeros(5),
        )
        self.assertEqual(keep.sum(1).tolist(), [2, 0, 0, 0, 0])

    def test_masked_sample_provides_only_reject_gradients(self):
        import torch
        from field_distill.train import supervised

        logits = torch.zeros(1, 9, 3, requires_grad=True)
        density = torch.full((1, 9), 0.2, requires_grad=True)
        reject = torch.zeros(1, requires_grad=True)
        loss, _ = supervised(
            logits,
            density,
            reject,
            torch.zeros((1, 24), dtype=torch.long),
            torch.tensor([-1]),
            torch.zeros_like(density),
            torch.ones(1),
        )
        loss.backward()
        self.assertFalse(logits.grad.any())
        self.assertFalse(density.grad.any())
        self.assertLess(float(reject.grad), 0.0)

    def test_visual_context_cannot_rescue_ctc_blank_or_change_amount_sign(self):
        import torch
        from field_distill.context import refine, ZERO, OH, COMMA, DOT
        from field_audit.image import CHARS

        torch.manual_seed(5)
        orig = torch.randn(3, 18, len(CHARS) + 1)
        updated = refine(orig, torch.randn(3, 18, 2))
        untouched = sorted(set(range(orig.shape[-1])) - {ZERO, OH, COMMA, DOT})
        self.assertTrue(torch.equal(orig[:, :, untouched], updated[:, :, untouched]))
        for a, b in ((ZERO, OH), (COMMA, DOT)):
            self.assertTrue(torch.equal(orig[:, :, [a, b]].amax(2), updated[:, :, [a, b]].amax(2)))

    def test_japanese_gate_can_only_reduce_distillation(self):
        import torch
        from field_distill.jp_train import verified

        x = torch.zeros(3, 4, 3)
        x[:, 0, 1] = 10
        x[:, 3, 2] = 10
        gate = torch.ones(3, 4)
        gate[2, 3] = -10
        valid, _ = verified(x, gate, 0, torch.tensor([[1, 2], [2, 1], [1, 2]]), torch.tensor([2] * 3))
        self.assertEqual(valid.tolist(), [True, False, False])

    def test_bias_calibration_matches_mass_and_rejects_invalid_maps(self):
        from field_distill.count_bias import align

        source = np.array([[0.01, 0.12, 0.83], [0.66, 0.09, 0.5]])
        altered = 1 / (1 + (1 - source) / source * np.exp(-0.21))
        self.assertAlmostEqual(align(source, altered), -0.21, places=6)
        with self.assertRaises(ValueError):
            align(source, np.array([[float("nan")]]))


@unittest.skipUnless(bundle.LOCK.is_file(), "Release validation requires the frozen bundle")
class Released(unittest.TestCase):
    def test_both_profiles_are_opt_in(self):
        bundle.check_student()
        for profile in ("commercial", "commercial_int8"):
            args = profile, fingerprint(profile, True), optional_heads(profile), 1, False
            standard, default, _ = bundle.load_bundle(*args, False)
            reader, policy, _ = bundle.load_bundle(*args, True)
            self.assertIsNone(standard.preprocessing)
            self.assertFalse(default.config.get("confirmation"))
            self.assertIsNotNone(reader.pair_guard)
            self.assertEqual(reader.sha256, policy.config["visual_sha256"])
            self.assertIsNotNone(policy.config.get("confirmation"))

    def test_mismatched_weights_fail_before_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for f in bundle.STUDENT_FILES:
                shutil.copyfile(bundle.DISTILLED / f, path / f)
            with (path / "pairs.onnx").open("ab") as f:
                f.write(b"unexpected")
            with self.assertRaises(ValueError):
                bundle.check_student(path, bundle.LOCK)


@unittest.skipUnless(line_review.LOCK.is_file(), "Release validation requires the frozen Japanese reader")
class ReleasedLine(unittest.TestCase):
    def test_line_runtime_keeps_unreadable_input_and_dynamic_width(self):
        line_review.verify()
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"line{i}.png" for i in range(4)]
            for p, w in zip(paths, [73, 185, 480]):
                p.write_bytes(cv2.imencode(".png", np.full((32, w), 255, np.uint8))[1].tobytes())
            result = line_review.run(paths, 1)
            self.assertEqual([f["status"] for f in result["lines"]], ["要確認"] * 3 + ["処理失敗"])
            self.assertTrue(all(f["auto_value"] is None for f in result["lines"]))


if __name__ == "__main__":
    unittest.main()
