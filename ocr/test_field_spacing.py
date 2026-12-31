"""Safety and regression checks for the supplementary spacing trial."""

import copy
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from field_lens import data as aligned
from field_lens.optics import PAIRS
from field_spacing import data, decision, proof, study


def reading(text, gap=0.1, mode="original"):
    return dict(mode=mode, text=text, peaks=[dict(ch=c, alt="O" if c == "0" else "0", gap=gap) for c in text])


def item():
    return dict(
        candidate="A05",
        status="要確認",
        auto_value=None,
        coverage_verified=False,
        readings=[reading("A05", gap=3.1), reading("AO5")],
    )


def hit():
    return dict(index=1, group="0O", floor=0.9998, unanimous=True, top="O")


CUT = {g: 0.99 for g in PAIRS}


class Review(unittest.TestCase):
    def test_other_spelling(self):
        f = item()
        before = copy.deepcopy(f)
        v = decision.recommend(f, [hit()], "observed", CUT)
        self.assertEqual(v["proposed"], "AO5")
        self.assertEqual(v["previous"], "A05")
        self.assertEqual(f, before)

    def test_rival_scope(self):
        f = item()
        for views, expected in (
            ([reading("A05", 3)], "rival"),
            ([reading("A05", 3.01)], "none"),
            ([reading("A05", 1.0, "otsu")], "none"),
            ([reading("AO4"), reading("A5")], "none"),
            ([reading("A05"), reading("AO5")], "observed"),
        ):
            f["readings"] = views
            self.assertEqual(decision.support(f, 1, "0O"), expected)
            for policy in decision.SUPPORT:
                found = policy == "rival" and expected == "rival" or expected == "observed"
                self.assertEqual(
                    decision.recommend(f, [hit()], policy, CUT)["proposed"], "AO5" if found else "A05"
                )

    def test_keep_abstention(self):
        f = item()
        for tweak in (
            dict(status="確定"),
            dict(status="部分不明"),
            dict(auto_value="A05"),
            dict(coverage_verified=True),
        ):
            with self.assertRaises(ValueError):
                decision.recommend({**f, **tweak}, [hit()], "rival", CUT)
        for vals in ([dict(hit(), floor=0.96)], [dict(hit(), unanimous=False)], [hit(), hit()], []):
            self.assertEqual(decision.recommend(f, vals, "rival", CUT)["proposed"], "A05")

    def test_bad_evidence(self):
        f = item()
        with self.assertRaises(ValueError):
            decision.recommend(f, [hit()], "always", CUT)
        f["readings"][1]["peaks"][1]["ch"] = "X"
        with self.assertRaises(ValueError):
            decision.recommend(f, [hit()], "observed", CUT)
        with self.assertRaises(ValueError):
            decision.support(f, -1, "0O")

    def test_controls_not_promoted(self):
        c = dict(eligible=True, utility=100, all=dict(harm=0))
        self.assertIsNone(study.most({"control/rival": c}))
        self.assertEqual(
            study.most({"control/rival": c, "paper/observed": dict(c, utility=2)}), "paper/observed"
        )
        self.assertIsNone(study.most({"paper/rival": dict(c, eligible=False)}))


class Images(unittest.TestCase):
    def test_differing_neighbors_insufficient(self):
        ink = np.zeros((32, 48), np.uint8)
        cv2.rectangle(ink, (19, 5), (26, 22), 255, 2)
        self.assertFalse(data.legible([ink, ink]))
        self.assertFalse(data.legible([ink, np.zeros_like(ink)]))
        other = ink.copy()
        other[8:18, 22] = 85
        self.assertTrue(data.legible([ink, other]))
        with self.assertRaises(ValueError):
            data.legible([ink])

    def test_two_separate_no_ink_controls(self):
        try:
            faces = aligned.fonts()
        except (ValueError, OSError, RuntimeError):
            self.skipTest("Registered OFL training faces not installed")
        fixed = next(p for p in faces if Path(p).name == "BIZUDGothic-Regular.ttf")
        variable = next(p for p in faces if Path(p).name == "NotoSansJP_wght.ttf")
        words = ["ABC0DE", "ABCODE"]
        for path, changed in ((fixed, False), (variable, True)):
            paired, mid = aligned.render(words, 3, path, 24, 0)
            left, right = data.reflow(words, 3, path, 24, 0)
            self.assertEqual(paired[0].shape, left[0].shape)
            self.assertEqual(bool(np.count_nonzero(left[1] != right[1])), changed)
            self.assertEqual(bool(np.count_nonzero(paired[0] != left[0])), changed)
            self.assertEqual(bool(left[2] != mid), changed)
            self.assertTrue(np.array_equal(right[0], paired[1]))
            self.assertGreater(int(cv2.subtract(left[1], left[0]).max()), 64)
            self.assertGreater(int(cv2.subtract(right[1], right[0]).max()), 64)

    def test_require_one_target(self):
        for words in (["0", "0"], ["A1", "BO"], ["0", "00"]):
            with self.assertRaises(ValueError):
                data.reflow(words, 0, "unused", 16, 0)

    def test_held_out_before_selection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(FileNotFoundError):
                proof.generate(root)
            self.assertFalse((root / "spacing/proof").exists())

    def test_verify_failure_without_registered_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for f in (data.load, study.verify_dev, study.inventory):
                with self.assertRaises((FileNotFoundError, ValueError)):
                    f(root)
