"""Regression checks for paired on-demand print training and the separate release gate."""

import unittest
import copy
from collections import Counter

import numpy as np

try:
    import torch
    from field_rescan.expose import Press, has_ink, overlap, STYLES
except ImportError:
    torch = None

try:
    from field_rescan import development, proof, evaluate
except ImportError:
    proof = None


@unittest.skipUnless(torch is not None, "Optional training dependencies")
class Exposures(unittest.TestCase):
    def test_area_conserves_intensity(self):
        for n, m in [(352, 175), (32, 17), (32, 29), (19, 11)]:
            x = overlap(n, m, "cpu")
            self.assertTrue(torch.allclose(x.sum(1), torch.ones(m)))
            self.assertTrue(torch.allclose(x.sum(0), torch.full((n,), m / n)))
            self.assertFalse((x < 0).any())

    def test_collisions_and_lost_glyphs_fail_closed(self):
        signal = torch.zeros(4, 1, 32, 352)
        anchors = torch.zeros(4, 88, dtype=torch.long)
        anchors[:, 3] = 7
        anchors[1, 45] = 8
        signal[:3, 0, 4:15, 12:16] = 0.5
        signal[-1, 0, 4:15, 12:16] = 0.10
        self.assertEqual(
            has_ink(signal, anchors, torch.tensor([1, 2, 2, 1])).tolist(), [True, False, False, False]
        )

    def test_paper_on_its_own_never_supplies_ink(self):
        press = Press("cpu", "paper")
        for mode in dict.fromkeys(STYLES):
            image, delta = press.expose(torch.ones(3, 1, 32, 352), mode)
            self.assertEqual(tuple(image.shape), (3, 2, 32, 352))
            self.assertTrue((delta == 0).all())
            self.assertTrue((image[:, 0] != image[:, 1]).any())

    def test_shared_mask_target_and_held_control_slots(self):
        def batch():
            x = torch.full((48, 1, 32, 352), 0.9)
            clean = torch.ones((33, 1, 32, 352))
            clean[:, :, 4:27, 40:58] = 0
            targets = torch.ones((46, 20), dtype=torch.long)
            lengths = torch.ones((46,), dtype=torch.long)
            anchors = torch.zeros(46, 88, dtype=torch.long)
            anchors[:, 12] = 1
            return x, clean, targets, lengths, anchors, torch.zeros(33, dtype=torch.bool)

        flat = Press("cpu", "flat")
        paper = Press("cpu", "paper")
        control = Press("cpu", "repeat")
        for i in range(1, 9):
            a = flat.apply(batch(), i)
            b = paper.apply(batch(), i)
            ref = control.apply(batch(), i)
            self.assertTrue(torch.equal(a[-1], b[-1]))
            self.assertTrue(torch.equal(flat.counts, paper.counts))
            self.assertFalse(torch.equal(a[0], b[0]))
            self.assertTrue(torch.equal(a[0][:6], ref[0][:6]))
            self.assertTrue(torch.equal(a[0][30:], ref[0][30:]))
            for left, right, original in zip(a[1:-1], b[1:-1], ref[1:-1], strict=True):
                self.assertTrue(torch.equal(left, right))
                self.assertTrue(torch.equal(left, original))
        self.assertLessEqual(flat.counts[-1], 24 * 8)
        self.assertGreater(flat.counts[-1], 100)


@unittest.skipUnless(proof, "Optional evaluation dependencies")
class IndependentExam(unittest.TestCase):
    def test_preview_pair_structure_and_font_balance(self):
        seen = set()
        counts = Counter()
        for i in range(proof.N + proof.EMPTY):
            face, px, kind, parts = proof.sample(i, True)
            counts[face, kind] += 2
            self.assertIn(px, proof.PITCH)
            if kind in ("similar", "code"):
                self.assertEqual(parts[0][::2], parts[1][::2])
                self.assertNotEqual(parts[0][1], parts[1][1])
            for fields in parts:
                key = "".join(fields)
                if kind == "blank":
                    self.assertEqual(key, "")
                else:
                    self.assertNotIn(key, seen)
                    seen.add(key)
        self.assertEqual(len(seen), 2048)
        for face in range(4):
            self.assertEqual(counts[face, "ordinary"], 256)
            self.assertEqual(counts[face, "code"], 128)
            self.assertEqual(counts[face, "similar"], 128)
            self.assertEqual(counts[face, "blank"], 64)

    def test_double_pass_same_optical_noise(self):
        page = np.full((33, 182), 255, np.uint8)
        page[3:29, 4:13] = 9
        a = list(proof.scan(page, 234))
        b = list(proof.scan(page, 234))
        self.assertEqual([k for k, _ in a], list(proof.MODES))
        self.assertTrue(all(np.array_equal(x, y) for (_, x), (_, y) in zip(a, b, strict=True)))

    def test_degree_of_gain_never_overrides_field_controls(self):
        s = {k: dict(exact=300, n=320, false_spots=0, blank=40) for k in development.WEIGHTS}
        b = dict(sets=s, **development.rank(s))
        challenger = copy.deepcopy(s)
        challenger["dev"]["exact"] += 10
        rows = {development.BASE: b}
        for delta, errors, expected in [(0, 0, "flat"), (1, 0, development.BASE), (0, 1, development.BASE)]:
            challenger["forms_dev"]["exact"] = 300 - delta
            challenger["widths_dev"]["false_spots"] = errors
            rows["flat"] = dict(sets=challenger, **development.rank(challenger))
            self.assertEqual(development.compare(rows), expected)

    def test_correct_sibling_and_review_harm_are_separate(self):
        common = dict(group=1, mode="wire", face="test", px=15, kind="code", input="same")
        rows = [dict(common, text=x) for x in ("5O", "50")]
        trial = [["50", 0.1, "5O", True], ["50", 0.8, "50", False]]
        data = evaluate.grade(rows, trial)
        self.assertEqual(data["all"]["damaged"], 1)
        self.assertEqual(data["all"]["same_length_wrong"], 1)
        self.assertEqual(data["code"]["opposite"], 1)
        self.assertEqual(data["code"]["identical_pixels"], 1)
        self.assertEqual(data["code"]["both"], 0)
        self.assertEqual(data["code"]["collapsed"], 1)

    def test_gate_guards_blank_false_positives_and_sign_pairs(self):
        def model(exact, both, edits):
            return dict(groups=dict(blank=dict(exact=exact), code=dict(both=both), all=dict(edits=edits)))

        results = {development.BASE: model(12, 5, 11), "flat": model(12, 5, 9)}
        gain = dict(all=dict(exact=dict(ci95=[0.1, 0.2])), ordinary=dict(exact=dict(total=0)))
        diff = {development.BASE + "_to_flat": gain}
        self.assertTrue(evaluate.eligible("flat", results, diff))
        self.assertFalse(evaluate.eligible(development.BASE, results, diff))
        for wrong in [model(11, 5, 9), model(12, 4, 9), model(12, 5, 12)]:
            self.assertFalse(evaluate.eligible("flat", dict(results, flat=wrong), diff))
        gain["all"]["exact"]["ci95"][0] = 0.0
        self.assertFalse(evaluate.eligible("flat", results, diff))


if __name__ == "__main__":
    unittest.main()
