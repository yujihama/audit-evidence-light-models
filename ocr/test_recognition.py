"""Regression tests for dense pages and unknown-glyph decisions (issue #37)."""
import unittest

import cv2
import numpy as np

import glyph_verifier
from checks import _recover_gap, _mask_disagreement, _refine_color_cells, _unframe_cell, resolve_icon_line
from ocr_pipe import _dedup_bands, _straighten_line


def box(x, y, w, h):
    return np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], np.float32)


class GlyphVerifierTests(unittest.TestCase):
    def test_projection_rejects_color_and_table_rules(self):
        image = np.full((112, 160, 3), 255, np.uint8)
        for y in (8, 68):
            for x in range(12, 132, 24):
                image[y:y+22, x:x+18] = 0
        rows = glyph_verifier.isolated_rows(image)
        self.assertEqual(rows.shape, (2, 4, 2))
        line = glyph_verifier.clean_line(image, rows[0])
        self.assertEqual(len(glyph_verifier.split(line, 4)), 5)
        image[8, 12, 0] = 200
        self.assertIsNone(glyph_verifier.isolated_rows(image))
        image[8, 12] = 0
        image[49:51, :] = 0
        self.assertIsNone(glyph_verifier.isolated_rows(image))

    def test_rescue_never_creates_unknowns(self):
        a = np.full((32, 146), 255, np.uint8)
        for x in range(10, 140, 26):
            a[5:27, x:x+22] = 0
        # A noisy line may restore only one interior slot, never rewrite
        # a known reading or guess multiple missing characters.
        for line in ("甲乙丙丁戊", "甲□□丁戊", "甲乙丙丁□"):
            self.assertEqual(glyph_verifier.verify(None, "", line, [1.]*5, a, line,
                                                   rescue_only=True), line)

    def test_neural_verification_requires_matching_context(self):
        class Reader:
            def run(self, outputs, feeds):
                self.shape = feeds["image"].shape
                return [np.eye(6, dtype=np.float32)[[1, 2, 0, 4, 5]] * 20]
        reader = Reader()
        a = np.full((32, 146), 255, np.uint8)
        for x in range(10, 140, 26):
            a[5:27, x:x+22] = 0
        def read(text):
            return glyph_verifier.verify(reader, "甲乙丙丁戊", text, [1.]*len(text), a, text)
        self.assertEqual(read("甲乙丁戊"), "甲乙□丁戊")
        self.assertEqual(reader.shape, (5, 1, 24, 24))
        self.assertEqual(read("甲乙丙丁戊"), "甲乙□丁戊")
        self.assertEqual(read("東京大阪駅"), "東京大阪駅")


class GeometryTests(unittest.TestCase):
    def test_band_order_and_seam_suppression(self):
        def candidate(x, band, score, distance):
            return box(x, 0, 20, 12), score, band, False, False, distance

        whole = [candidate(10, 0, .9, 50), candidate(20, 1, .7, 60),
                 candidate(21, 1, .8, 60)]
        cut = [candidate(20, 1, .4, 0), candidate(80, 0, .3, 0)]
        _, scores, remaining = _dedup_bands(whole, cut)
        self.assertEqual(scores, [.7, .8])
        self.assertEqual([row[1] for row in remaining], [.3])
        self.assertEqual(_dedup_bands([], cut)[1], [])

    def test_split_cell_and_neutral_background(self):
        im = np.full((70, 100, 3), 255, np.uint8)
        im[12:56, 10:90] = [190, 230, 250]
        im[24:44, 40:60] = [40, 80, 100]
        quads = np.stack([box(30, 16, 40, 16), box(30, 32, 40, 16)])
        result, flags = _refine_color_cells(im, quads)
        self.assertEqual(flags.tolist(), [True])
        np.testing.assert_allclose(result[0].mean(0), [50, 34], atol=.01)
        im[12:56, 10:90] = 230
        np.testing.assert_array_equal(_refine_color_cells(im, quads)[0], quads)

    def test_frame_requires_both_vertical_rules(self):
        a = np.full((32, 62), 255, np.uint8)
        a[4, :] = a[22, :] = 0
        a[10:16, 12:45:2] = 0
        self.assertIs(_unframe_cell(a), a)
        a[4:23, 5] = a[4:23, 55] = 0
        self.assertGreater(_unframe_cell(a).shape[1], 62)

    def test_tilt_and_straight_control(self):
        a = np.full((32, 320), 255, np.uint8)
        for x in range(4, 315, 10):
            a[9:22, x:x+5] = 0
        self.assertIs(_straighten_line(a), a)
        tilted = cv2.warpAffine(a, np.float32([[1, 0, 0], [.035, 1, -5]]),
                                (320, 32), borderValue=255)
        self.assertGreater(_straighten_line(tilted).shape[1], 320)


class UnknownTests(unittest.TestCase):
    def setUp(self):
        self.crop = np.full((32, 40), 255, np.uint8)
        self.crop[4:28, 8:32:2] = 0
        self.icon = np.array([0, 0] + [.99] * 6 + [0, 0], np.float32)

    def test_aligned_weak_ctc_and_consecutive_unknowns(self):
        raw = ([1, 1, 0, 2, 3, 4], [.1, .99, .01, .12, .14, .96])
        for hand in (False, True):
            result = resolve_icon_line("前亜☆後", raw, self.crop, None, is_hand=hand)
            self.assertEqual(result[1:4], ("前■後", True, [[1, 2]]))
        self.assertEqual(resolve_icon_line("□額", None, self.crop, None)[1], "■額")

    def test_recover_only_supported_slots(self):
        crop = np.full((32, 144), 255, np.uint8)
        ids = np.zeros(72, np.int32)
        ids[[10, 20, 40, 50, 60]] = np.arange(1, 6)
        main = ids, np.full(72, .99)
        alt = np.arange(1, 7), np.full(6, .99)
        args = ("確認承認済", main, crop, "確認印承認済", alt)
        self.assertIsNone(_recover_gap(*args))
        crop[8:24, 50:60] = 0
        self.assertEqual(_recover_gap(*args), "確認印承認済")
        alt[1][2] = .55
        self.assertEqual(_recover_gap(*args), "確認□承認済")
        self.assertIsNone(_recover_gap(*args[:3], "確認印未承認", alt))

    def test_readers_disagree_only_on_unreliable_glyph(self):
        weak = ([1, 2, 3], [.99, .35, .99])
        strong = ([1, 2, 3], [.99, .98, .99])
        moderate = ([1, 2, 3], [.99, .60, .99])
        self.assertEqual(_mask_disagreement("修繕費", moderate, "修緒費", moderate), "修繕費")
        self.assertEqual(_mask_disagreement("前齬後", weak, "前餅後", weak), "前□後")
        self.assertEqual(_mask_disagreement("前恒後", strong, "前餅後", weak), "前恒後")
        self.assertEqual(_mask_disagreement("前恒後", weak, "前恒後", weak), "前恒後")
        self.assertEqual(_mask_disagreement("前1後", weak, "前7後", weak), "前1後")

    def test_shape_requires_visible_boundaries_and_aligned_scores(self):
        im = np.full((32, 96), 255, np.uint8)
        im[5:27, 2:22] = im[5:27, 50:70] = im[5:27, 74:94] = 0
        im[5:27, 33:38] = 0
        raw = ([1, 2, 3, 4], [1., .90, 1., 1.])
        self.assertEqual(resolve_icon_line("管理台帳", raw, im, None)[1:4], ("管■台帳", True, [[1, 2]]))
        for line in ("管理A帳", "管１台帳"):
            self.assertEqual(resolve_icon_line(line, raw, im, None)[1], line)
        self.assertEqual(resolve_icon_line("管理台帳", raw, im, None, True)[1], "管理台帳")
        self.assertEqual(resolve_icon_line("管理台帳", ([1], [.7]), im, None)[1], "管理台帳")
        im[15, :] = 0
        self.assertEqual(resolve_icon_line("管理台帳", raw, im, None)[1], "管理台帳")

    def test_missing_or_unaligned_logits_do_not_mask(self):
        for raw in (None, ([1], [.1]), ([1, 2], [.1]), ([1, 0, 2], [.99, .01, .98])):
            self.assertEqual(resolve_icon_line("契約", raw, self.crop, None)[1], "契約")

    def test_standalone_and_handwriting_control(self):
        self.assertEqual(resolve_icon_line("0", None, self.crop, self.icon, True)[0], "icon_only")
        self.assertEqual(resolve_icon_line("文字", None, self.crop, self.icon, True)[1], "文字")
        self.assertEqual(resolve_icon_line("0", None, self.crop, self.icon * .8, True)[1], "0")

    def test_narrow_zero_and_confident_kanji_survive(self):
        raw = ([0, 1, 0], [1, .999, 1])
        self.crop[:, :14] = self.crop[:, 26:] = 255
        self.assertEqual(resolve_icon_line("0", raw, self.crop, self.icon)[1], "0")
        self.assertEqual(resolve_icon_line("恒", raw, self.crop, self.icon * .92)[1], "恒")

    def test_inline_missing_glyph_and_leading_punctuation(self):
        a = np.tile(self.crop, (1, 2))
        scores = np.pad(self.icon, (0, 10))
        raw = ([0, 1, 0, 2], [1, .52, 1, .99])
        self.assertEqual(resolve_icon_line("※注", raw, a, scores * .92)[1], "※注")
        self.assertEqual(resolve_icon_line("島注", raw, a, scores)[1:4], ("■注", True, [[0, 1]]))


if __name__ == "__main__":
    unittest.main()
