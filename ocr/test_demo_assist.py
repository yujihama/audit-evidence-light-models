"""Run in ocr/ via python -m unittest -q test_demo_assist."""

from contextlib import redirect_stderr
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import demo_assist as assist
import demo_fields as manual
from demo_columns import leading_mark, turn
from demo_regions import select


def quad(box):
    x, y, r, b = box
    return [[x, y], [r, y], [r, b], [x, b]]


def line(box, text="123", **options):
    return dict(
        dict(box=quad(box), text=text, src="det", conf=0.999, check=False), **options
    )


def result(im, lines=(), **kwargs):
    h, w = im.shape[:2]
    return dict(w=w, h=h, profile="commercial_int8", lines=list(lines), **kwargs)


def crop(name, candidate="123", **options):
    return dict(
        dict(
            id=name,
            candidate=candidate,
            status="要確認",
            image={},
            reasons=[],
            auto_value=None,
        ),
        **options,
    )


def image():
    return np.full((135, 420, 3), 255, np.uint8)


def sample_page(im, fields):
    return dict(
        number=1, width=im.shape[1], height=im.shape[0], rotation=0, fields=fields
    )


def field(name, box, kind="id"):
    return dict(id=name, box=list(box), kind=kind)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.im = image()
        self.ref = assist.reference(b"demo")
        self.b = [9, 15, 129, 50]

    def test_matched_only_for_exact_original_and_correct_page_size(self):
        for path in assist.SAMPLES:
            raw = path.read_bytes()
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            h, w = im.shape[:2]
            digest = assist.reference(raw)
            page = assist.match(digest, w, h)
            self.assertTrue(page)
            self.assertIsNone(assist.match(assist.reference(raw + b" "), w, h))
            self.assertIsNone(assist.match(assist.reference(raw, 1), w, h))
            with self.assertRaises(ValueError):
                assist.match(digest, w - 1, h)
            self.assertTrue(
                all(set(x) <= {"id", "box", "kind", "row"} for x in page["fields"])
            )

    def test_registered_zero_lines_reads_every_slot_once_without_transcript(self):
        raw, spec = manual.sample("print")
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
        blank = result(im)
        calls = []

        def read(pixels, page):
            calls.append(deepcopy(page))
            self.assertIs(pixels, im)
            for f in page["fields"]:
                self.assertEqual(set(f), {"kind", "id", "box"})
                self.assertTrue(f["id"].isdigit())
            return dict(
                fields=[
                    crop(o["id"], "127", line_review=dict(candidate="確認"))
                    for o in page["fields"]
                ]
            )

        out = assist.review(im, blank, assist.reference(raw), reader=read)
        self.assertEqual(len(calls), 1)
        self.assertEqual(out["expected"], len(spec["fields"]))
        self.assertEqual(out["matched_fields"], out["expected"])
        expected = [o for o in out["items"] if o["origin"] == "expected"]
        self.assertTrue(
            all(o["status"] == "未検出" and o["action"] == "add" for o in expected)
        )
        self.assertFalse(out["coverage_verified"])
        self.assertFalse(out["auto_applied"])
        self.assertFalse(blank["lines"])

    def test_ledger_has_no_truth_and_large_inventories_are_chunked(self):
        page = sample_page(
            self.im,
            [
                dict(
                    field(
                        "slot" + str(i),
                        [
                            i % 20 * 15,
                            i // 20 * 15,
                            i % 20 * 15 + 13,
                            i // 20 * 15 + 13,
                        ],
                    ),
                    row=1,
                    length=4,
                    truth="DO_NOT_PASS",
                    allowed_chars="anything",
                )
                for i in range(133)
            ],
        )
        page["expected_rows"] = [
            dict(id=1, fields=[o["id"] for o in page["fields"]] + ["missing"])
        ]
        page["number"] = 2
        doc = dict(sha256=self.ref[0], pages=[page])
        calls = []

        def read(im, spec):
            self.assertNotIn("DO_NOT_PASS", str(spec))
            self.assertNotIn("length", str(spec))
            self.assertEqual(spec["number"], 2)
            calls.append(len(spec["fields"]))
            return dict(
                fields=[
                    crop(o["id"], "", image=dict(blank=True)) for o in spec["fields"]
                ]
            )

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "manifest.json"
            f.write_text(json.dumps(dict(documents=[doc])), encoding="utf8")
            with patch.dict(os.environ, OCR_ASSIST_MANIFEST=str(f)):
                self.assertIsNone(assist.match(self.ref, 420, 135))
                out = assist.review(
                    self.im, result(self.im), (self.ref[0], 1), reader=read
                )
        self.assertEqual(calls, [128, 5])
        self.assertEqual(out["missing_definitions"], [dict(row=1, field="missing")])
        self.assertEqual(out["matched_fields"], 133)
        self.assertEqual(out["counts"]["空欄の可能性"], 133)
        self.assertEqual(out["state"], "partial")

    def test_unregistered_dense_image_with_zero_lines(self):
        raw, _ = manual.sample("photo")
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
        offers, _, _ = select(im, result(im))
        self.assertGreater(len(offers), 5)
        self.assertTrue(all(o["origin"] == "residual" for o in offers))
        out = assist.review(self.im, result(self.im), self.ref)
        self.assertEqual(out["state"], "empty")
        self.assertFalse(out["coverage_verified"])

    def test_matching_none_never_reuses_field_calibration(self):
        lines = [
            line(self.b, "2026/04/15"),
            line([140, 15, 280, 50], "東山支店", conf=0.18),
            line([285, 15, 403, 50], "摘要外", conf=0.99),
            line([12, 65, 104, 93], "1,230"),
            line([125, 65, 254, 93], "P■8", unknown_spans=[[1, 2]]),
            line([260, 65, 365, 93], "横書", vert=True),
        ]
        r = result(self.im, lines)
        for profile in (
            "commercial",
            "commercial_int8",
            "commercial_lite",
            "commercial_lite_int8",
        ):
            r["profile"] = profile
            offers, _, skipped = select(self.im, r)
            kinds = {i["source"]: i["kind"] for i in offers}
            self.assertEqual(
                kinds,
                {
                    "2026/04/15": "date",
                    "東山支店": "jp_line",
                    "1,230": "amount",
                    "P■8": "id",
                },
            )
            self.assertEqual(skipped["vertical"], 1)
        r["profile"] = "unregistered"
        self.assertNotIn("東山支店", [o["source"] for o in select(self.im, r)[0]])

    def test_table_duplicate_is_evidence_not_a_second_approval(self):
        r = result(self.im, [line(self.b, "122"), line(self.b, "123", src="tab")])
        r["tables"] = [
            dict(cells=[dict(poly=quad([4, 10, 135, 53]), text="125", c0=0)])
        ]
        saved = deepcopy(r)
        offers, _, _ = select(self.im, r)
        self.assertEqual(len(offers), 1)
        item = offers[0]
        self.assertEqual(item["line_ids"], [0])
        self.assertEqual(item["duplicate_ids"], [1])
        self.assertIn("123", item["alternatives"])
        self.assertIn("125", item["alternatives"])
        self.assertTrue(item["flagged"])
        self.assertEqual(r, saved)

    def test_multirow_grid_cell_is_not_an_extra_declared_field(self):
        page = sample_page(
            self.im, [field("one", [10, 10, 165, 55]), field("two", [10, 55, 165, 100])]
        )
        table = dict(cells=[dict(poly=quad([8, 8, 166, 102]), text="12345", c0=0)])
        offers, _, _ = select(self.im, result(self.im, tables=[table]), page)
        self.assertEqual([o["origin"] for o in offers], ["expected", "expected"])

    def test_merged_table_cell_cannot_concatenate_independent_lines(self):
        first = line(self.b, "88011234")
        next_line = line([156, 13, 284, 48], "23,453")
        wide = dict(
            cells=[dict(poly=quad([5, 8, 300, 57]), text="8801123423,413", c0=0)]
        )
        offers, _, _ = select(
            self.im, result(self.im, [first, next_line], tables=[wide])
        )
        self.assertEqual({o["source"] for o in offers}, {"88011234", "23,453"})
        self.assertTrue(all(len(o["line_ids"]) == 1 and o["flagged"] for o in offers))

    def test_missing_value_beside_caption_is_grounded_in_pixels(self):
        r = result(self.im, [line([10, 15, 105, 47], "伝票番号")])
        initial = select(self.im, r)[0]
        self.assertFalse(any(o["origin"] == "label" for o in initial))
        cv2.line(self.im, (115, 54), (358, 54), (43, 43, 43), 1)
        self.assertFalse(any(o["origin"] == "label" for o in select(self.im, r)[0]))
        cv2.putText(
            self.im,
            "DR-0521489",
            (171, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (194, 194, 194),
            1,
        )
        offers = select(self.im, r)[0]
        missing = [o for o in offers if not o["line_ids"]]
        self.assertEqual([o["origin"] for o in missing], ["label"])
        self.assertEqual(missing[0]["kind"], "id")
        self.assertEqual(
            assist._review(missing[0], crop("0", "DR-0521489"))["action"], "add"
        )
        # OpenCV 4 and 5 give Hershey text different advances. Anchor both
        # detections to the actual ink independently of the proposal code.
        left, top, w, h = cv2.boundingRect((self.im[:, :, 0] == 194).astype(np.uint8))
        right, bottom = left + w, top + h
        self.assertGreater(w, 90)
        r["lines"].extend(
            [
                line([left, top, left + 10, bottom], "D"),
                line([right - 10, top, right, bottom], "9"),
            ]
        )
        fragments = next(o for o in select(self.im, r)[0] if o["origin"] == "label")
        self.assertEqual(fragments["line_ids"], [1, 2])
        self.assertEqual(fragments["source"], "D9")
        self.assertEqual(
            assist._review(fragments, crop("0", "DR-0521489"))["action"], "replace"
        )

        # A short neighbouring field outside the ink must never be overwritten.
        r["lines"][-1] = line([right + 16, top, right + 26, bottom], "9")
        self.assertFalse(any(o["origin"] == "label" for o in select(self.im, r)[0]))

    def test_sparse_binary_value_has_no_selectable_guess(self):
        r = result(self.im, [line([10, 15, 105, 47], "口座番号")])
        for x, y in [
            (150, 27),
            (161, 27),
            (174, 27),
            (181, 28),
            (163, 34),
            (180, 35),
            (190, 31),
        ]:
            self.im[y : y + 2, x] = 0
        items = select(self.im, r)[0]
        offer = next(o for o in items if o["origin"] == "label")
        check = assist._review(offer, crop("0", "777"))
        self.assertEqual(check["status"], "未検出")
        self.assertFalse(check["candidate"])
        self.assertIsNone(check["action"])

    def test_detached_mark_is_not_an_invented_minus(self):
        box = [120, 25, 265, 57]
        for k in range(4):
            im = image()
            cv2.rectangle(im, (103, 40), (113, 41), (0, 0, 0), -1)
            im = np.ascontiguousarray(np.rot90(im, -k))
            r = result(
                im,
                [line(turn(box, 420, 135, -k), "3,455")],
                side=bool(k % 2),
                up=k >= 2,
            )
            o = select(im, r)[0][0]
            self.assertLess(turn(o["box"], r["w"], r["h"], k)[0], 103)
            self.assertEqual(o["source"], "3,455")
            check = assist._review(o, crop("0", "3,455"))
            self.assertTrue(check["needs_review"])
            self.assertEqual(check["candidate"], "3,455")
            self.assertIsNone(check["action"])

    def test_inline_label_requires_visual_gap(self):
        b = [9, 15, 284, 50]
        r = result(self.im, [line(b, "伝票番号AX-9140234")])
        item = select(self.im, r)[0][0]
        self.assertFalse(item["safe"])
        self.assertTrue(item["flagged"])
        cv2.putText(
            self.im, "REF4", (14, 43), cv2.FONT_HERSHEY_SIMPLEX, 1.13, (50, 50, 50), 2
        )
        cv2.putText(
            self.im,
            "AX-9140234",
            (120, 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (50, 50, 50),
            2,
        )
        item = select(self.im, r)[0][0]
        self.assertEqual([p["kind"] for p in item["pieces"]], ["jp_line", "id"])
        self.assertLess(item["pieces"][0]["box"][2], item["pieces"][1]["box"][0])
        self.assertTrue(item["safe"])
        self.assertTrue(item["flagged"])

    def test_unassigned_grid_cell_with_print_and_empty_neighbor(self):
        cv2.putText(
            self.im, "149", (18, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (10, 10, 10), 2
        )
        table = dict(
            cells=[
                dict(poly=quad([10, 10, 158, 57]), text="", c0=0),
                dict(poly=quad([158, 10, 309, 57]), text="", c0=1),
            ]
        )
        offers, _, skipped = select(self.im, result(self.im, tables=[table]))
        self.assertEqual([o["origin"] for o in offers], ["cell"])
        self.assertEqual(skipped.get("empty_cells"), 1)

    def test_spanning_detection_is_not_overwritten(self):
        page = sample_page(
            self.im, [field("left", [8, 8, 142, 55]), field("right", [142, 8, 280, 55])]
        )
        offers, _, _ = select(
            self.im, result(self.im, [line([12, 12, 250, 50], "111222")]), page
        )
        self.assertTrue(
            all(not o["safe"] and o["context"] == ["111222"] for o in offers)
        )
        self.assertTrue(
            all(assist._review(o, crop("0"))["action"] is None for o in offers)
        )

    def test_one_joint_decision_requires_all_readings_and_full_coverage(self):
        r = result(self.im, [line([12, 12, 250, 50], "111222")])
        fields = [
            dict(field("left", [8, 8, 142, 55]), row="row"),
            dict(field("right", [142, 8, 280, 55]), row="row"),
        ]

        def run(items, second):
            with patch.object(
                assist, "match", return_value=sample_page(self.im, items)
            ):
                return assist.review(
                    self.im,
                    r,
                    self.ref,
                    reader=lambda im, s: dict(
                        fields=[
                            crop(f["id"], "111")
                            if f["box"][0] < 100
                            else dict(second, id=f["id"])
                            for f in s["fields"]
                        ]
                    ),
                )

        done = run(fields, crop("1", "232"))
        self.assertEqual(done["matched_fields"], 2)
        self.assertEqual(done["crops"], 2)
        self.assertEqual(len(done["items"]), 1)
        group = done["items"][0]
        self.assertEqual(group["status"], "結合行の確認")
        self.assertEqual(group["candidate"], "111　232")
        self.assertEqual(group["line_ids"], [0])
        self.assertEqual(group["action"], "replace")
        for case in (
            crop("1", "232", status="部分不明"),
            crop("1", "", image=dict(blank=True)),
            crop("1", "", error=True),
            crop("1", "?"),
        ):
            partial = run(fields, case)
            self.assertEqual(len(partial["items"]), 2)
            self.assertTrue(all(p["action"] is None for p in partial["items"]))
        for right in (
            dict(fields[1], row="other"),
            dict(fields[1], box=[152, 8, 280, 55]),
        ):
            out = run([fields[0], right], crop("1", "222"))
            self.assertTrue(all(p["action"] is None for p in out["items"]))
        inset = [fields[0], dict(fields[1], box=[145, 8, 280, 55])]
        self.assertEqual(len(run(inset, crop("1", "222"))["items"]), 1)
        self.im[32:35, 142:145] = 0
        self.assertTrue(
            all(p["action"] is None for p in run(inset, crop("1", "222"))["items"])
        )
        item = select(self.im, r, sample_page(self.im, fields[:1]))[0][0]
        self.assertFalse(item["safe"])

    def test_orientation_and_spanning_line_are_applied_once(self):
        base = image()
        cv2.putText(
            base, "1187", (15, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (8, 8, 8), 2
        )
        cv2.putText(
            base, "2622", (180, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (8, 8, 8), 2
        )
        for k in range(4):
            im = np.ascontiguousarray(np.rot90(base, -k))

            def location(a):
                return turn(a, 420, 135, -k)

            r = result(
                im,
                [
                    line(location([27, 8, 95, 35]), "口座"),
                    line(location([166, 8, 247, 35]), "金額"),
                    line(location([12, 65, 254, 100]), "17872622"),
                    line(location([287, 65, 395, 100]), "備考欄"),
                ],
                side=k % 2 == 1,
                up=k >= 2,
            )

            def read(img, spec):
                self.assertEqual(spec["rotation"], 90 * k)
                return dict(
                    fields=[
                        crop(
                            f["id"],
                            "1187" if f["kind"] == "account" else "2622",
                            line_review=dict(candidate="項目"),
                        )
                        for f in spec["fields"]
                    ]
                )

            review = assist.review(im, r, self.ref, reader=read)
            match = next(o for o in review["items"] if o["source"] == "17872622")
            self.assertEqual(match["candidate"], "1187　2622")
            self.assertEqual(match["line_ids"], [2])
            self.assertEqual(match["action"], "replace")

    def test_detached_mark_coordinates_are_valid_in_every_orientation(self):
        gray = np.full((90, 240), 253, np.uint8)
        gray[39:42, 35:45] = 0
        box = [51, 25, 203, 55]
        lines = [line(box, "12,556,781.01")]
        im = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        items, _, _ = select(im, result(im, lines), None, ())
        item = next(i for i in items if i["line_ids"] == [0])
        self.assertTrue(item["detached_mark"])
        self.assertTrue(item["flagged"])
        for angle in range(4):
            rotated = np.rot90(gray, -angle)
            expanded = leading_mark(rotated, turn(box, 240, 90, -angle), angle)
            self.assertEqual(expanded, turn([33, 25, 203, 55], 240, 90, -angle))
            self.assertTrue(all(type(v) is int for v in expanded))
            self.assertEqual(json.loads(json.dumps(expanded)), expanded)

    def test_binary_amount_agreement_does_not_certify_sign(self):
        r = result(self.im, [line(self.b, "12,300")])
        item = select(self.im, r)[0][0]
        o = assist._review(item, crop("0", "12,300", reasons=["binary_amount_review"]))
        self.assertTrue(o["needs_review"])
        self.assertIsNone(o["action"])
        self.assertEqual(o["status"], "符号の確認")

    def test_statuses_and_locked_reader_on_original_pixels(self):
        raw, spec = manual.sample("photo")
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
        with patch(
            "demo_fields.PageComparison",
            side_effect=AssertionError("second page model"),
        ):
            out = assist.review(
                im, result(im), assist.reference(raw), threads=1, auto_apply=False
            )
        self.assertEqual(out["state"], "done")
        values = {o["field_id"]: o["candidate"] for o in out["items"]}
        self.assertEqual(values["r0-date"], "2026/10/31")
        self.assertIn("支払明細", values["r0-jp_line"])
        self.assertTrue(all(o["auto_value"] is None for o in out["items"]))
        item = select(self.im, result(self.im, [line(self.b, "92■80")]))[0][0]
        self.assertEqual(assist._review(item, crop("0", "92380"))["status"], "部分不明")
        self.assertIsNone(assist._review(item, crop("0", "9□380"))["action"])
        self.assertEqual(
            assist._review(item, crop("0", "", image={"blank": True}))["status"],
            "空欄の可能性",
        )
        self.assertEqual(assist._review(item, None)["status"], "処理失敗")

    def test_failure_or_off_preserves_whole_page(self):
        r = result(self.im, [line(self.b)])
        before = deepcopy(r)
        with redirect_stderr(io.StringIO()):
            out = assist.attach(r, self.im, self.ref, reader=lambda *args: 1 / 0)
            self.assertEqual(out.pop("assist")["state"], "failed")
            self.assertEqual(out, before)
            with patch("demo_assist.select", side_effect=RuntimeError("no assist")):
                self.assertEqual(assist.attach(r, self.im, None), before)
                self.assertEqual(
                    assist.attach(r, self.im, self.ref).pop("assist")["state"], "failed"
                )
                self.assertEqual(r, before)

    def test_page_engine_invoked_only_once(self):
        with patch.object(sys, "argv", ["demo_app.py", "8765", "commercial_int8", "1"]):
            import demo_app
        import page_pool

        raw, _ = manual.sample("print")
        with patch(
            "page_pool.run_ocr_and_tables", wraps=page_pool.run_ocr_and_tables
        ) as spy:
            r = demo_app.run(
                raw, assist=True, force="commercial_int8", do_seal=False, do_table=False
            )
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(r["assist"]["matched_fields"], 23)


if __name__ == "__main__":
    unittest.main()
