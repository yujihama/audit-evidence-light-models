"""Run from the ocr directory with python -m unittest test_demo_fields."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import unittest

import cv2
import numpy as np

import demo_fields as demo
from field_audit.printed import execute


class FieldDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = demo.FieldDemo(threads=2)
        cls.raw, cls.page = demo.sample("print")

    def test_two_examples_match_cli_even_with_no_answers_supplied(self):
        manifest = json.loads((demo.EXAMPLES / "manifest.json").read_bytes())
        cli = execute(manifest, demo.EXAMPLES, threads=2)
        service = demo.FieldDemo(threads=2)
        expected = json.loads((demo.EXAMPLES / "expected.json").read_bytes())
        for doc in cli["documents"]:
            raw, spec = demo.sample(doc["id"])
            out = service.read(raw, dict(page=0, definition=spec))
            # Compare every field, including review reasons and alternate views.
            self.assertEqual(out["page"]["fields"], doc["pages"][0]["fields"])
            self.assertEqual(out["page"]["pixel_sha256"], doc["pages"][0]["pixel_sha256"])
            self.assertFalse(out["page"]["complete"])
            self.assertFalse(out["page"]["row_issues"])
            self.assertEqual(len(out["page"]["fields"]), 23)
            self.assertNotIn("comparison", out)
            self.assertIsNone(service._comparison)
            self.assertEqual(out["run"]["source_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(len(out["run"]["readers"]), 2)
            self.assertIn("print_only", out["run"]["line_review"])
            for field in out["page"]["fields"]:
                self.assertIsNone(field["auto_value"])
                self.assertFalse(field["coverage_verified"])
                self.assertEqual(field["status"], "要確認")
                self.assertEqual(
                    field.get("line_review", field)["candidate"], expected[field["id"]].replace("　", "")
                )
            json.dumps(out, allow_nan=False)

    def test_unknown_or_duplicate_fields_are_rejected_before_inference(self):
        original = self.page["fields"][0]
        for field in (
            None,
            dict(original, kind="untrusted"),
            dict(original, id=""),
            dict(original, id="\n"),
            dict(original, box=[-1, 1, 10, 10]),
            dict(original, box=[True, 1, 10, 10]),
            dict(original, box=[10, 1, 10, 10]),
            dict(original, box=[0, 0, 5000, 5000]),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                demo.definition(dict(self.page, fields=[field]), 0, 985, 662)
        for changes in (
            dict(number=2),
            dict(width=986),
            dict(height=0),
            dict(rotation=60),
            dict(fields=[]),
            dict(expected_rows=[None]),
            dict(fields=[original, original]),
            dict(fields=[original] * (demo.MAX_FIELDS + 1)),
        ):
            with self.subTest(keys=changes.keys()), self.assertRaises(ValueError):
                demo.definition(dict(self.page, **changes), 0, 985, 662)
        with self.assertRaises(ValueError):
            demo.sample("../expected")
        with self.assertRaises(ValueError):
            demo.render(self.raw, -1, 216)
        with self.assertRaises(ValueError):
            self.demo.read(self.raw, dict(page=0, detect=True, definition=self.page))
        with self.assertRaises(ValueError):
            demo.FieldDemo(allow_comparison=False).read(self.raw, dict(page=0, detect=True))

    def test_the_image_alone_supplies_candidates_and_blank_is_not_verified(self):
        spec = deepcopy(self.page)
        field = dict(spec["fields"][0], candidate="FAKE", text="FAKE", file="fake", auto_value="FAKE")
        spec["fields"] = [field]
        blank = np.full((662, 985, 3), 255, np.uint8)
        raw = cv2.imencode(".png", blank)[1].tobytes()
        result = self.demo.read(raw, dict(page=0, definition=spec))
        self.assertNotIn("FAKE", json.dumps(result))
        f = result["page"]["fields"][0]
        self.assertTrue(f["image"]["blank"])
        self.assertIn("crop_blank", f["reasons"])
        self.assertFalse(f.get("line_review"))
        self.assertEqual(f["candidate"], "")
        self.assertIsNone(f["auto_value"])
        self.assertIn("row_inventory_mismatch", result["page"]["reasons"])

    def test_rgb_preview_and_ocr_use_identical_decoded_pixels(self):
        img = demo.render(self.raw, 0, 216)
        raw = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 83])[1].tobytes()
        png = demo.preview(raw, 0, 216)
        view = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        r = self.demo.read(raw, dict(page=0, definition=self.page))
        self.assertEqual(hashlib.sha256(view.tobytes()).hexdigest(), r["page"]["pixel_sha256"])

    def test_compare_is_additive_and_keeps_the_primary_output(self):
        base = self.demo.read(self.raw, dict(page=0, definition=self.page))
        paired = self.demo.read(self.raw, dict(page=0, definition=self.page, compare=True))
        self.assertEqual(base["page"]["fields"], paired["page"]["fields"])
        self.assertEqual(paired["comparison"]["profile"], "commercial_int8")
        checks = paired["comparison"]["fields"]
        self.assertEqual([f["id"] for f in checks], [f["id"] for f in self.page["fields"]])
        self.assertTrue(all("auto_value" not in f for f in checks))
        self.assertIn("2026/10/31", [f["source_text"] for f in checks])
        self.assertNotIn("comparison", self.demo.read(self.raw, dict(page=0, definition=self.page)))
        json.dumps(paired, allow_nan=False)

    def test_automatic_drafts_and_zero_hits(self):
        out = self.demo.read(self.raw, dict(page=0, detect=True))
        self.assertTrue(out["run"]["automatic_boxes"])
        self.assertTrue(out["page"]["fields"])
        self.assertFalse(out["page"]["complete"])
        self.assertTrue(all(f["auto_value"] is None for f in out["page"]["fields"]))
        raw = cv2.imencode(".png", np.full((400, 600, 3), 255, np.uint8))[1].tobytes()
        blank = self.demo.read(raw, dict(page=0, detect=True))
        self.assertFalse(blank["page"]["fields"])
        self.assertFalse(blank["page"]["complete"])
        self.assertIn("no_expected_fields", blank["page"]["reasons"])

    def test_drafts_keep_missing_slots_unresolved_and_do_not_copy_text(self):
        line = dict(text="2026/08/09", box=[[-2, 1], [66, 1], [66, 19], [-2, 19]])
        result = dict(w=65, h=50, lines=[line, dict(line, vert=True)], side=True, up=True)
        spec, skipped = demo.proposals(result, 2)
        self.assertEqual(skipped, 1)
        self.assertEqual(spec["rotation"], 270)
        self.assertEqual(spec["fields"], [dict(id="line-1", kind="date", box=[0, 1, 65, 19])])
        self.assertEqual(demo._suggest_kind("-3,000.00"), "amount")
        self.assertEqual(demo._suggest_kind("令和8年"), "jp_line")
        self.assertEqual(demo._suggest_kind("A-135982"), "id")

    @unittest.skipUnless(importlib.util.find_spec("pypdfium2"), "optional PDF adapter")
    def test_pdf_pages_use_independent_grids_and_document_order(self):
        import pypdfium2 as pdfium

        buf = io.BytesIO()
        with pdfium.PdfDocument.new() as pdf:
            for width, height in [(200, 100), (160, 120)]:
                pdf.new_page(width, height).close()
            pdf.save(buf)
        raw = buf.getvalue()
        self.assertEqual(demo.pdf_count(raw), 2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            sizes = list(pool.map(lambda i: demo.render(raw, i, 216).shape, [0, 1, 1, 0]))
        self.assertEqual(sizes, [(300, 600, 3), (360, 480, 3), (360, 480, 3), (300, 600, 3)])
        with self.assertRaises(ValueError):
            demo.render(raw, 2, 216)
        with self.assertRaises(ValueError):
            demo.pdf_count(b"%PDF-invalid")
        spec = dict(number=2, width=480, height=360, fields=[dict(id="a", kind="date", box=[1, 1, 60, 29])])
        self.assertEqual(self.demo.read(raw, dict(page=1, definition=spec))["page"]["number"], 2)
        with self.assertRaises(ValueError):
            self.demo.read(raw, dict(page=0, definition=spec))

    def test_dom_ids_and_symbols_are_unique(self):
        html = Path(__file__).with_name("demo_fields.html").read_text(encoding="utf-8")
        js = Path(__file__).with_name("demo_fields.js").read_text(encoding="utf-8")
        ids = re.findall(r' id="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(re.findall(r'\$\("([^"]+)"\)', js)) - set(ids))
        self.assertFalse(set(re.findall(r'<use href="#([^"]+)"', html)) - set(ids))
        self.assertNotIn("expected.json", js)


if __name__ == "__main__":
    unittest.main()
