"""Run from ocr/ with python -m unittest -v test_field_audit. No network or reference scans."""

import csv
import io
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from field_audit.__main__ import review_csv, run_documents, validate
from field_audit.collect import by_filename
from field_audit.decision import decide
from field_audit.engine import source_pages
from field_audit.evidence import ctc_trace, norm, reconcile_lines
from field_audit.image import CHARS, MODEL
from field_audit.ledger import (
    apply_amount_review,
    failed_page,
    process_page,
    reconcile_document,
    reconcile_intake,
)
from field_audit.observe import observe, residual, xy_peaks
from field_audit.provenance import (
    PROFILES,
    check_engine,
    digest,
    expected_models,
    fingerprint,
    optional_heads,
)
from field_audit.review import write_review
from field_audit.risk import Risk
from field_audit.vision import FieldReader, decode, prepare


def line(x, text, *, w=30, y=8, src="det", check=False):
    return dict(
        box=[[x, y], [x + w, y], [x + w, y + 21], [x, y + 21]],
        text=text,
        src=src,
        check=check,
        conf=0.995,
        min_conf=0.994,
    )


def page_def():
    return dict(
        number=1,
        width=160,
        height=80,
        fields=[
            dict(id="f1", row=0, kind="id", box=[0, 0, 80, 40]),
            dict(id="f2", row=0, kind="id", box=[80, 0, 160, 40]),
            dict(id="f3", row=1, kind="id", box=[0, 40, 80, 80]),
            dict(id="f4", row=1, kind="amount", box=[80, 40, 160, 80], required=False),
        ],
    )


def fixture():
    img = np.full((80, 160, 3), 255, np.uint8)
    for x, y in [(20, 10), (100, 10), (20, 50)]:
        img[y : y + 16, x : x + 10] = 0
    return (
        img,
        page_def(),
        dict(
            w=160,
            h=80,
            profile="commercial_int8",
            lines=[line(10, "1"), line(90, "1"), line(10, "1", y=48)],
        ),
    )


class Reader:
    sha256, stroke_sha256 = "test-only", "test-only"

    def run(self, jobs):
        return [
            dict(
                mode=mode,
                text="1",
                min_conf=0.99,
                gap=9.0,
                peaks=[],
                count=1.0,
                centers=[[box[0] + 25.0, box[1] + 18.0]],
                reject=0.0,
            )
            for _, box, rot, mode in jobs
        ]


class Policy:
    config = dict(
        visual_sha256="test-only",
        stroke_sha256="test-only",
        source=dict(profile="commercial_int8"),
        count_radii=dict(normal=0.5, boundary=3.0),
        threshold=0.02,
    )

    def rank(self, obs):
        return [dict(text=obs["readings"][0]["text"], score=0.001)]


class TestGeometry(unittest.TestCase):
    def test_competing_sources(self):
        a = [
            line(10, "12"),
            line(42, "34"),
            line(9, "123", w=67, src="tab"),
            line(95, "12", src="tab"),
        ]
        original = deepcopy(a)
        out = reconcile_lines(a)
        self.assertEqual(a, original)
        self.assertEqual([hit["text"] for hit in out], ["12", "34", "12"])
        self.assertTrue(out[0]["check"] and out[1]["check"])
        self.assertFalse(out[0]["check_before_merge"])
        self.assertEqual(out[0]["alternatives"], [a[2]])
        self.assertEqual(reconcile_lines(out), out)
        self.assertEqual(len(reconcile_lines([line(10, "6"), line(10, "6", y=50, src="tab")])), 2)

    def test_ctc_and_rotation(self):
        raw = (
            np.array([0, 1, 1, 0, 1, 0]),
            np.array([1.0, 0.78, 0.97, 1.0, 0.93, 1.0]),
        )
        c = ctc_trace(raw, "10", [([1, 2], [-0.1, -1.0], 0.97)], None)
        self.assertAlmostEqual(c["peaks"][0]["gap"], 0.9)
        self.assertIsNone(c["second"])
        self.assertEqual(c["text"], "11")
        quad = line(5, "11")
        quad["ctc"] = c
        for rot, axis, sign in ((0, 0, 1), (90, 1, 1), (180, 0, -1), (270, 1, -1)):
            start, end = list(xy_peaks(quad, rot))
            self.assertGreater(sign * (end[axis] - start[axis]), 0)
            self.assertEqual(start[1 - axis], end[1 - axis])
            quad["box"] = quad["box"][1:] + quad["box"][:1]

    def test_density_is_independent_of_ctc_length(self):
        logits = np.zeros((6, len(CHARS) + 1))
        density = np.array([0.0, 0.99, 0.0, 0.0, 0.99, 0.0])
        par = [density, -5.0, (0.0, 0.0, 1.0, 1.0), [0, 0, 80, 40], 0, "original"]
        a = decode(logits, *par)
        logits[2, 1] = 8.0
        b = decode(logits, *par)
        self.assertNotEqual(a["text"], b["text"])
        self.assertEqual(a["centers"], b["centers"])
        self.assertAlmostEqual(a["count"], 1.98)
        self.assertEqual(a["count"], b["count"])

    def test_ink_inside_and_outside(self):
        mask = np.zeros((40, 160), np.uint8)
        mask[12:25, 20:35] = 1
        mask[16:21, 115:121] = 1
        mask[16:21, 149:152] = 1
        hit = line(4, "1111", w=129)
        hit["ctc"] = dict(peaks=[dict(u=u) for u in (0.08, 0.12, 0.16, 0.22)])
        m = residual(mask, [hit], [0, 0, 160, 40], 0)
        self.assertEqual(m["uncovered"], 15)
        self.assertGreater(m["internal_ratio"], 0.1)

    def test_original_pixel_residual_at_all_quarter_turns(self):
        im, spec, result = fixture()
        from field_audit.corpus import rotate_box

        for k in range(4):
            spec["rotation"] = 90 * k
            result.update(side=k % 2 == 1, up=k >= 2)
            obs, outside = observe(im, spec, result, Reader())
            self.assertFalse(outside)
            self.assertEqual(obs[0]["residual"]["outside_ratio"], 0.0)
            self.assertFalse(obs[0]["orientation_mismatch"])
            for f in spec["fields"]:
                f["box"] = rotate_box(f["box"], im.shape[0])
            for hit in result["lines"]:
                hit["box"] = [[im.shape[0] - y, x] for x, y in hit["box"]]
            im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
            result["w"], result["h"] = spec["width"], spec["height"] = (
                im.shape[1],
                im.shape[0],
            )

    def test_disputed_table_is_not_a_second_value(self):
        im, spec, result = fixture()
        result["tables"] = [dict(cells=[dict(poly=[[0, 0], [80, 0], [80, 40], [0, 40]], text="7")])]
        field = process_page(im, spec, result, Reader(), Policy())["fields"][0]
        self.assertEqual(field["candidate"], "1")
        self.assertEqual(field["grid_cells"][0]["text"], "7")
        self.assertIn("grid_disagreement", field["reasons"])
        self.assertIsNone(field["auto_value"])

    def test_adjacent_empty_margin_and_real_spanning_text(self):
        img, spec, result = fixture()
        result["lines"].append(line(75, "1", w=12))
        a, b = process_page(img, spec, result, Reader(), Policy())["fields"][:2]
        self.assertTrue(a["isolated_neighbor"])
        self.assertFalse(b["isolated_neighbor"])
        self.assertIn("cross_field", b["reasons"])
        result["lines"][-1] = line(16, "11", w=134)
        for f in process_page(img, spec, result, Reader(), Policy())["fields"][:2]:
            self.assertFalse(f["isolated_neighbor"])
            self.assertIn("cross_field", f["reasons"])
            self.assertIsNone(f["auto_value"])

    def test_no_false_blank_from_cleaning(self):
        page = np.full((40, 160, 3), 255, np.uint8)
        self.assertTrue(prepare(page, 0)[0]["blank"])
        for color in [(0, 0, 255), (220, 220, 220), (0, 0, 0)]:
            page[20:23, 15:22] = color
            self.assertFalse(prepare(page, 0)[0]["blank"])
        self.assertFalse(prepare(page, 0, np.ones((40, 160), bool))[0]["blank"])
        self.assertFalse(prepare(page * 0, 0)[0]["blank"])
        self.assertEqual(norm("㈱　１２"), "(株)12")
        page.fill(255)
        page[1, :] = 0
        self.assertFalse(prepare(page, 0)[0]["blank"])
        self.assertTrue(prepare(page, 0, page[:, :, 0] == 0)[0]["blank"])

    def test_source_ids(self):
        docs = [{"file": "a.png"}, {"file": "b.png"}]
        self.assertEqual(
            by_filename([("dir/b.png", 2), ("dir/a.png", 1)], docs),
            {"a.png": 1, "b.png": 2},
        )
        with self.assertRaises(ValueError):
            by_filename([("dir/b.png", 1), ("dir/b.png", 2)], docs)
        with self.assertRaises(ValueError):
            by_filename([("dir/a.png", 1)], docs)


class TestCoverage(unittest.TestCase):
    def test_empty_row_page_and_missing_document(self):
        img, spec, result = fixture()
        doc = dict(id="d", pages=[spec])
        good = process_page(img, spec, result, Reader(), Policy())
        self.assertTrue(good["complete"])
        self.assertEqual(good["fields"][3]["status"], "確認済み空欄")
        self.assertEqual(len(good["rows"]), 2)
        self.assertIsNone(good["fields"][3]["auto_value"])
        result["lines"] = result["lines"][2:]
        missing = process_page(img, spec, result, Reader(), Policy())
        self.assertTrue(missing["rows"][0]["missing"])
        self.assertEqual(missing["fields"][0]["status"], "未検出")
        self.assertTrue(missing["fields"][0]["readings"])
        self.assertIsNone(missing["fields"][0]["auto_value"])
        result["lines"] = []
        zero = process_page(img, spec, result, Reader(), Policy())
        self.assertEqual([f["status"] for f in zero["fields"]], ["未検出"] * 3 + ["確認済み空欄"])
        ok = reconcile_document(doc, [good], actual_count=1)
        self.assertEqual(len(ok["match_values"]), 3)
        for pages in [
            [],
            [good, good],
            [zero],
            [missing],
            [failed_page(spec, "timeout")],
        ]:
            d = reconcile_document(doc, pages, actual_count=1)
            self.assertFalse(d["complete"])
            self.assertIsNone(d["match_values"])
            self.assertEqual(len(d["pages"][0]["fields"]), 4)
        for results in ([], [ok, ok], [dict(ok, pages=[])], [dict(ok, id="not-d")]):
            r = reconcile_intake(dict(documents=[doc]), results)
            self.assertEqual(r["expected_fields"], 4)
            self.assertFalse(r["complete"])
            self.assertIsNone(r["documents"][0]["match_values"])
        self.assertFalse(reconcile_intake({"documents": []}, [])["complete"])

    def test_unknown_box_and_missing_required(self):
        img, spec, result = fixture()
        spec["fields"][3]["required"] = True
        spec["fields"][2].pop("box")
        spec["fields"][0]["kind"] = "text"
        fields = process_page(img, spec, result, Reader(), Policy())["fields"]
        self.assertEqual(fields[3]["reasons"], ["required_blank"])
        self.assertEqual(fields[2]["reasons"], ["region_unknown"])
        self.assertIn("no_visual_verification", fields[0]["reasons"])
        for f in [fields[0], fields[2], fields[3]]:
            self.assertIsNone(f["auto_value"])

    def test_independent_ledger_and_undefined_page_ranges(self):
        img, spec, result = fixture()
        inventory = [dict(id=0, fields=["f1", "f2"]), dict(id=1, fields=["f3", "f4"])]
        spec["expected_rows"] = inventory
        d = dict(id="d", pages=[spec])
        validate(dict(documents=[d]))
        good = process_page(img, spec, result, Reader(), Policy())
        self.assertTrue(good["complete"])
        gaps = reconcile_document(dict(d, page_count=1000000), [good], actual_count=1000000)
        self.assertEqual(gaps["undefined_page_ranges"], [[2, 1000000]])
        self.assertIsNone(gaps["match_values"])
        for extra in (dict(id=2, fields=["f5"]), inventory[0], dict(id=0, fields=[])):
            spec["expected_rows"] = inventory + [extra]
            page = process_page(img, spec, result, Reader(), Policy())
            self.assertIn("row_inventory_mismatch", page["reasons"])
            self.assertTrue(page["row_issues"])
            for item in (page, good):
                self.assertIsNone(reconcile_document(d, [item], actual_count=1)["match_values"])

    def test_no_sign_filling_or_count_override(self):
        img, spec, result = fixture()
        obs = observe(img, spec, result, Reader())[0][0]
        self.assertIsNone(obs["second_agree"])
        obs["kind"] = "amount"
        obs["image"]["stroke_loss"] = 0.50
        d = decide(obs, Policy())
        self.assertIn("fragile_amount_sign", d["reasons"])
        self.assertIsNone(d["auto_value"])
        self.assertEqual(d["candidate"], "1")
        obs["length"] = 6
        obs["readings"].append(dict(obs["readings"][0], count=2.0))
        d = decide(obs, Policy())
        self.assertEqual(d["count_range"], [1, 2])
        self.assertIn("count_uncertain", d["reasons"])
        self.assertIn("specified_length_mismatch", d["reasons"])

    def test_unknown_does_not_inflate_count(self):
        img, spec, result = fixture()
        obs = observe(img, spec, result, Reader())[0][0]
        obs["readings"] = [dict(obs["readings"][0], text="2□3", count=3.0)]
        d = decide(obs, Policy())
        self.assertEqual((d["status"], d["display"], d["recognized"]), ("部分不明", "2□3", 2))
        obs["readings"].append(dict(obs["readings"][0], count=4.0))
        d = decide(obs, Policy())
        self.assertEqual(d["display"], "2［不明］3")
        self.assertIsNone(d["auto_value"])

    def test_secondary_sign_probe_cannot_create_a_sign(self):
        img, spec, result = fixture()
        obs = observe(img, spec, result, Reader())[0][0]
        obs["kind"] = "amount"
        policy = Policy()
        policy.config = dict(Policy.config, phase_limit=0.02)
        obs["image"].update(stroke_loss=0.001, phase_loss=0.026)
        for missing in (False, True):
            if missing:
                obs["image"].pop("phase_loss")
            outcome = decide(obs, policy)
            self.assertIn("scan_phase_risk", outcome["reasons"])
            self.assertIsNone(outcome["auto_value"])
            self.assertEqual(outcome["candidate"], "1")

    def test_unknown_original_cannot_be_replaced_with_a_guess(self):
        img, spec, result = fixture()
        result["lines"][0]["text"] = "7□"
        obs = observe(img, spec, result, Reader())[0][0]
        d = decide(obs, Policy())
        self.assertEqual(d["status"], "部分不明")
        self.assertEqual(d["candidate"], "7□")
        self.assertIsNone(d["auto_value"])

    def test_misalignment_drift_and_duplicate(self):
        img, spec, result = fixture()
        good = process_page(img, spec, result, Reader(), Policy())
        doc = dict(id="d", pages=[spec])
        for broken in [
            dict(good, fields=list(reversed(good["fields"]))),
            dict(good, fields=[dict(f, auto_value=None) for f in good["fields"]]),
        ]:
            self.assertIsNone(reconcile_document(doc, [broken], actual_count=1)["match_values"])
        self.assertFalse(reconcile_document(doc, [good], actual_count=2)["complete"])
        self.assertFalse(reconcile_document(dict(doc, page_count=2), [good], actual_count=2)["complete"])
        wrong = Reader()
        wrong.sha256 = "stale"
        self.assertFalse(process_page(img, spec, result, wrong, Policy())["complete"])
        spec["fields"].append(spec["fields"][0])
        with self.assertRaises(ValueError):
            observe(img, spec, result, Reader())

    def test_downstream_rejects_inconsistent_complete_records(self):
        img, spec, result = fixture()
        good = process_page(img, spec, result, Reader(), Policy())
        doc = dict(id="d", pages=[spec])
        for index, change in [
            (0, dict(row=3)),
            (0, dict(box=[1, 2, 3, 4])),
            (0, dict(reasons=["prediction_risk"])),
            (0, dict(auto_value="9")),
            (0, dict(count_range=[0, 2])),
            (3, dict(auto_value="0")),
            (3, dict(image={"blank": False})),
        ]:
            modified = deepcopy(good)
            modified["fields"][index].update(change)
            record = reconcile_document(doc, [modified], actual_count=1)
            self.assertFalse(record["complete"])
            self.assertIsNone(record["match_values"])

    def test_require_amount_original_propagates_to_document(self):
        class ClearStrokes:
            def run(self, jobs):
                return [0.0] * len(jobs)

        img, spec, result = fixture()
        spec["fields"][0]["kind"] = "amount"
        reader = Reader()
        reader.stroke = ClearStrokes()
        doc = dict(id="audit", pages=[spec])
        for shade, policy, hold in [
            (0, None, False),
            (0, "binary", True),
            (46, "binary", False),
            (46, "all", True),
        ]:
            img[10:26, 20:30] = shade
            page = process_page(img, spec, result, reader, Policy(), review_amounts=policy)
            first = page["fields"][0]
            self.assertEqual(first["candidate"], "1")
            self.assertEqual(first["auto_value"], None if hold else "1")
            self.assertEqual(first["status"], "要確認" if hold else "確定")
            self.assertEqual(page["fields"][1]["status"], "確定")
            self.assertEqual(page["fields"][3]["status"], "確認済み空欄")
            self.assertEqual(page["rows"][0]["complete"], not hold)
            record = reconcile_document(doc, [page], actual_count=1)
            self.assertEqual(record["complete"], not hold)
            self.assertEqual(record["match_values"] is None, hold)

    def test_amount_policy_can_only_veto(self):
        f = dict(
            kind="amount",
            status="確定",
            reasons=[],
            candidate="-100.20",
            auto_value="-100.20",
            coverage_verified=True,
            verified_by_second=True,
        )
        original = deepcopy(f)
        out = apply_amount_review(f, "binary")
        self.assertEqual(f, original)
        self.assertIsNone(out["auto_value"])
        self.assertEqual(out["reasons"], ["binary_amount_review"])
        self.assertEqual(out["candidate"], f["candidate"])
        self.assertIs(apply_amount_review(out, "binary"), out)
        with self.assertRaises(ValueError):
            apply_amount_review(f, "misspelling")
        for status in (
            "処理失敗",
            "未検出",
            "要確認",
            "部分不明",
            "読取不能",
            "確認済み空欄",
        ):
            held = dict(f, status=status, auto_value=None)
            self.assertIs(apply_amount_review(held, "all"), held)

    def test_csv_export(self):
        img, spec, result = fixture()
        doc = dict(id="=danger", pages=[spec])
        r = reconcile_intake(dict(documents=[doc]), [])
        out = io.StringIO()
        review_csv(r, out)
        rows = list(csv.reader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[1][0], "'=danger")
        self.assertEqual(rows[1][4], "処理失敗")

    def test_html_source_identity_and_escaping(self):
        img, spec, result = fixture()
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.png").write_bytes(cv2.imencode(".png", img)[1].tobytes())
            doc = dict(id="</script><img src=unsafe>", pages=[spec], file="a.png")
            good = process_page(img, spec, result, Reader(), Policy())
            record = reconcile_document(doc, [good], actual_count=1, source_hash=digest(root / "a.png"))
            manifest = dict(documents=[doc])
            report = reconcile_intake(manifest, [record])
            report["run"] = dict(dpi=216, engine="python", profile="commercial_int8")
            for expected in (4, 0):
                stream = io.StringIO()
                write_review(report, manifest, root, stream)
                self.assertEqual(stream.getvalue().count("data:image/png;base64,"), expected)
                self.assertNotIn("<img src=unsafe>", stream.getvalue())
                (root / "a.png").write_bytes(b"changed")


class TestLocalVerification(unittest.TestCase):
    def test_restore_table_evidence_in_another_field(self):
        img, spec, result = fixture()
        result["lines"] = [
            line(8, "11", w=138),
            line(10, "1", src="tab"),
            line(90, "1", src="tab"),
            result["lines"][2],
        ]
        source = Reader()
        source.verifier = Reader()
        source.verifier.sha256 = "different"
        page = process_page(img, spec, result, source, Policy())
        self.assertTrue(page["complete"])
        for f in page["fields"][:2]:
            self.assertEqual(f["auto_value"], "1")
            self.assertTrue(f["candidates"][0]["reassigned"])
            self.assertTrue(f["verified_by_second"])
            self.assertIn("cross_field", f["prior_reasons"])
            self.assertEqual(f["verification"]["model"], "different")
        self.assertEqual(page["fields"][1]["raw_text"], "1")
        self.assertEqual(page["fields"][0]["spanning_sources"][0]["text"], "11")
        self.assertNotIn("verification", page["fields"][2])
        self.assertNotIn("verification", page["fields"][3])
        result["lines"] = []
        missed = process_page(img, spec, result, source, Policy())
        self.assertTrue(all(f["status"] == "未検出" for f in missed["fields"][:3]))
        self.assertFalse(missed["complete"])

    def test_archived_hit_requires_verification_even_without_crossing(self):
        from field_audit.intervene import without

        img, spec, result = fixture()
        hidden = line(90, "1", src="tab")
        result["lines"] = [
            dict(result["lines"][0], alternatives=[hidden]),
            result["lines"][2],
        ]
        reader = Reader()
        reader.verifier = Reader()
        reader.verifier.sha256 = "second"
        observed = process_page(img, spec, result, reader, Policy())["fields"][1]
        self.assertFalse(observed["crossing"])
        self.assertIn("overlapping_sources", observed["prior_reasons"])
        self.assertTrue(observed["verified_by_second"])
        changed = without(result, spec, {"f2"})
        self.assertTrue(result["lines"][0]["alternatives"])
        self.assertEqual(changed["lines"][0]["alternatives"], [])
        field = process_page(img, spec, changed, reader, Policy())["fields"][1]
        self.assertEqual(field["status"], "未検出")
        self.assertIsNone(field["auto_value"])
        self.assertNotIn("verification", field)
        with self.assertRaises(ValueError):
            without(changed, spec, {"f2"})

    def test_reassignment_keeps_unknown_in_spanning_source(self):
        img, spec, result = fixture()
        reader = Reader()
        reader.verifier = Reader()
        reader.verifier.sha256 = "second"
        result["lines"] = [
            line(8, "1□", w=138),
            line(10, "1", src="tab"),
            line(90, "1", src="tab"),
            result["lines"][2],
        ]
        field = process_page(img, spec, result, reader, Policy())["fields"][0]
        self.assertTrue(field["source_unknown"])
        self.assertIn("original_unknown", field["reasons"])
        self.assertIsNone(field["auto_value"])

    def test_disagreeing_or_unreliable_view_fails_closed(self):
        img, spec, result = fixture()
        result["lines"].append(line(10, "1", src="tab"))
        for change in (
            dict(text="9"),
            dict(count=2.0),
            dict(reject=0.85),
            dict(centers=[]),
            dict(min_conf=0.31),
        ):

            class Other(Reader):
                sha256 = "test-two"

                def run(self, jobs):
                    return [dict(r, **change) for r in super().run(jobs)]

            reader = Reader()
            reader.verifier = Other()
            field = process_page(img, spec, result, reader, Policy())["fields"][0]
            self.assertIn("overlapping_sources", field["reasons"])
            self.assertIsNone(field["auto_value"])
            self.assertFalse(field["verified_by_second"])

    def test_equal_digits_do_not_settle_a_mark_dispute(self):
        img, spec, result = fixture()
        reader = Reader()
        reader.verifier = Reader()
        reader.verifier.sha256 = "tester"
        result["lines"].append(line(10, "1.", src="tab"))
        f = process_page(img, spec, result, reader, Policy())["fields"][0]
        self.assertFalse(f["verified_by_second"])
        self.assertIn("overlapping_sources", f["reasons"])
        self.assertIsNone(f["auto_value"])

    def test_recheck_cannot_relax_risk_or_rescue_a_lost_sign(self):
        img, spec, result = fixture()
        reader = Reader()
        reader.verifier = Reader()
        reader.verifier.sha256 = "trial-only"
        result["lines"].append(line(10, "1", src="tab"))
        policy = Policy()
        policy.config = dict(policy.config, threshold=0.0001)
        a = process_page(img, spec, result, reader, policy)["fields"][0]
        self.assertIn("prediction_risk", a["reasons"])
        self.assertNotIn("verification", a)
        spec["fields"][0]["kind"] = "amount"
        b = process_page(img, spec, result, reader, Policy())["fields"][0]
        self.assertIn("fragile_amount_sign", b["reasons"])
        self.assertIsNone(b["auto_value"])


class TestScanReview(unittest.TestCase):
    def test_scan_veto_never_changes_a_candidate_or_releases_a_prior_hold(self):
        field = dict(
            status="確定",
            kind="amount",
            reasons=[],
            candidate="-7.04",
            auto_value="-7.04",
            coverage_verified=True,
            image={"binary": False},
        )
        for binary, score, hold in [
            (False, 0.04, False),
            (False, 0.05, True),
            (False, None, True),
            (True, 0.0, True),
        ]:
            evidence = dict(score=score, threshold=0.05)
            source = dict(field, image={"binary": binary})
            with patch("field_audit.scan.scan_evidence", return_value=evidence) as mock:
                out = apply_amount_review(source, "degraded")
                self.assertEqual(out["scan_check"], evidence)
                self.assertEqual(out["auto_value"], None if hold else "-7.04")
                self.assertEqual(out["candidate"], "-7.04")
                self.assertEqual(out["coverage_verified"], not hold)
                self.assertNotIn("scan_check", source)
                for extra in (dict(status="未検出", auto_value=None), dict(kind="id")):
                    item = dict(source, **extra)
                    self.assertIs(apply_amount_review(item, "degraded"), item)
                mock.assert_called_once()

    def test_scan_model_identity_and_rotation(self):
        from field_audit.scan import features, load_scan, scan_evidence

        original = np.full((44, 146, 3), 255, np.uint8)
        original[10:34, 22:30] = 0
        original[13:28, 42:55] = 0
        scores = []
        for index in range(4):
            image = np.ascontiguousarray(np.rot90(original, -index))
            h, w = image.shape[:2]
            m, _, _ = prepare(image, index * 90)
            field = dict(box=[0, 0, w, h], rotation=index * 90, image=m)
            check = scan_evidence(image, field)
            self.assertIsNotNone(check["score"])
            self.assertEqual(check["model"], digest(MODEL / "scan.json"))
            scores.append(check["score"])
            with self.assertRaises(ValueError):
                scan_evidence(255 - image, field)
        self.assertEqual(len(set(scores)), 1)
        self.assertIsNone(features(np.full((20, 60), 255, np.uint8)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "changed.json"
            meta = json.loads((MODEL / "scan.json").read_text(encoding="utf8"))
            meta["threshold"] *= 0.5
            path.write_text(json.dumps(meta), encoding="utf8")
            with self.assertRaises(ValueError):
                load_scan(path)


class TestSymbolGuard(unittest.TestCase):
    def test_declared_alphabet_cannot_force_text_or_resolve_by_recheck(self):
        img, spec, result = fixture()
        spec["fields"][0]["allowed_chars"] = "0123456789"
        result["lines"][0]["text"] = "I"
        primary = Reader()
        primary.verifier = Reader()
        primary.verifier.sha256 = "other"
        field = process_page(img, spec, result, primary, Policy())["fields"][0]
        self.assertIsNone(field["auto_value"])
        self.assertIn("unexpected_character", field["reasons"])
        self.assertEqual(field["source_text"], "I")
        self.assertEqual(field["candidate"], "1")
        self.assertNotIn("verification", field)
        for invalid in ("", " ", 12, ["1"]):
            spec["fields"][0]["allowed_chars"] = invalid
            with self.assertRaises(ValueError):
                validate(dict(documents=[dict(id="d", pages=[spec])]))

    def test_guard_tightens_on_an_override_only(self):
        img, spec, result = fixture()
        raw = observe(img, spec, result, Reader())[0][0]
        ev = dict(score=0.55, threshold=0.85)
        matching = decide(dict(raw, shape_check=ev), Policy())
        self.assertEqual(matching["auto_value"], "1")
        changed = decide(
            dict(raw, source_text="7", readings=raw["readings"] * 2, shape_check=ev),
            Policy(),
        )
        self.assertIsNone(changed["auto_value"])
        self.assertIn("shape_disagreement", changed["reasons"])
        self.assertEqual(changed["status"], "要確認")
        self.assertEqual(changed["display"], "1")
        self.assertEqual(changed["shape_check"]["applied_threshold"], 0.5)
        self.assertEqual(changed["candidate"], "1")
        self.assertEqual(ev, dict(score=0.55, threshold=0.85))

    def test_shape_veto_has_no_text_or_count_authority(self):
        img, spec, result = fixture()
        reader = Reader()
        observations, _ = observe(img, spec, result, reader)
        original = decide(observations[0], Policy())
        self.assertEqual(original["status"], "確定")
        for score, held in ((0.1, False), (0.5, True), (0.98, True)):
            checked = decide(
                dict(observations[0], shape_check=dict(score=score, threshold=0.5)),
                Policy(),
            )
            self.assertEqual(checked["candidate"], original["candidate"])
            self.assertEqual(checked["count_range"], original["count_range"])
            self.assertEqual(checked["auto_value"] is None, held)
            self.assertEqual("unfamiliar_glyph" in checked["reasons"], held)
        with self.assertRaises(ValueError):
            decide(
                dict(observations[0], shape_check=dict(score=float("nan"), threshold=0.5)),
                Policy(),
            )
        missing = decide(
            dict(
                observations[0],
                source_text="",
                shape_check=dict(score=0.99, threshold=0.5),
            ),
            Policy(),
        )
        self.assertEqual(missing["status"], "未検出")
        self.assertIsNone(missing["auto_value"])

    def test_veto_precedes_geometry_resolution(self):
        class Guard:
            def run(self, jobs):
                return [dict(score=0.99, threshold=0.5) for _ in jobs]

        img, spec, result = fixture()
        result["lines"].append(line(90, "1", src="tab"))
        main = Reader()
        main.verifier = Reader()
        main.verifier.sha256 = "tester"
        main.shape_guard = Guard()
        page = process_page(img, spec, result, main, Policy())
        self.assertFalse(page["complete"])
        f = page["fields"][1]
        self.assertIn("unfamiliar_glyph", f["reasons"])
        self.assertIsNone(f["auto_value"])
        self.assertNotIn("verification", f)
        self.assertEqual(page["fields"][3]["status"], "確認済み空欄")

    def test_training_and_evaluation_symbols_disjoint(self):
        from field_audit.corpus import NOVEL
        from field_audit.marks import DEV_MARKS, TRAIN_MARKS, UNSEEN
        from field_audit.synth import OOV

        values = (CHARS, TRAIN_MARKS, DEV_MARKS, NOVEL, UNSEEN)
        self.assertEqual(len(set("".join(values))), sum(len(s) for s in values))
        self.assertFalse(set(OOV) & set(UNSEEN + NOVEL + DEV_MARKS))

    def test_pinned_shape_detector(self):
        from field_audit.shape_guard import ShapeGuard

        guard = ShapeGuard()
        config = guard.net.get_session_options()
        self.assertEqual(config.get_session_config_entry("session.intra_op.allow_spinning"), "0")
        stripe = np.zeros((30, 90), np.uint8)
        stripe[6:24, 18:31] = 255
        results = guard.run([(stripe, [0, 0, 90, 30], 0, False), (stripe, [0, 0, 30, 90], 90, True)])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["score"], results[1]["score"])
        self.assertNotEqual(results[0]["group"], results[1]["group"])
        self.assertEqual(results[1]["model"], guard.sha256)
        self.assertTrue(0 <= results[0]["score"] <= 1)
        with self.assertRaises(ValueError):
            FieldReader(MODEL / "verify.onnx", recheck=True)


class TestInputs(unittest.TestCase):
    def test_two_page_input(self):
        from importlib.util import find_spec

        from PIL import Image

        for fmt in ("PDF", "TIFF"):
            if fmt == "PDF" and find_spec("pypdfium2") is None:
                continue
            b = io.BytesIO()
            im = Image.new("RGB", (160, 80), "red")
            im.save(
                b,
                fmt,
                save_all=True,
                append_images=[Image.new("RGB", (160, 80), "blue")],
                resolution=72,
            )
            with source_pages(b.getvalue(), 72) as (n, render):
                self.assertEqual(n, 2)
                self.assertGreater(render(1)[20, 20, 2], 240)
                self.assertGreater(render(2)[20, 20, 0], 240)

    def test_input_failure_and_missing_result(self):
        class EmptyEngine:
            profile = "commercial_int8"

            def run(self, images):
                return {}

        img, spec, _ = fixture()
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.png").write_bytes(cv2.imencode(".png", img)[1].tobytes())
            docs = [
                dict(id="a", file="a.png", pages=[spec]),
                dict(id="b", file="missing.png", pages=[spec]),
                dict(id="c", file="a.png", pages=[spec], sha256="wrong"),
            ]
            validate(dict(documents=docs))
            output = run_documents(docs, root, EmptyEngine(), Reader(), Policy(), dpi=72, batch=8)
            report = reconcile_intake(dict(documents=docs), output)
            self.assertEqual(report["statuses"], {"処理失敗": 12})
            self.assertTrue(all(r["match_values"] is None for r in output))
            self.assertIn("source_hash_mismatch", output[-1]["reasons"])

    def test_engine_attestation(self):
        profile = "commercial_int8"
        record = dict(
            profile=profile,
            lines=[],
            tables=[],
            models_used=expected_models(profile, True),
        )
        check_engine(record, profile, True)
        record["models_used"]["table"] = "models/t2/t2.onnx"
        with self.assertRaises(ValueError):
            check_engine(record, profile, True)

    def test_pinned_weights(self):
        reader = FieldReader()
        for profile in PROFILES:
            cfg = Risk.load(MODEL / f"risk_{profile}.json").config
            self.assertEqual(reader.sha256, cfg["visual_sha256"])
            self.assertEqual(reader.stroke_sha256, cfg["stroke_sha256"])
            self.assertEqual(reader.phase_sha256, cfg["phase_sha256"])
            self.assertEqual(fingerprint(profile, True), cfg["source"])
            self.assertEqual(optional_heads(profile), cfg["optional_heads"])
        for model, meta in [
            ("field", "train"),
            ("stroke", "stroke"),
            ("phase", "phase"),
            ("grid", "grid"),
        ]:
            data = json.loads((MODEL / (meta + ".json")).read_text(encoding="utf-8"))
            self.assertEqual(data["sha256"], digest(MODEL / (model + ".onnx")))
            self.assertEqual(data["fonts_sha256"], digest(MODEL / "fonts.json"))


if __name__ == "__main__":
    unittest.main()
