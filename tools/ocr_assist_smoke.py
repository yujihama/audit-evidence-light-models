"""Exercise a running local Python demo including HTTP, pool, EXIF and PDF raster paths.

Run after starting ocr/demo_app.py with the standard model set and table support enabled.
The default test only uses in-memory samples. --inventory instead tests a private
loopback server with a temporary local manifest, without touching the active demo.
"""

import argparse
from http.client import HTTPConnection
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OCR = Path(__file__).resolve().parents[1] / "ocr"


def request(port, path, body=None, expect=200):
    with_data = body is not None
    headers = {}
    if isinstance(body, dict):
        body = json.dumps(body, ensure_ascii=False).encode()
        headers["Content-Type"] = "application/json"
    conn = HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("POST" if with_data else "GET", path, body, headers)
        response = conn.getresponse()
        data = response.read()
        assert response.status == expect, (path, response.status, data[:150])
        if response.getheader("Content-Type", "").startswith("application/json"):
            return json.loads(data)
        return data
    finally:
        conn.close()


def image(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def fixture(raw):
    with Image.open(io.BytesIO(raw)) as img:
        paper = img.convert("RGB")
        data = io.BytesIO()
        paper.save(
            data,
            format="PDF",
            resolution=216.0,
            save_all=True,
            quality=96,
            append_images=[
                paper.transpose(Image.Transpose.ROTATE_270),
                paper.transpose(Image.Transpose.ROTATE_180),
            ],
        )
        tagged = paper.transpose(Image.Transpose.ROTATE_90)
        orientation = tagged.getexif()
        orientation[274] = 6
        jpeg = io.BytesIO()
        tagged.save(jpeg, "JPEG", quality=91, exif=orientation)
    return data.getvalue(), jpeg.getvalue()


def baseline(result):
    assert "error" not in result, result.get("error")
    return {
        k: result[k]
        for k in (
            "w",
            "h",
            "profile",
            "side",
            "up",
            "lines",
            "tables",
            "icons",
            "seals",
        )
    }


def verified_text(result, enabled=True):
    a = result["assist"]
    assert a["auto_enabled"] is enabled and not a["coverage_verified"]
    assert a["auto_policy"] == "print-consensus-4"
    tc = a["triage_counts"]
    assert sum(tc.values()) == len(a["items"])
    assert tc["adopted"] == a["auto_applied"]
    source = [o["text"] for o in result["lines"]]
    edits = [i for i in a["items"] if i["auto_value"] is not None]
    assert len(edits) == a["auto_applied"] and (enabled or not edits)
    assert a["needs_review"] == sum(i["needs_review"] for i in a["items"])
    taken = set()
    replacements = {}
    removed = set()
    additions = []
    for i in edits:
        v = i["verification"]
        act = v.get("auto_action")
        assert act in (
            "single_replace",
            "fragment_replace",
            "spanning_split",
            "missing_add",
        ), act
        assert i["triage"] == "adopted"
        assert (
            not i["partial"]
            and i["safe"]
            and not i["needs_review"]
            and not (set(i["candidate"]) & set("□■?\ufffd〓"))
            and not i["duplicate_ids"]
            and not i["alternatives"]
            and not i.get("conflict")
            and not i.get("detached_mark")
        )
        assert i["candidate"] == i["auto_value"]
        assert v["passed"] and v["char_count"] == len(i["candidate"])
        if act == "missing_add":
            assert i["action"] == "add" and not i["line_ids"] and not i["source"]
            additions.append(i["auto_value"])
        else:
            ids = i["line_ids"]
            assert i["action"] == "replace" and ids
            assert "".join(source[j] for j in ids) == i["source"]
            for j in ids:
                assert j not in taken
                taken.add(j)
            if act == "single_replace":
                assert len(ids) == 1
            elif act == "fragment_replace":
                assert len(ids) >= 2
            elif act == "spanning_split":
                assert len(ids) == 1 and i.get("pieces") and i.get("auto_pieces")
            removed.update(ids)
            replacements[min(ids)] = i["auto_value"]
        if v["rule"] == "missing_character":
            if v.get("binary"):
                assert 2 <= v["column_support"] <= v["column_seen"]
                assert 3 * v["column_support"] >= 2 * v["column_seen"]
            elif v.get("column_seen", 0) >= 2:
                assert 3 * v["column_support"] >= 2 * v["column_seen"]
    rows = []
    for idx, line_text in enumerate(source):
        if idx in replacements:
            rows.append(replacements[idx])
        if idx not in removed:
            rows.append(line_text)
    rows.extend(additions)
    assert "\n".join(rows) == a["text"]
    return {i["source"] if i["source"] else f"+{i['id']}": i["auto_value"] for i in edits}


def exercise(port, engine="python"):
    def req(*args):
        return request(port, *args)

    info = req("/info")
    assert (
        info["assist_default"] and info["engine"] == engine and info["table_available"]
    )
    assert len(info["profiles"]) == 4 and info["auto_apply_default"]
    assert b'href="/fields"' in req("/") and b'id="pipeline"' in req("/") and b"/rel/query" in req("/rel")
    for path in ("/fields", "/demo.js", "/demo.css", "/demo_output.mjs"):
        assert len(req(path)) > 500
    names = req("/samples")
    samples = OCR / "examples" / "field_distill"
    fax = (OCR / "examples" / "field_audit" / "tune-0000-fax.png").read_bytes()
    assert req("/sample/" + str(names.index("tune-0000-fax.png"))) == fax
    doc = req("/doc/open?name=test.jpeg", fax)["doc_id"]
    for profile in info["profiles"]:
        path = "/run?profile=" + profile + "&seal=1&table=1"
        on = req(path + "&doc=" + doc + "&page=0", b"")
        off = req(path + "&assist=0", fax)
        assert on["profile"] == profile and "assist" not in off
        assert baseline(off) == baseline(on)
        a = on["assist"]
        assert a["matched_fields"] == a["expected"] == 36 and a["state"] == "done"
        edits = verified_text(on)
        if profile == "commercial_int8" and engine == "python":
            assert edits.get("2033.0927") == "2033.09.27"
            assert edits.get("Y-1524600") == "VY-1524600"
            assert edits.get("-6,281.436.25") == "-6,281,436.25"
        legacy = req(path + "&auto_apply=0", fax)
        assert baseline(legacy) == baseline(on)
        assert not verified_text(legacy, False)
        assert legacy["assist"]["needs_review"] == a["needs_review"] + len(edits)
        print("profile", profile, len(on["lines"]), a["counts"], "edits", edits)
    for query in ("auto_apply=", "auto_apply=1&auto_apply=0", "auto_apply=unknown"):
        assert not verified_text(req("/run?" + query, fax), False)
    # These development fixtures are unregistered and never used to score the model.
    # Ask for their bytes through the same sample list and submit without any boxes.
    for name, expected, action in [
        ("申請書・誤読.png", "2021-06-24", "replace"),
        ("申請書・見落とし.png", "2026.08.18", "add"),
    ]:
        src = req("/sample/" + str(names.index(name)))
        assert src == (OCR / "demo_samples" / name).read_bytes()
        preview = req("/run?profile=commercial_int8&seal=1&table=0", src)
        a = preview["assist"]
        verified_text(preview)
        assert a["inventory"] == "automatic" and a["state"] == "done"
        targets = [
            o for o in a["items"] if o["kind"] == "date" and o["candidate"] == expected
        ]
        assert targets, (
            name,
            [(o["source"], o["candidate"]) for o in a["items"] if o["kind"] == "date"],
        )
        item = targets[0]
        print(name, item["status"], item["source"], item["candidate"], item["action"])
        if engine == "python":
            assert item["action"] == action
            if action == "add":
                assert not item["needs_review"] and item["auto_value"] == expected
                assert item["triage"] == "adopted"
            else:
                assert item["needs_review"] and item["auto_value"] is None
                assert item["triage"] == "rejected"
    # A byte change to an otherwise identical PNG cannot select the registered inventory.
    similar = req("/doc/open?name=tune-0000-fax.png", fax + b" ")["doc_id"]
    alt = req("/run?doc=" + similar + "&page=0&seal=0", b"")
    assert (
        alt["assist"]["inventory"] == "automatic"
        and not alt["assist"]["coverage_verified"]
    )
    # Existing real sample paths and CSV.
    for sample, key, settings in [
        ("05_seals.jpg", "seals", "seal=1&table=0"),
        ("01_print.jpg", "tables", "seal=0&table=1"),
    ]:
        src = (OCR / "demo_samples" / sample).read_bytes()
        if sample in names:
            assert src == req("/sample/" + str(names.index(sample)))
        enabled = req("/run?" + settings, src)
        assert baseline(enabled) == baseline(req("/run?" + settings + "&assist=0", src))
        assert enabled[key] and enabled["assist"]["state"] == "done"
        if key == "tables":
            assert enabled[key][0]["csv"]
        print(sample, key, len(enabled[key]), enabled["assist"]["skipped"])
    raw = (samples / "print.png").read_bytes()
    receipt = req("/doc/open?name=print.png", raw)["doc_id"]
    assert req("/fields/doc/" + receipt)["name"] == "print.png"
    assert req("/doc/page/" + receipt + "/0") == raw
    spec = next(
        d
        for d in json.loads((samples / "manifest.json").read_bytes())["documents"]
        if d["id"] == "print"
    )["pages"][0]
    query = dict(doc=receipt, page=0, definition=spec)
    assert req("/fields/read", query)["page"]["fields"][1]["candidate"] == "2026/10/31"
    for q, code in [
        (dict(page=True), 400),
        (dict(definition=dict(spec, width=998)), 400),
        (dict(definition=dict(spec, fields=[spec["fields"][0]] * 2)), 400),
        (dict(doc="not-here"), 404),
        (dict(compare="false"), 400),
        (dict(extra="X" * 300000), 413),
    ]:
        assert req("/fields/read", dict(query, **q), code)["error"]
    assert req("/fields/example/truth", b"", 400)["error"]
    print("manual checks OK")
    pdf, exif = fixture(raw)
    pdfdoc = req("/doc/open?name=three.pdf", pdf)
    assert pdfdoc["pages"] == 3
    tagged = req("/doc/open?name=exif.jpg", exif)
    previews = []
    jobs = [dict(doc=pdfdoc["doc_id"], page=i) for i in range(3)] + [
        dict(doc=doc, page=0),
        dict(doc=tagged["doc_id"], page=0),
    ]
    for i, job in enumerate(jobs):
        path = job["doc"] + "/" + str(job["page"])
        png = req("/doc/page/" + path)
        assert png.startswith(b"\x89PNG")
        preview = image(png)
        previews.append(preview)
        np.testing.assert_array_equal(preview, image(req("/fields/page/" + path)))
    np.testing.assert_array_equal(previews[-1], image(exif))
    # Never let a review setting change the EXIF grid or base transcript.
    for raw_jpeg in [exif, (OCR / "demo_samples/05_seals.jpg").read_bytes()]:
        tagged_on = req("/run?profile=commercial_int8&assist=1", raw_jpeg)
        tagged_off = req("/run?profile=commercial_int8&assist=0", raw_jpeg)
        assert baseline(tagged_on) == baseline(tagged_off)
        assert (tagged_on["h"], tagged_on["w"]) == image(raw_jpeg).shape[:2]
    assert previews[-1].shape == image(raw).shape
    assert baseline(req("/run?seal=0", pdf)) == baseline(
        req("/run?seal=0&doc=" + pdfdoc["doc_id"] + "&page=0", b"")
    )
    paired = {}
    for workers, enabled, apply in [
        (w, e, a)
        for w in (2, 1)
        for e, a in ((True, True), (True, False), (False, False))
    ]:
        args = dict(
            jobs=jobs, workers=workers, seal=True, table=True, profile="commercial_int8"
        )
        if not enabled:
            args["assist"] = False
        elif not apply:
            args["auto_apply"] = False
        messages = [json.loads(s) for s in req("/batch", args).splitlines() if s]
        assert messages[0]["workers"] == workers and messages[0]["status"] == "ready"
        assert sorted(o["k"] for o in messages[1:]) == list(range(len(jobs)))
        for entry in messages[1:]:
            r, i = entry["r"], entry["k"]
            assert r["workers"] == workers
            assert "error" not in r and (r["h"], r["w"]) == previews[i].shape[:2]
            assert ("assist" in r) == enabled
            if enabled:
                a = r["assist"]
                assert a["state"] == "done", a["errors"]
                assert a["expected"] == (36 if i == 3 else 0)
                assert a["rotation"] == [0, 90, 180, 0, 0][i]
                assert a["threads"] == (
                    1
                    if workers == 2 or engine == "rust"
                    else info.get("det_threads", min(4, info["physical_cores"]))
                )
                verified_text(r, apply)
                if not apply:
                    assert paired[workers, i] == baseline(r)
                    assert paired["items", workers, i] == [
                        (o["box"], o["candidate"], o["status"]) for o in a["items"]
                    ]
                else:
                    paired["text", workers, i] = a["text"]
                paired[workers, i] = baseline(r)
                paired["items", workers, i] = [
                    (o["box"], o["candidate"], o["status"]) for o in a["items"]
                ]
            else:
                assert paired[workers, i] == baseline(r)
        print("batch", workers, enabled, apply, len(jobs))
    for i in range(len(jobs)):
        assert paired["items", 1, i] == paired["items", 2, i], ("worker variation", i)
        assert paired["text", 1, i] == paired["text", 2, i]
    exercise_review_pdf(port, engine)
    exercise_review_pdf(port, engine, extra=True)
    print("HTTP smoke OK")


def exercise_review_pdf(port, engine="python", extra=False):
    """Check the actual sample handout, including screen pixels, rotation and review actions."""
    path = (
        OCR.parent
        / "output/pdf"
        / ("ocr-autofill-samples.pdf" if extra else "ocr-review-samples.pdf")
    )
    if path.exists():
        pdf_bytes = path.read_bytes()
    else:
        from ocr_assist_pdf import make_pdf

        pdf_bytes = make_pdf(extra)
    doc = request(port, "/doc/open?name=" + path.name, pdf_bytes)
    assert doc["pages"] == 3 + int(extra)
    cases = [
        ("demo_samples/申請書・誤読.png", 0, "2021-06-24", "replace"),
        ("demo_samples/申請書・見落とし.png", 0, "2026.08.18", "add"),
        ("examples/field_audit/tune-0000-fax.png", 90, "2033.09.27", "replace"),
    ]
    if extra:
        cases.insert(
            0, ("examples/field_audit/tune-0000-fax.png", 0, "2033.09.27", "replace")
        )
    jobs = [dict(doc=doc["doc_id"], page=i) for i in range(len(cases))]
    payload = dict(
        jobs=jobs, workers=2, seal=True, table=False, profile="commercial_int8"
    )
    stream = [
        json.loads(row) for row in request(port, "/batch", payload).splitlines() if row
    ]
    assert stream[0]["status"] == "ready"
    assert sorted(row["k"] for row in stream[1:]) == list(range(len(cases)))
    for row in stream[1:]:
        i, result = row["k"], row["r"]
        name, rotation, date, action = cases[i]
        preview = image(request(port, f"/doc/page/{doc['doc_id']}/{i}"))
        assert (result["h"], result["w"]) == preview.shape[:2]
        upright = np.rot90(preview, k=rotation // 90)
        src = image((OCR / name).read_bytes())
        h, w = src.shape[:2]
        # Match every source pixel, including faint strokes, with at most 2px white padding.
        assert upright.shape[:2] == (h + (-h) % 3, w + (-w) % 3)
        np.testing.assert_array_equal(upright[:h, :w], src)
        assert (upright[h:] == 255).all() and (upright[:, w:] == 255).all()
        a = result["assist"]
        assert a["inventory"] == "automatic" and a["state"] == "done"
        assert a["rotation"] == rotation and not a["coverage_verified"]
        matches = [
            o for o in a["items"] if o["kind"] == "date" and o["candidate"] == date
        ]
        assert len(matches) == 1, (name, matches)
        item = matches[0]
        edits = verified_text(result)
        if engine == "rust" and extra and i == 0 and item["source"] == date:
            # The Rust detector can already return the complete date for the upright PDF.
            assert item["action"] is None and item["status"] == "一致"
            assert item["auto_value"] is None and not item["needs_review"]
            assert result["lines"][item["line_ids"][0]]["text"] == date
            assert date not in edits and date in a["text"].splitlines()
            print("Review PDF", i + 1, rotation, "pixels OK", date, "already correct")
            continue
        if engine == "python" and (action == "add" or name.endswith("tune-0000-fax.png")):
            assert item["auto_value"] == date and not item["needs_review"], item
            assert item["triage"] == "adopted"
        elif engine == "python":
            assert item["needs_review"] and item["auto_value"] is None
            assert item["triage"] == "rejected"
        assert item["action"] == action, (name, item)
        assert bool(item["source"]) == (action == "replace")
        print("Review PDF", i + 1, rotation, "pixels OK", date, action, edits)


def exercise_inventory():
    """Check original PDF identification and a blank page with no detected text."""
    from hashlib import sha256
    from http.server import ThreadingHTTPServer
    import os
    import sys
    import tempfile
    import threading
    from unittest.mock import patch

    sheet = Image.new("RGB", (1260, 600), "white")
    with Image.open(OCR / "examples/field_audit/tune-0000-fax.png") as im:
        sheet.paste(im, (0, 0))
    buf = io.BytesIO()
    sheet.save(
        buf,
        "PDF",
        resolution=216.0,
        quality=97,
        save_all=True,
        append_images=[
            sheet.transpose(Image.Transpose.ROTATE_270),
            Image.new("RGB", sheet.size, "white"),
        ],
    )
    pdf = buf.getvalue()
    # Register only pages 2 and 3 against the digest of the PDF, independent of OCR.
    # Page 2 has a clockwise rotation; box [660,271,920,326] maps onto the original raster.
    date = [274, 660, 329, 920]
    pages = [
        dict(
            number=2,
            width=600,
            height=1260,
            rotation=90,
            fields=[dict(id="tx", kind="date", box=date)],
        ),
        dict(
            number=3,
            width=1260,
            height=600,
            rotation=0,
            fields=[
                dict(id="left", kind="id", row=1, box=[50, 50, 260, 104]),
                dict(id="right", kind="amount", row=1, box=[275, 50, 504, 104]),
            ],
            expected_rows=[dict(id=1, fields=["left", "right", "unmapped"])],
        ),
    ]
    manifest = dict(documents=[dict(sha256=sha256(pdf).hexdigest(), pages=pages)])

    def check(results):
        unknown, rotated, blank = results
        assert unknown["assist"]["inventory"] == "automatic"
        assert not unknown["assist"]["expected"]
        a = rotated["assist"]
        assert a["inventory"] == "matched" and a["expected"] == a["matched_fields"] == 1
        verified_text(rotated)
        item = next(o for o in a["items"] if o["field_id"] == "tx")
        assert item["box"] == date and a["rotation"] == 90
        assert item["candidate"] == "2033.09.27", item
        b = blank["assist"]
        assert not blank["lines"] and b["matched_fields"] == b["expected"] == 2
        assert b["missing_definitions"] == [dict(row=1, field="unmapped")]
        assert b["state"] == "partial" and b["errors"]
        assert not verified_text(blank) and b["text"] == ""
        assert b["triage_counts"]["adopted"] == 0
        assert not b["coverage_verified"] and b["needs_review"] == 2
        for o in b["items"]:
            assert (
                o["status"] == "空欄の可能性" and not o["candidate"] and not o["action"]
            )

    old = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="ocr-test-inventory-") as folder:
        source = Path(folder) / "inventory.json"
        source.write_text(json.dumps(manifest), encoding="utf8")
        sys.path.insert(0, str(OCR))
        with (
            patch.dict(os.environ, OCR_ASSIST_MANIFEST=str(source), OCR_RUST_URL=""),
            patch.object(sys, "argv", ["demo_app.py", "8765", "commercial_int8", "1"]),
        ):
            import demo_app as demo

            with ThreadingHTTPServer(("127.0.0.1", 0), demo.H) as server:
                bg = threading.Thread(target=server.serve_forever, daemon=True)
                bg.start()
                port = server.server_port
                try:
                    doc = request(port, "/doc/open?name=voucher.pdf", pdf)["doc_id"]
                    jobs = [dict(doc=doc, page=i) for i in range(3)]
                    one = [
                        request(port, f"/run?doc={doc}&page={i}&seal=0", b"")
                        for i in range(3)
                    ]
                    check(one)
                    messages = [
                        json.loads(row)
                        for row in request(
                            port,
                            "/batch",
                            dict(
                                jobs=jobs,
                                workers=2,
                                table=False,
                                seal=False,
                                profile="commercial_int8",
                            ),
                        ).splitlines()
                    ]
                    assert messages[0]["workers"] == 2
                    many = [
                        row["r"] for row in sorted(messages[1:], key=lambda m: m["k"])
                    ]
                    check(many)
                    assert [baseline(r) for r in one] == [baseline(r) for r in many]
                    other = request(port, "/doc/open?name=voucher.pdf", pdf + b"\n")[
                        "doc_id"
                    ]
                    assert (
                        request(port, f"/run?doc={other}&page=1", b"")["assist"][
                            "inventory"
                        ]
                        == "automatic"
                    )
                finally:
                    server.shutdown()
                    bg.join()
                    demo.PP.close()
                    os.chdir(old)
    print(
        "Verified original PDF, page-specific rotation, zero lines, missing definition and 2 workers"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--inventory",
        action="store_true",
        help="test a temporary PDF inventory in isolation",
    )
    parser.add_argument(
        "--rust",
        action="store_true",
        help="test a running demo configured for a local Rust OCR server with seal and table support",
    )
    args = parser.parse_args()
    if args.inventory:
        exercise_inventory()
    else:
        exercise(args.port, "rust" if args.rust else "python")
