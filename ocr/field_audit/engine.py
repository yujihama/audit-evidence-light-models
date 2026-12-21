"""Local CPU adapters. Both produce the same evidence schema for the field ledger."""

import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .image import ROOT
from .provenance import GRID, check_profile


class PythonEngine:
    def __init__(self, profile, table=True, threads=1):
        from page_pool import build

        check_profile(profile)
        self.ocr, _ = build(profile=profile, threads=threads, reroute=False, seal=False)
        self.profile = profile
        self.threads = threads
        self.ocr.capture_evidence = self.ocr.read.capture_evidence = True
        self.tf = None
        if table:
            from table_pipe import TableFinder

            self.tf = TableFinder(
                str(ROOT / GRID), threads=1, th_sep=0.45, q=0.75, th_reg=0.7, min_mean=0.75, lines=True
            )

    def run(self, images):
        from page_pool import build_demo_result, run_ocr_and_tables

        output = {}
        for key, img in images.items():
            try:
                t0 = time.perf_counter()
                opts = dict(do_seal=False, do_table=self.tf is not None)
                args = run_ocr_and_tables(img, self.ocr, tf=self.tf, **opts)
                output[key] = build_demo_result(
                    img, *args, self.ocr, None, self.profile, "fixed", 1, table_model=GRID, **opts
                )
                output[key]["ms"]["ページ全体"] = round((time.perf_counter() - t0) * 1000, 2)
            except Exception as exc:
                output[key] = {"error": f"{type(exc).__name__}: {exc}"}
        return output


class RustEngine:
    def __init__(self, binary, profile, table=True, workers=1, timeout=240):
        check_profile(profile)
        self.binary = Path(binary).resolve(strict=True)
        self.profile = profile
        self.table = table
        self.workers, self.timeout = workers, timeout

    def run(self, images):
        if not images:
            return {}
        with tempfile.TemporaryDirectory(prefix="field-ocr-") as tmp:
            # The input names are opaque IDs, never user-controlled paths or CLI flags.
            jobs = {f"input-{i:05d}.png": key for i, key in enumerate(images)}
            for path, key in jobs.items():
                ok, data = cv2.imencode(".png", images[key], [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise ValueError("Could not encode OCR image")
                (Path(tmp) / path).write_bytes(data.tobytes())
            cmd = [
                str(self.binary),
                "run",
                "--ocr-dir",
                str(ROOT),
                "--profile",
                self.profile,
                "--workers",
                str(self.workers),
                "--field-source",
                "--keyed-json",
                "ocr.json",
            ]
            if self.table:
                cmd.append("--table")
            try:
                run = subprocess.run(
                    cmd + list(jobs),
                    cwd=tmp,
                    env=dict(os.environ, OCR_EVIDENCE="1"),
                    capture_output=True,
                    timeout=self.timeout,
                    check=True,
                )
                if self.table and b"table_compiled=true" not in run.stdout:
                    raise RuntimeError("ocr-rs needs the table feature")
                responses = json.loads((Path(tmp) / "ocr.json").read_text(encoding="utf-8"))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                if len(images) > 1:
                    # Isolate a broken input without treating the whole batch as missing.
                    return {key: self.run({key: im})[key] for key, im in images.items()}
                return {
                    key: {
                        "error": "timeout"
                        if isinstance(exc, subprocess.TimeoutExpired)
                        else exc.stderr.decode("utf-8", "replace")[-800:]
                    }
                    for key in images
                }
            by_path = defaultdict(list)
            for path, result in responses:
                if path not in jobs:
                    raise ValueError("Unexpected OCR result ID")
                by_path[path].append(result)
            return {
                key: by_path[path][0]
                if len(by_path[path]) == 1
                else {"error": "duplicate_result" if by_path[path] else "missing_result"}
                for path, key in jobs.items()
            }


@contextmanager
def source_pages(raw, dpi):
    """Read the page count before rendering and never drop a render failure."""
    if raw[:5] == b"%PDF-":
        import pypdfium2 as pdfium
        from page_pool import effective_pdf_dpi

        with pdfium.PdfDocument(raw) as pdf:

            def render(n):
                page = pdf[n - 1]
                try:
                    eff = effective_pdf_dpi(*page.get_size(), dpi)
                    bitmap = page.render(scale=eff / 72.0)
                    try:
                        return bitmap.to_numpy()[:, :, :3].copy()
                    finally:
                        bitmap.close()
                finally:
                    page.close()

            yield len(pdf), render
    else:
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unreadable input image")
        if raw[:4] in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"):
            # A decoder without multi-page support must never silently read only page one.
            if not hasattr(cv2, "imdecodemulti"):
                raise ValueError("TIFF requires a multi-page decoder")
            ok, frames = cv2.imdecodemulti(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if not ok:
                raise ValueError("Unreadable TIFF")
            yield len(frames), lambda n: frames[n - 1]
            return
        if raw.startswith((b"GIF", b"RIFF")) or (
            raw.startswith(b"\x89PNG") and b"acTL" in raw[: raw.find(b"IDAT")]
        ):
            raise ValueError("Use single-frame PNG/JPEG, TIFF or PDF")
        yield 1, lambda _: image
