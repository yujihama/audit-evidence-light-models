"""Build the review or automatic replacement demo PDF with image objects only, without a text layer.

The first two pages are development cases. The last is a registered PNG placed
sideways in an unregistered document. No transcript, field metadata or evaluation
set is needed. --auto prepends the same PNG upright for comparison. At 216 dpi the PDF page grid is 3 source pixels per point.
"""

import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image
from pypdf import PdfReader
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

OCR = Path(__file__).resolve().parents[1] / "ocr"


def make_pdf(auto=False):
    buf = BytesIO()
    pdf = Canvas(buf, pageCompression=1, invariant=1)
    pdf.setTitle("OCR review samples")
    pdf.setCreator("Audit OCR demo")
    pages = [
        (OCR / "demo_samples/申請書・誤読.png", False),
        (OCR / "demo_samples/申請書・見落とし.png", False),
        (OCR / "examples/field_audit/tune-0000-fax.png", True),
    ]
    if auto:
        pages.insert(0, (pages[-1][0], False))
    for source, clockwise in pages:
        # Use integral coordinates for both the page and the PDF image box.
        # A fractional translation can trigger an extra pixel of interpolation
        # in PDFium at 216 dpi. Add only a white outer margin, never resample.
        with Image.open(source) as original:
            w, h = original.size
            width, height = (w + 2) // 3, (h + 2) // 3
            canvas = Image.new(original.mode, (3 * width, 3 * height), "white")
            canvas.paste(original)
            assert canvas.crop((0, 0, w, h)).tobytes() == original.tobytes()
        image = ImageReader(canvas)
        pdf.setPageSize((height, width) if clockwise else (width, height))
        if clockwise:
            pdf.translate(0, width)
            pdf.rotate(-90)
        pdf.drawImage(image, 0, 0, width=width, height=height)
        pdf.showPage()
    pdf.save()
    doc = PdfReader(BytesIO(buf.getvalue()))
    assert len(doc.pages) == len(pages)
    for page in doc.pages:
        assert not page.extract_text().strip()
        assert len(page.images) == 1
        image = page.images[0].indirect_reference.get_object()
        assert (
            "/FlateDecode" in image["/Filter"] and "/DCTDecode" not in image["/Filter"]
        )
    return buf.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument(
        "--auto",
        action="store_true",
        help="Include an upright, automatically corrected page",
    )
    opts = cli.parse_args()
    path = opts.file
    data = make_pdf(opts.auto)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(data)
    print(path, len(data))
