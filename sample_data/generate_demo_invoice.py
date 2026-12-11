"""Generate synthetic supplier invoices (digital PDF and scanned PNG) for local demonstrations."""

from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent

INVOICE_LINES = [
    "SUPPLIER: Demo Electronics Supplier",
    "INVOICE NUMBER: DEMO-2026-101",
    "INVOICE DATE: 2026-12-10",
    "CURRENCY: INR",
    "",
    "LINE ITEMS:",
    "1. SKU: FAN-001 | Ceiling Fan | Qty: 5 | Unit Price: 2350.00 | GST 18%: 2115.00 | Line Total: 13865.00",
    "2. SKU: MIX-002 | Mixer Grinder | Qty: 3 | Unit Price: 3100.00 | GST 18%: 1674.00 | Line Total: 10974.00",
    "3. SKU: TV-003  | LED Television 32 inch | Qty: 2 | Unit Price: 12400.00 | GST 18%: 4464.00 | Line Total: 29264.00",
    "",
    "SUBTOTAL: 45850.00",
    "TAX TOTAL (GST 18%): 8253.00",
    "GRAND TOTAL: 54103.00",
]


def generate_demo_files():
    pdf_path = OUT_DIR / "demo_supplier_invoice.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(fitz.Rect(40, 40, 572, 740), "\n".join(INVOICE_LINES), fontsize=12)
    doc.save(pdf_path)
    doc.close()

    png_path = OUT_DIR / "demo_scanned_invoice.png"
    image = Image.new("RGB", (1600, 950), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24)
    y = 50
    for line in INVOICE_LINES:
        draw.text((50, y), line, fill="black", font=font)
        y += 55
    image.save(png_path, format="PNG")
    image.close()
    print(f"Generated {pdf_path} and {png_path}")


if __name__ == "__main__":
    generate_demo_files()
