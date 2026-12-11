import csv
import io
from sqlalchemy.orm import Session
from .models import Product, Invoice, InvoiceItem, AuditLog

REQUIRED = {"invoice_no", "supplier", "invoice_date", "sku", "product_name", "quantity", "unit_price"}

def invoice_reader_agent(file_bytes: bytes):
    """Extract structured line items from a UTF-8 CSV invoice."""
    try:
        reader = csv.DictReader(io.StringIO(file_bytes.decode("utf-8-sig")))
    except UnicodeDecodeError as exc:
        raise ValueError("This MVP accepts UTF-8 CSV invoices. OCR for PDF/image is a planned upgrade.") from exc
    if not reader.fieldnames or not REQUIRED.issubset(set(reader.fieldnames)):
        missing = sorted(REQUIRED - set(reader.fieldnames or []))
        raise ValueError(f"Missing CSV columns: {', '.join(missing)}")
    rows = list(reader)
    if not rows:
        raise ValueError("Invoice contains no line items.")
    return rows

def validation_agent(db: Session, rows):
    issues, matched, total = [], [], 0.0
    if not rows:
        issues.append({"row": 1, "message": "Invoice contains no line items."})
        return {
            "invoice_no": "",
            "supplier": "",
            "invoice_date": "",
            "total": 0.0,
            "issues": issues,
            "matched": matched,
            "rows": rows,
        }

    first = rows[0]
    invoice_no = (first.get("invoice_no") or "").strip()
    supplier = (first.get("supplier") or "").strip()
    invoice_date = (first.get("invoice_date") or "").strip()
    header = (invoice_no, supplier, invoice_date)

    if not invoice_no:
        issues.append({"row": 1, "message": "Invoice number is missing."})
    if not supplier:
        issues.append({"row": 1, "message": "Supplier name is missing."})
    if db.query(Invoice).filter(Invoice.invoice_no == invoice_no).first():
        issues.append({"row": 1, "message": f"Duplicate invoice number: {invoice_no}"})

    for line, row in enumerate(rows, start=2):
        row_header = ((row.get("invoice_no") or "").strip(),
                      (row.get("supplier") or "").strip(),
                      (row.get("invoice_date") or "").strip())
        if row_header != header:
            issues.append({"row": line, "message": "Invoice header differs between rows."})
        sku = (row.get("sku") or "").strip()
        product = db.query(Product).filter(Product.sku == sku).first()
        if product is None:
            issues.append({"row": line, "message": f"Unknown SKU '{sku}'."})
        try:
            qty = int(row.get("quantity", ""))
            price = float(row.get("unit_price", ""))
            if qty <= 0 or price < 0:
                raise ValueError()
        except (TypeError, ValueError):
            issues.append({"row": line, "message": "Quantity must be positive whole number; price must be non-negative."})
            continue
        total += qty * price
        matched.append((row, product, qty, price))

    return {"invoice_no": invoice_no, "supplier": supplier, "invoice_date": invoice_date,
            "total": round(total, 2), "issues": issues, "matched": matched, "rows": rows}

def execute_approved_invoice(db: Session, data):
    """Execute only after approval; invoice and stock changes commit together."""
    invoice = Invoice(invoice_no=data["invoice_no"], supplier=data["supplier"],
                      invoice_date=data["invoice_date"], status="APPROVED")
    db.add(invoice)
    db.flush()
    changes = []
    for row, product, qty, price in data["matched"]:
        previous_qty = product.stock_quantity
        product.stock_quantity += qty
        product.unit_price = price
        changes.append(f"{product.sku}:+{qty} ({previous_qty}->{product.stock_quantity}@{price:.2f})")
        db.add(InvoiceItem(invoice_id=invoice.id, product_id=product.id, sku=product.sku,
                           product_name=product.name, quantity=qty, unit_price=price))
    db.add(AuditLog(event="INVOICE_APPROVED_AND_STOCK_UPDATED", entity=data["invoice_no"],
                    details=(
                        f"Supplier={data['supplier']}; lines={len(data['matched'])}; "
                        f"total={data['total']:.2f}; changes=[{', '.join(changes)}]"
                    )))
    db.flush()
    return len(data["matched"])
