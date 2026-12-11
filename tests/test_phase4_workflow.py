import csv
import io
from unittest.mock import MagicMock

from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from streamlit.testing.v1 import AppTest

from backend.app.invoice_reader import PageText
from backend.app.models import AuditLog, Invoice, InvoiceItem, Product
from backend.app.schemas import CompactInvoiceExtraction, CompactLineItem
from tests.test_dashboard import DASHBOARD_PATH, _assert_no_deltagenerator_or_source, _mock_response
from tests.test_invoice_reader import make_pdf


def test_phase4_inventory_matching_and_invalid_quantity_price_rejection(client):
    with client.app.state.TestingSessionLocal() as session:
        session.add_all([
            Product(sku="P4-FAN", name="Phase4 Fan", stock_quantity=10, unit_price=2000.0),
            Product(sku="P4-MIX", name="Phase4 Mixer", stock_quantity=5, unit_price=3000.0),
        ])
        session.commit()

    # Negative unit price & zero quantity rejected in CSV preview without DB writes
    bad_csv = io.StringIO()
    writer = csv.writer(bad_csv)
    writer.writerow(["invoice_no", "supplier", "invoice_date", "sku", "product_name", "quantity", "unit_price"])
    writer.writerow(["P4-BAD-1", "Synthetic Co", "2026-12-10", "P4-FAN", "Phase4 Fan", "0", "-50.0"])
    resp = client.post(
        "/invoices/preview",
        files={"file": ("bad.csv", bad_csv.getvalue().encode(), "text/csv")},
    )
    assert resp.status_code == 422

    # Fractional quantity & unknown SKU blocked in document validation
    class InvalidDocLLM:
        def extract(self, pages: list[PageText]):
            return CompactInvoiceExtraction(
                supplier_name="Synthetic Co",
                invoice_number="P4-BAD-DOC-1",
                invoice_date="2026-12-10",
                due_date=None,
                currency="INR",
                subtotal=3000.0,
                tax_total=0.0,
                grand_total=3000.0,
                line_items=[
                    CompactLineItem(
                        product_name="Phase4 Fan",
                        sku="UNKNOWN-P4",
                        quantity=1.5,
                        unit_price=2000.0,
                        tax_percent=0.0,
                        tax_amount=0.0,
                        line_total=3000.0,
                        confidence=0.95,
                        page_number=1,
                    )
                ],
                confidence=0.95,
                page_numbers=[1],
            ).to_invoice_extraction()

    client.app.state.invoice_llm = InvalidDocLLM()
    preview = client.post(
        "/invoices/documents/preview",
        files={"file": ("bad_doc.pdf", make_pdf("P4-BAD-DOC-1"), "application/pdf")},
    )
    assert preview.status_code == 200
    body = preview.json()
    messages = [issue["message"] for issue in body["issues"]]
    assert any("whole number" in m for m in messages)
    assert any("Unknown SKU 'UNKNOWN-P4'" in m and "P4-FAN" in m for m in messages)
    assert body["can_approve"] is False
    assert client.post("/invoices/P4-BAD-DOC-1/approve").status_code == 404

    with client.app.state.TestingSessionLocal() as session:
        assert session.scalar(select(Product).where(Product.sku == "P4-FAN")).stock_quantity == 10
        assert session.scalar(select(func.count()).select_from(Invoice)) == 0
        assert session.scalar(select(func.count()).select_from(AuditLog)) == 0


def test_phase4_full_document_correction_approval_duplicate_and_audit(client):
    with client.app.state.TestingSessionLocal() as session:
        session.add_all([
            Product(sku="P4-SKU-1", name="Alpha Unit", stock_quantity=10, unit_price=100.0),
            Product(sku="P4-SKU-2", name="Beta Unit", stock_quantity=4, unit_price=250.0),
        ])
        session.commit()

    # Initial extraction has missing invoice_number and wrong SKU on line 1
    class NeedsFixLLM:
        def extract(self, pages: list[PageText]):
            return CompactInvoiceExtraction(
                supplier_name="Phase4 Supplier",
                invoice_number=None,
                invoice_date="2026-12-10",
                due_date=None,
                currency="INR",
                subtotal=1000.0,
                tax_total=180.0,
                grand_total=1180.0,
                line_items=[
                    CompactLineItem(
                        product_name="Alpha Unit",
                        sku="WRONG-SKU",
                        quantity=5,
                        unit_price=100.0,
                        tax_percent=18.0,
                        tax_amount=90.0,
                        line_total=590.0,
                        confidence=0.96,
                        page_number=1,
                    ),
                    CompactLineItem(
                        product_name="Beta Unit",
                        sku="P4-SKU-2",
                        quantity=2,
                        unit_price=250.0,
                        tax_percent=18.0,
                        tax_amount=90.0,
                        line_total=590.0,
                        confidence=0.96,
                        page_number=1,
                    ),
                ],
                confidence=0.96,
                page_numbers=[1],
            ).to_invoice_extraction()

    client.app.state.invoice_llm = NeedsFixLLM()
    preview = client.post(
        "/invoices/documents/preview",
        files={"file": ("p4.pdf", make_pdf("Phase4 Supplier"), "application/pdf")},
    )
    assert preview.status_code == 200
    doc = preview.json()
    assert doc["can_approve"] is False
    assert doc["reviewed"] is False
    assert any("invoice_number" in i["message"] for i in doc["issues"])
    assert any("WRONG-SKU" in i["message"] for i in doc["issues"])

    # Human corrects invoice_number and line 1 SKU, then revalidates
    corrected = {
        **doc["extraction"],
        "invoice_number": "P4-SYN-2026-01",
        "line_items": [
            {**doc["extraction"]["line_items"][0], "sku": "P4-SKU-1"},
            doc["extraction"]["line_items"][1],
        ],
    }
    reviewed = client.put(
        f"/invoices/documents/{doc['document_id']}/review",
        json={"extraction": corrected},
    )
    assert reviewed.status_code == 200
    rev_body = reviewed.json()
    assert rev_body["issues"] == []
    assert rev_body["reviewed"] is True
    assert rev_body["can_approve"] is True

    # Confirm preview & review did NOT mutate stock yet
    with client.app.state.TestingSessionLocal() as session:
        assert session.scalar(select(Product).where(Product.sku == "P4-SKU-1")).stock_quantity == 10
        assert session.scalar(select(Product).where(Product.sku == "P4-SKU-2")).stock_quantity == 4
        assert session.scalar(select(func.count()).select_from(Invoice)) == 0
        assert session.scalar(select(func.count()).select_from(AuditLog)) == 0

    # Explicit human approval commits atomically
    approved = client.post("/invoices/P4-SYN-2026-01/approve")
    assert approved.status_code == 200
    assert approved.json()["updated_products"] == 2

    # Repeated approval attempt must fail with 409 and NOT double-increment or create duplicate audit
    duplicate = client.post("/invoices/P4-SYN-2026-01/approve")
    assert duplicate.status_code == 409

    with client.app.state.TestingSessionLocal() as session:
        p1 = session.scalar(select(Product).where(Product.sku == "P4-SKU-1"))
        p2 = session.scalar(select(Product).where(Product.sku == "P4-SKU-2"))
        assert p1.stock_quantity == 15
        assert p2.stock_quantity == 6
        assert session.scalar(select(func.count()).select_from(Invoice)) == 1
        assert session.scalar(select(func.count()).select_from(InvoiceItem)) == 2
        audits = session.scalars(select(AuditLog)).all()
        assert len(audits) == 1
        assert audits[0].event == "INVOICE_APPROVED_AND_STOCK_UPDATED"
        assert audits[0].entity == "P4-SYN-2026-01"
        assert "P4-SKU-1:+5 (10->15@100.00)" in audits[0].details
        assert "P4-SKU-2:+2 (4->6@250.00)" in audits[0].details

    # Re-uploading same invoice number is flagged as duplicate during preview & review
    dup_preview = client.post(
        "/invoices/documents/preview",
        files={"file": ("dup.pdf", make_pdf("Phase4 Supplier"), "application/pdf")},
    )
    assert dup_preview.status_code == 200
    dup_doc = dup_preview.json()
    dup_review = client.put(
        f"/invoices/documents/{dup_doc['document_id']}/review",
        json={"extraction": corrected},
    )
    assert dup_review.status_code == 200
    assert dup_review.json()["can_approve"] is False
    assert any("already been processed" in i["message"] for i in dup_review.json()["issues"])


def test_phase4_document_approval_db_failure_rolls_back_atomically(client, monkeypatch):
    with client.app.state.TestingSessionLocal() as session:
        session.add_all([
            Product(sku="RB-1", name="Rollback One", stock_quantity=7, unit_price=50.0),
            Product(sku="RB-2", name="Rollback Two", stock_quantity=3, unit_price=80.0),
        ])
        session.commit()

    class ValidLLM:
        def extract(self, pages: list[PageText]):
            return CompactInvoiceExtraction(
                supplier_name="Rollback Supplier",
                invoice_number="P4-RB-INV-1",
                invoice_date="2026-12-10",
                due_date=None,
                currency="INR",
                subtotal=260.0,
                tax_total=0.0,
                grand_total=260.0,
                line_items=[
                    CompactLineItem(
                        product_name="Rollback One",
                        sku="RB-1",
                        quantity=2,
                        unit_price=50.0,
                        tax_percent=0.0,
                        tax_amount=0.0,
                        line_total=100.0,
                        confidence=0.99,
                        page_number=1,
                    ),
                    CompactLineItem(
                        product_name="Rollback Two",
                        sku="RB-2",
                        quantity=2,
                        unit_price=80.0,
                        tax_percent=0.0,
                        tax_amount=0.0,
                        line_total=160.0,
                        confidence=0.99,
                        page_number=1,
                    ),
                ],
                confidence=0.99,
                page_numbers=[1],
            ).to_invoice_extraction()

    client.app.state.invoice_llm = ValidLLM()
    preview = client.post(
        "/invoices/documents/preview",
        files={"file": ("rb.pdf", make_pdf("Rollback Supplier"), "application/pdf")},
    ).json()
    reviewed = client.put(
        f"/invoices/documents/{preview['document_id']}/review",
        json={"extraction": preview["extraction"]},
    ).json()
    assert reviewed["can_approve"] is True

    from backend.app.agents import execute_approved_invoice as real_execute

    def fail_mid_tx(db, data):
        real_execute(db, data)
        raise OperationalError("COMMIT", {}, RuntimeError("simulated DB failure"))

    monkeypatch.setattr("backend.app.main.execute_approved_invoice", fail_mid_tx)
    resp = client.post("/invoices/P4-RB-INV-1/approve")
    assert resp.status_code == 503

    with client.app.state.TestingSessionLocal() as session:
        assert session.scalar(select(Product).where(Product.sku == "RB-1")).stock_quantity == 7
        assert session.scalar(select(Product).where(Product.sku == "RB-2")).stock_quantity == 3
        assert session.scalar(select(func.count()).select_from(Invoice)) == 0
        assert session.scalar(select(func.count()).select_from(InvoiceItem)) == 0
        assert session.scalar(select(func.count()).select_from(AuditLog)) == 0


def test_phase4_streamlit_field_editing_and_revalidation(monkeypatch):
    initial_extraction = CompactInvoiceExtraction(
        supplier_name="Old Supplier",
        invoice_number="",
        invoice_date="2026-12-10",
        due_date=None,
        currency="INR",
        subtotal=2350.0,
        tax_total=423.0,
        grand_total=2773.0,
        line_items=[
            CompactLineItem(
                product_name="Ceiling Fan",
                sku="BAD-SKU",
                quantity=1,
                unit_price=2350.0,
                tax_percent=18.0,
                tax_amount=423.0,
                line_total=2773.0,
                confidence=0.95,
                page_number=1,
            )
        ],
        confidence=0.95,
        page_numbers=[1],
    ).to_invoice_extraction().model_dump()

    initial_doc = {
        "document_id": "p4-ui-doc",
        "media_type": "application/pdf",
        "page_count": 1,
        "ocr_confidence": 1.0,
        "page_confidence": [{"page_number": 1, "confidence": 1.0}],
        "extraction": initial_extraction,
        "issues": [
            {"row": 1, "message": "Required field is missing: invoice_number."},
            {"row": 2, "message": "Unknown SKU 'BAD-SKU'."},
        ],
        "can_approve": False,
        "reviewed": False,
    }
    captured_review_payload = {}

    monkeypatch.setattr(
        "requests.get",
        lambda url, params=None, timeout=10: _mock_response(
            {"status": "ok", "database": "connected"}
            if url.endswith("/health")
            else {"items": [], "total": 0, "limit": 50, "offset": 0}
        ),
    )

    def fake_put(url, json, timeout=30):
        captured_review_payload["extraction"] = json["extraction"]
        return _mock_response({
            **initial_doc,
            "extraction": json["extraction"],
            "issues": [],
            "can_approve": True,
            "reviewed": True,
        })

    monkeypatch.setattr("requests.put", fake_put)

    at = AppTest.from_file(DASHBOARD_PATH)
    at.session_state["document_preview"] = initial_doc
    at.run(timeout=15)
    assert not at.exception
    _assert_no_deltagenerator_or_source(at)
    assert not any(b.label == "Approve and update inventory" for b in at.button)

    # User edits Invoice number and SKU / code 1 in the form
    inv_input = next(t for t in at.text_input if t.label == "Invoice number")
    sku_input = next(t for t in at.text_input if t.label == "SKU / code 1")
    inv_input.input("P4-UI-FIXED-01")
    sku_input.input("FAN-001")

    submit_btn = next(b for b in at.button if b.label == "Save corrections and validate")
    submit_btn.click().run(timeout=15)
    assert not at.exception
    assert captured_review_payload["extraction"]["invoice_number"] == "P4-UI-FIXED-01"
    assert captured_review_payload["extraction"]["line_items"][0]["sku"] == "FAN-001"
    assert at.session_state["document_preview"]["can_approve"] is True
    assert any(b.label == "Approve and update inventory" for b in at.button)
