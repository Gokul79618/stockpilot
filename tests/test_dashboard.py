from pathlib import Path
from unittest.mock import MagicMock

import requests
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_PATH = str(PROJECT_ROOT / "frontend" / "dashboard.py")


def _mock_response(payload, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def _assert_no_deltagenerator_or_source(at: AppTest):
    forbidden_fragments = ("DeltaGenerator", "st.dataframe(", "use_container_width")
    element_collections = (
        at.markdown,
        at.text,
        at.caption,
        at.info,
        at.warning,
        at.error,
        at.success,
        at.code,
    )
    for collection in element_collections:
        for elem in collection:
            value = str(getattr(elem, "value", ""))
            for fragment in forbidden_fragments:
                assert fragment not in value, f"Unexpected UI output {fragment!r} found in {value!r}"


def test_dashboard_renders_health_inventory_invoices_and_audit(monkeypatch):
    def fake_get(url, params=None, timeout=10):
        if url.endswith("/health"):
            return _mock_response({"status": "ok", "database": "connected"})
        if "/products" in url:
            return _mock_response({
                "items": [{"id": 1, "sku": "FAN-001", "name": "Ceiling Fan", "stock_quantity": 3, "unit_price": 2350.0}],
                "total": 1,
                "limit": 100,
                "offset": 0,
            })
        if "/invoices" in url:
            return _mock_response({
                "items": [{
                    "id": 1,
                    "invoice_no": "SYN-001",
                    "supplier": "Synthetic Supplier",
                    "invoice_date": "2026-12-10",
                    "status": "APPROVED",
                    "created_at": "2026-12-10T10:00:00",
                    "item_count": 2,
                    "total_amount": 5500.0,
                }],
                "total": 1,
                "limit": 50,
                "offset": 0,
            })
        if "/audit" in url:
            return _mock_response({
                "items": [{
                    "id": 1,
                    "event": "INVOICE_APPROVED_AND_STOCK_UPDATED",
                    "entity": "SYN-001",
                    "details": "Supplier=Synthetic Supplier; lines=2; total=5500.00",
                    "created_at": "2026-12-10T10:00:00",
                }],
                "total": 1,
                "limit": 50,
                "offset": 0,
            })
        raise AssertionError(f"Unexpected GET {url}")

    monkeypatch.setattr("requests.get", fake_get)
    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    assert not at.exception
    assert any("Backend: Connected" in s.value for s in at.sidebar.success)
    assert len(at.tabs) == 4
    _assert_no_deltagenerator_or_source(at)

    invoices_df = at.tabs[2].dataframe[0].value
    assert list(invoices_df.columns) == [
        "Invoice Number",
        "Supplier",
        "Invoice Date",
        "Line Items",
        "Total Amount (₹)",
        "Status",
        "Recorded At",
    ]
    assert invoices_df.iloc[0]["Invoice Number"] == "SYN-001"
    assert invoices_df.iloc[0]["Line Items"] == 2
    assert invoices_df.iloc[0]["Total Amount (₹)"] == 5500.0


def test_dashboard_empty_states_have_no_deltagenerator_or_source_code(monkeypatch):
    def fake_get(url, params=None, timeout=10):
        if url.endswith("/health"):
            return _mock_response({"status": "ok", "database": "connected"})
        return _mock_response({"items": [], "total": 0, "limit": 50, "offset": 0})

    monkeypatch.setattr("requests.get", fake_get)
    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    assert not at.exception
    _assert_no_deltagenerator_or_source(at)
    assert any("No audit events recorded yet" in info.value for info in at.tabs[3].info)
    assert any("No approved invoices yet" in info.value for info in at.tabs[2].info)
    assert any("Inventory catalog is empty" in info.value for info in at.tabs[1].info)


def test_dashboard_handles_backend_offline_gracefully(monkeypatch):
    def failing_get(*args, **kwargs):
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr("requests.get", failing_get)
    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    assert not at.exception
    assert any("Backend unavailable" in e.value for e in at.sidebar.error)
    _assert_no_deltagenerator_or_source(at)


def test_dashboard_upload_limit_matches_backend_10mb():
    config_text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "maxUploadSize = 10" in config_text

    at = AppTest.from_file(DASHBOARD_PATH)
    # Mock network calls cleanly
    with MagicMock():
        pass


def test_dashboard_upload_limit_captions_displayed(monkeypatch):
    monkeypatch.setattr(
        "requests.get",
        lambda url, params=None, timeout=10: _mock_response(
            {"status": "ok", "database": "connected"}
            if url.endswith("/health")
            else {"items": [], "total": 0, "limit": 50, "offset": 0}
        ),
    )
    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    assert not at.exception
    assert any("10 MB" in c.value and "5 MB" in c.value for c in at.sidebar.caption)
    assert any("10 MB" in c.value and "5 MB" in c.value for c in at.caption)


def test_dashboard_product_catalog_add_edit_search_and_demo_seed(monkeypatch):
    catalog = [
        {"id": 1, "sku": "FAN-001", "name": "Ceiling Fan", "stock_quantity": 10, "unit_price": 2350.0}
    ]
    captured_posts = []
    captured_puts = []

    def fake_get(url, params=None, timeout=10):
        if url.endswith("/health"):
            return _mock_response({"status": "ok", "database": "connected"})
        if "/products" in url:
            q = (params or {}).get("q", "").strip().lower()
            filtered = [p for p in catalog if q in p["sku"].lower() or q in p["name"].lower()] if q else catalog
            return _mock_response({"items": filtered, "total": len(filtered), "limit": 100, "offset": 0})
        return _mock_response({"items": [], "total": 0, "limit": 50, "offset": 0})

    def fake_post(url, json=None, timeout=10):
        captured_posts.append((url, json))
        if url.endswith("/products/demo-seed"):
            return _mock_response({
                "created": [
                    {"id": 2, "sku": "MIX-002", "name": "Mixer Grinder", "stock_quantity": 5, "unit_price": 3100.0},
                    {"id": 3, "sku": "TV-003", "name": "LED Television 32 inch", "stock_quantity": 4, "unit_price": 12400.0},
                ],
                "skipped_skus": ["FAN-001"],
                "message": "Registered 2 demo product(s); skipped existing SKU(s): FAN-001.",
            })
        if url.endswith("/products"):
            new_item = {"id": 4, **json}
            catalog.append(new_item)
            return _mock_response(new_item, status_code=201)
        raise AssertionError(f"Unexpected POST {url}")

    def fake_put(url, json=None, timeout=10):
        captured_puts.append((url, json))
        catalog[0].update(json)
        return _mock_response(catalog[0])

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("requests.put", fake_put)

    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    assert not at.exception

    inv_tab = at.tabs[1]
    demo_btn = next(b for b in inv_tab.button if b.label == "Register Demo Products")
    demo_btn.click().run(timeout=15)
    assert not at.exception
    assert any(url.endswith("/products/demo-seed") for url, _ in captured_posts)
    assert any("Registered 2 demo product(s)" in s.value for s in at.tabs[1].success)

    # Add product form inside Inventory tab
    add_sku = next(t for t in at.tabs[1].text_input if t.label == "SKU" and t.value == "")
    add_name = next(t for t in at.tabs[1].text_input if t.label == "Product name" and t.value == "")
    add_sku.input("BULB-004")
    add_name.input("LED Bulb 9W")
    add_btn = next(b for b in at.tabs[1].button if b.label == "Add product")
    add_btn.click().run(timeout=15)
    assert not at.exception
    assert any(url.endswith("/products") and payload["sku"] == "BULB-004" for url, payload in captured_posts)

    # Edit product form inside Inventory tab
    edit_btn = next(b for b in at.tabs[1].button if b.label == "Save product changes")
    edit_btn.click().run(timeout=15)
    assert not at.exception
    assert any(url.endswith("/products/1") for url, _ in captured_puts)


def test_dashboard_document_review_and_approval_flow(monkeypatch):
    extraction = {
        "supplier_name": "Synthetic Supplier",
        "supplier_confidence": 0.45,
        "invoice_number": "UI-INV-001",
        "invoice_number_confidence": 0.99,
        "invoice_date": "2026-12-10",
        "invoice_date_confidence": 0.99,
        "due_date": None,
        "due_date_confidence": 0.0,
        "currency": "INR",
        "currency_confidence": 0.99,
        "subtotal": 2000.0,
        "subtotal_confidence": 0.99,
        "tax_total": 360.0,
        "tax_total_confidence": 0.99,
        "grand_total": 2360.0,
        "grand_total_confidence": 0.99,
        "line_items": [{
            "product_name": "Ceiling Fan",
            "product_name_confidence": 0.98,
            "sku": "FAN-001",
            "sku_confidence": 0.98,
            "quantity": 1,
            "quantity_confidence": 0.99,
            "unit_price": 2000.0,
            "unit_price_confidence": 0.99,
            "tax_percent": 18.0,
            "tax_percent_confidence": 0.95,
            "tax_amount": 360.0,
            "tax_amount_confidence": 0.95,
            "line_total": 2360.0,
            "line_total_confidence": 0.99,
            "confidence": 0.98,
            "page_number": 1,
        }],
        "confidence": 0.92,
        "page_numbers": [1],
    }
    initial_doc = {
        "document_id": "doc-ui-1",
        "media_type": "application/pdf",
        "page_count": 1,
        "ocr_confidence": 0.95,
        "page_confidence": [{"page_number": 1, "confidence": 0.95}],
        "extraction": extraction,
        "issues": [{"row": 1, "message": "Low-confidence extraction: supplier_name."}],
        "can_approve": False,
        "reviewed": False,
    }

    monkeypatch.setattr(
        "requests.get",
        lambda url, params=None, timeout=10: _mock_response(
            {"status": "ok", "database": "connected"} if url.endswith("/health")
            else {"items": [], "total": 0, "limit": 50, "offset": 0}
        ),
    )
    monkeypatch.setattr(
        "requests.put",
        lambda url, json, timeout=30: _mock_response({
            **initial_doc,
            "extraction": json["extraction"],
            "issues": [],
            "can_approve": True,
            "reviewed": True,
        }),
    )
    monkeypatch.setattr(
        "requests.post",
        lambda url, timeout=30: _mock_response({
            "status": "approved",
            "invoice_no": "UI-INV-001",
            "updated_products": 1,
            "message": "Inventory updated and audit event recorded.",
        }),
    )

    at = AppTest.from_file(DASHBOARD_PATH)
    at.session_state["document_preview"] = initial_doc
    at.run(timeout=15)
    assert not at.exception
    assert any("Highlighted fields needing attention: Supplier" in info.value for info in at.info)
    assert any(m.label == "Grand Total" and m.value == "₹2,360.00" for m in at.metric)

    submit_btn = next(b for b in at.button if b.label == "Save corrections and validate")
    submit_btn.click().run(timeout=15)
    assert not at.exception
    assert any("Corrections saved and validation passed" in s.value for s in at.success)
    reviewed_doc = at.session_state["document_preview"]
    assert reviewed_doc["can_approve"] is True

    at_approve = AppTest.from_file(DASHBOARD_PATH)
    at_approve.session_state["document_preview"] = reviewed_doc
    at_approve.run(timeout=15)
    assert not at_approve.exception
    approve_btn = next(b for b in at_approve.button if b.label == "Approve and update inventory")
    approve_btn.click().run(timeout=15)
    assert not at_approve.exception
    assert "document_preview" not in at_approve.session_state
    assert any("UI-INV-001 approved" in s.value for s in at_approve.success)
