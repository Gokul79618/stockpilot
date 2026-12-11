import csv
import io

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, OperationalError

from backend.app.database import get_db
from backend.app.models import AuditLog, Invoice, InvoiceItem, Product


def add_product(client, sku="TEST-SKU-001", quantity=4, price=2.5):
    with client.app.state.TestingSessionLocal() as session:
        session.add(Product(sku=sku, name="Test product", stock_quantity=quantity, unit_price=price))
        session.commit()


def invoice_csv(invoice_no="TEST-INV-001", sku="TEST-SKU-001", quantity="2", price="3.5"):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["invoice_no", "supplier", "invoice_date", "sku", "product_name", "quantity", "unit_price"])
    writer.writerow([invoice_no, "Synthetic supplier", "2026-12-10", sku, "Test product", quantity, price])
    return output.getvalue().encode()


def test_health_and_paginated_lists(client):
    assert client.get("/health").json() == {"status": "ok", "database": "connected"}

    products = client.get("/products?limit=1&offset=0")
    invoices = client.get("/invoices")
    audit = client.get("/audit")
    assert products.status_code == invoices.status_code == audit.status_code == 200
    assert products.json() == {"items": [], "total": 0, "limit": 1, "offset": 0}
    assert invoices.json()["total"] == 0
    assert audit.json()["total"] == 0


def test_preview_is_read_only(client):
    add_product(client)
    response = client.post(
        "/invoices/preview",
        files={"file": ("invoice.csv", invoice_csv(), "text/csv")},
    )
    assert response.status_code == 200
    assert response.json()["can_approve"] is True
    assert response.json()["total_amount"] == 7.0

    with client.app.state.TestingSessionLocal() as session:
        product = session.scalar(select(Product).where(Product.sku == "TEST-SKU-001"))
        assert product.stock_quantity == 4
        assert session.scalar(select(func.count()).select_from(Invoice)) == 0
        assert session.scalar(select(func.count()).select_from(AuditLog)) == 0


def test_approval_updates_inventory_atomically_and_rejects_duplicate(client):
    add_product(client)
    preview = client.post(
        "/invoices/preview",
        files={"file": ("invoice.csv", invoice_csv(), "text/csv")},
    )
    assert preview.status_code == 200

    approved = client.post("/invoices/TEST-INV-001/approve")
    assert approved.status_code == 200
    assert approved.json()["updated_products"] == 1
    duplicate = client.post("/invoices/TEST-INV-001/approve")
    assert duplicate.status_code == 409

    with client.app.state.TestingSessionLocal() as session:
        product = session.scalar(select(Product).where(Product.sku == "TEST-SKU-001"))
        assert product.stock_quantity == 6
        assert product.unit_price == 3.5
        assert session.scalar(select(func.count()).select_from(Invoice)) == 1
        assert session.scalar(select(func.count()).select_from(InvoiceItem)) == 1
        assert session.scalar(select(func.count()).select_from(AuditLog)) == 1


def test_approval_without_preview_returns_not_found(client):
    response = client.post("/invoices/DOES-NOT-EXIST/approve")
    assert response.status_code == 404


def test_invalid_csv_line_is_rejected_without_writes(client):
    response = client.post(
        "/invoices/preview",
        files={"file": ("invoice.csv", invoice_csv(quantity="0"), "text/csv")},
    )
    assert response.status_code == 422

    with client.app.state.TestingSessionLocal() as session:
        assert session.scalar(select(func.count()).select_from(Invoice)) == 0
        assert session.scalar(select(func.count()).select_from(AuditLog)) == 0


def test_unknown_sku_preview_cannot_be_approved(client):
    response = client.post(
        "/invoices/preview",
        files={"file": ("invoice.csv", invoice_csv(sku="UNKNOWN-SKU"), "text/csv")},
    )
    assert response.status_code == 200
    assert response.json()["can_approve"] is False
    assert client.post("/invoices/TEST-INV-001/approve").status_code == 409


def test_database_failure_returns_sanitized_service_unavailable(client):
    def failing_db():
        raise OperationalError("SELECT 1", {}, RuntimeError("synthetic database outage"))
        yield

    client.app.dependency_overrides[get_db] = failing_db
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "Database operation failed."}


def test_invalid_pagination_is_rejected(client):
    assert client.get("/products?limit=0").status_code == 422
    assert client.get("/invoices?offset=-1").status_code == 422


def test_approval_rollback_on_database_error_leaves_zero_partial_writes(client, monkeypatch):
    add_product(client, sku="SKU-ROLLBACK-1", quantity=4, price=10.0)
    add_product(client, sku="SKU-ROLLBACK-2", quantity=10, price=20.0)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["invoice_no", "supplier", "invoice_date", "sku", "product_name", "quantity", "unit_price"])
    writer.writerow(["INV-ROLLBACK-1", "Synthetic supplier", "2026-12-10", "SKU-ROLLBACK-1", "Test product", "3", "12.0"])
    writer.writerow(["INV-ROLLBACK-1", "Synthetic supplier", "2026-12-10", "SKU-ROLLBACK-2", "Test product", "5", "25.0"])

    preview = client.post(
        "/invoices/preview",
        files={"file": ("invoice.csv", output.getvalue().encode(), "text/csv")},
    )
    assert preview.status_code == 200
    assert preview.json()["can_approve"] is True

    from backend.app.agents import execute_approved_invoice as real_execute

    def failing_execute(db, data):
        real_execute(db, data)
        raise IntegrityError("INSERT INTO audit_logs", {}, RuntimeError("simulated mid-transaction failure"))

    monkeypatch.setattr("backend.app.main.execute_approved_invoice", failing_execute)

    response = client.post("/invoices/INV-ROLLBACK-1/approve")
    assert response.status_code == 409

    with client.app.state.TestingSessionLocal() as session:
        p1 = session.scalar(select(Product).where(Product.sku == "SKU-ROLLBACK-1"))
        p2 = session.scalar(select(Product).where(Product.sku == "SKU-ROLLBACK-2"))
        assert p1.stock_quantity == 4
        assert p1.unit_price == 10.0
        assert p2.stock_quantity == 10
        assert p2.unit_price == 20.0
        assert session.scalar(select(func.count()).select_from(Invoice)) == 0
        assert session.scalar(select(func.count()).select_from(InvoiceItem)) == 0
        assert session.scalar(select(func.count()).select_from(AuditLog)) == 0


def test_single_worker_guard_rejects_multiple_workers(monkeypatch):
    import pytest
    from backend.app.main import create_app

    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    with pytest.raises(RuntimeError, match="single backend worker"):
        create_app(initialize_schema=False)

    monkeypatch.setenv("WEB_CONCURRENCY", "1")
    app = create_app(initialize_schema=False)
    assert app.title == "StockPilot AI"


def test_product_crud_search_and_validation(client):
    created = client.post(
        "/products",
        json={"sku": "FAN-001", "name": "Ceiling Fan", "stock_quantity": 10, "unit_price": 2350.0},
    )
    assert created.status_code == 201
    product_id = created.json()["id"]

    duplicate = client.post(
        "/products",
        json={"sku": "fan-001", "name": "Duplicate Fan", "stock_quantity": 2, "unit_price": 100.0},
    )
    assert duplicate.status_code == 409

    invalid = client.post(
        "/products",
        json={"sku": "BAD-001", "name": "Negative Stock", "stock_quantity": -1, "unit_price": 10.0},
    )
    assert invalid.status_code == 422

    client.post(
        "/products",
        json={"sku": "MIX-002", "name": "Mixer Grinder", "stock_quantity": 5, "unit_price": 3100.0},
    )

    by_sku = client.get("/products?q=FAN-001")
    assert by_sku.status_code == 200
    assert by_sku.json()["total"] == 1
    assert by_sku.json()["items"][0]["name"] == "Ceiling Fan"

    by_name = client.get("/products?q=grinder")
    assert by_name.status_code == 200
    assert by_name.json()["total"] == 1
    assert by_name.json()["items"][0]["sku"] == "MIX-002"

    updated = client.put(
        f"/products/{product_id}",
        json={"sku": "FAN-001", "name": "Ceiling Fan Pro", "stock_quantity": 14, "unit_price": 2400.0},
    )
    assert updated.status_code == 200
    assert updated.json()["name"] == "Ceiling Fan Pro"
    assert updated.json()["stock_quantity"] == 14

    conflict = client.put(
        f"/products/{product_id}",
        json={"sku": "MIX-002", "name": "Conflict", "stock_quantity": 1, "unit_price": 10.0},
    )
    assert conflict.status_code == 409

    audit = client.get("/audit")
    events = [item["event"] for item in audit.json()["items"]]
    assert "PRODUCT_CREATED" in events
    assert "PRODUCT_UPDATED" in events


def test_demo_product_registration_skips_existing_records(client):
    add_product(client, sku="FAN-001", quantity=99, price=1999.0)

    first = client.post("/products/demo-seed")
    assert first.status_code == 200
    body = first.json()
    assert len(body["created"]) == 2
    assert body["skipped_skus"] == ["FAN-001"]

    with client.app.state.TestingSessionLocal() as session:
        fan = session.scalar(select(Product).where(Product.sku == "FAN-001"))
        assert fan.stock_quantity == 99
        assert fan.unit_price == 1999.0

    second = client.post("/products/demo-seed")
    assert second.status_code == 200
    assert second.json()["created"] == []
    assert second.json()["skipped_skus"] == ["FAN-001", "MIX-002", "TV-003"]


def test_invoices_endpoint_includes_line_count_and_total_after_approval(client):
    add_product(client, sku="FAN-001", quantity=10, price=2000.0)
    add_product(client, sku="MIX-002", quantity=5, price=3000.0)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["invoice_no", "supplier", "invoice_date", "sku", "product_name", "quantity", "unit_price"])
    writer.writerow(["INV-SUMMARY-1", "Demo Supplier", "2026-12-10", "FAN-001", "Ceiling Fan", "2", "2350"])
    writer.writerow(["INV-SUMMARY-1", "Demo Supplier", "2026-12-10", "MIX-002", "Mixer Grinder", "3", "3100"])

    preview = client.post(
        "/invoices/preview",
        files={"file": ("invoice.csv", output.getvalue().encode(), "text/csv")},
    )
    assert preview.status_code == 200
    assert client.post("/invoices/INV-SUMMARY-1/approve").status_code == 200

    invoices = client.get("/invoices")
    assert invoices.status_code == 200
    item = invoices.json()["items"][0]
    assert item["invoice_no"] == "INV-SUMMARY-1"
    assert item["item_count"] == 2
    assert item["total_amount"] == 2 * 2350.0 + 3 * 3100.0


