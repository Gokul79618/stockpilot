import io
import json
import threading
import time
from types import SimpleNamespace

import fitz
from PIL import Image, ImageDraw, ImageFont
import pytest
import requests
from sqlalchemy import select

from backend.app.invoice_reader import (
	DocumentInputError,
	LLMUnavailable,
	MAX_PDF_PAGE_POINTS,
	MAX_RENDERED_PAGE_DIMENSION,
	MAX_RENDERED_PAGE_PIXELS,
	OllamaInvoiceLLM,
	PageText,
	configured_llm,
	ensure_memory_headroom,
	extract_document_text,
	store_upload,
	validate_extraction,
)
from backend.app.models import AuditLog, Invoice, InvoiceItem, Product
from backend.app.schemas import (
	CompactInvoiceExtraction,
	CompactLineItem,
	ExtractedLineItem,
	InvoiceExtraction,
)


def make_invoice_image(image_format="PNG"):
	image = Image.new("RGB", (1600, 1100), "white")
	draw = ImageDraw.Draw(image)
	font = ImageFont.load_default(size=48)
	lines = [
		"DEMO ELECTRONICS SUPPLIER",
		"INVOICE NO: OCR-TEST-1001",
		"DATE: 2026-12-10",
		"SKU: TEST-1001  QTY: 2  UNIT PRICE: 5.00  TOTAL: 10.00",
	]
	for index, line in enumerate(lines):
		draw.text((70, 80 + index * 190), line, fill="black", font=font)
	output = io.BytesIO()
	image.save(output, format=image_format)
	return image, output.getvalue()


def make_pdf(text="SUPPLIER: Synthetic Supplier\nINVOICE NO: SYN-1001\nDATE: 2026-12-10"):
	document = fitz.open()
	page = document.new_page()
	page.insert_textbox(fitz.Rect(50, 50, 550, 300), text, fontsize=18)
	return document.tobytes()


def make_scanned_pdf(image_bytes):
	document = fitz.open()
	page = document.new_page(width=612, height=792)
	page.insert_image(page.rect, stream=image_bytes)
	return document.tobytes()


def sample_compact_extraction(invoice_no="OCR-TEST-INV-1"):
	item = CompactLineItem(
		product_name="Test widget",
		sku="TEST-WIDGET-1",
		quantity=2,
		unit_price=5.0,
		tax_percent=10.0,
		tax_amount=1.0,
		line_total=11.0,
		confidence=0.98,
		page_number=1,
	)
	return CompactInvoiceExtraction(
		supplier_name="Synthetic Supplier",
		invoice_number=invoice_no,
		invoice_date="2026-12-10",
		due_date=None,
		currency="USD",
		subtotal=10.0,
		tax_total=1.0,
		grand_total=11.0,
		line_items=[item],
		confidence=0.98,
		page_numbers=[1],
	)


def sample_extraction(invoice_no="OCR-TEST-INV-1"):
	item = ExtractedLineItem(
		product_name="Test widget",
		product_name_confidence=0.98,
		sku="TEST-WIDGET-1",
		sku_confidence=0.99,
		quantity=2,
		quantity_confidence=0.99,
		unit_price=5.0,
		unit_price_confidence=0.99,
		tax_percent=10.0,
		tax_percent_confidence=0.95,
		tax_amount=1.0,
		tax_amount_confidence=0.95,
		line_total=11.0,
		line_total_confidence=0.99,
		confidence=0.98,
		page_number=1,
	)
	return InvoiceExtraction(
		supplier_name="Synthetic Supplier",
		supplier_confidence=0.99,
		invoice_number=invoice_no,
		invoice_number_confidence=0.99,
		invoice_date="2026-12-10",
		invoice_date_confidence=0.99,
		due_date=None,
		due_date_confidence=0.0,
		currency="USD",
		currency_confidence=0.99,
		subtotal=10.0,
		tax_total=1.0,
		tax_total_confidence=0.99,
		subtotal_confidence=0.99,
		grand_total=11.0,
		grand_total_confidence=0.99,
		line_items=[item],
		confidence=0.98,
		page_numbers=[1],
	)


class StubInvoiceLLM:
	def extract(self, pages: list[PageText]) -> InvoiceExtraction:
		assert pages and pages[0].text
		return sample_extraction()


def test_digital_pdf_text_extraction(tmp_path):
	uploaded = store_upload("synthetic.pdf", "application/pdf", make_pdf(), tmp_path)
	pages = extract_document_text(uploaded)
	assert len(pages) == 1
	assert "SYN-1001" in pages[0].text
	assert pages[0].confidence == 1.0


def test_scanned_pdf_uses_ocr(tmp_path):
	_, image_bytes = make_invoice_image()
	uploaded = store_upload(
		"scan.pdf",
		"application/pdf",
		make_scanned_pdf(image_bytes),
		tmp_path,
	)
	pages = extract_document_text(uploaded)
	assert len(pages) == 1
	assert "INVOICE" in pages[0].text.upper()
	assert pages[0].confidence > 0


def test_image_extraction_uses_ocr(tmp_path):
	_, image_bytes = make_invoice_image()
	uploaded = store_upload("invoice.png", "image/png", image_bytes, tmp_path)
	pages = extract_document_text(uploaded)
	assert len(pages) == 1
	assert "SUPPLIER" in pages[0].text.upper()
	assert pages[0].confidence > 0


def test_unsupported_and_corrupt_files_are_rejected(tmp_path):
	try:
		store_upload("invoice.exe", "application/octet-stream", b"MZ", tmp_path)
		assert False, "unsupported file should fail"
	except DocumentInputError:
		pass
	try:
		store_upload("large.png", "image/png", b"x" * (10 * 1024 * 1024 + 1), tmp_path)
		assert False, "oversize file should fail"
	except DocumentInputError:
		pass
	try:
		store_upload("broken.pdf", "application/pdf", b"%PDF-not-valid", tmp_path)
		assert False, "corrupt PDF should fail"
	except DocumentInputError:
		pass


def test_missing_fields_and_low_confidence_are_flagged(client):
	extraction = sample_extraction().model_copy(
		update={
			"supplier_name": None,
			"supplier_confidence": 0.1,
			"grand_total": None,
			"line_items": [sample_extraction().line_items[0].model_copy(update={"sku": None})],
		}
	)
	with client.app.state.TestingSessionLocal() as session:
		issues = validate_extraction(extraction, session, 0.2)
	messages = [issue.message for issue in issues]
	assert any("supplier_name" in message for message in messages)
	assert any("grand_total" in message for message in messages)
	assert any("sku" in message for message in messages)
	assert any("OCR confidence" in message for message in messages)


def test_incorrect_line_and_invoice_totals_are_flagged(client):
	extraction = sample_extraction()
	extraction = extraction.model_copy(
		update={
			"grand_total": 12.0,
			"line_items": [extraction.line_items[0].model_copy(update={"line_total": 10.0})],
		}
	)
	with client.app.state.TestingSessionLocal() as session:
		issues = validate_extraction(extraction, session, 0.99)
	messages = [issue.message for issue in issues]
	assert any("Line total" in message for message in messages)
	assert any("Grand total" in message for message in messages)


def test_duplicate_invoice_is_flagged(client):
	extraction = sample_extraction()
	with client.app.state.TestingSessionLocal() as session:
		session.add(
			Invoice(
				invoice_no=extraction.invoice_number,
				supplier="Existing synthetic supplier",
				invoice_date="2026-12-09",
				status="APPROVED",
			)
		)
		session.commit()
		issues = validate_extraction(extraction, session, 0.99)
	assert any("already been processed" in issue.message for issue in issues)


def test_ollama_adapter_requests_and_validates_structured_output(monkeypatch):
	compact = sample_compact_extraction()
	expected = compact.to_invoice_extraction()
	captured = {}

	class FakeResponse:
		def raise_for_status(self):
			return None

		def json(self):
			return {"response": compact.model_dump_json(), "done": True, "done_reason": "stop"}

	def fake_post(url, json, timeout):
		captured.update(url=url, payload=json, timeout=timeout)
		return FakeResponse()

	monkeypatch.setattr("backend.app.invoice_reader.requests.post", fake_post)
	llm = OllamaInvoiceLLM()
	result = llm.extract([PageText(1, "synthetic invoice text", 0.91)])
	assert result == expected
	assert captured["url"] == "http://127.0.0.1:11434/api/generate"
	assert captured["payload"]["model"] == "qwen2.5:1.5b"
	assert captured["payload"]["prompt"].startswith("[Page 1; OCR confidence 0.91]")
	assert captured["payload"]["stream"] is False
	assert captured["payload"]["keep_alive"] == 0
	assert captured["payload"]["options"]["num_ctx"] == 1024
	assert captured["payload"]["options"]["num_predict"] == 512
	assert captured["payload"]["options"]["temperature"] == 0
	assert captured["payload"]["format"]["additionalProperties"] is False
	assert "due_date" in captured["payload"]["format"]["required"]
	assert "supplier_confidence" not in captured["payload"]["format"]["properties"]
	assert "minimum" not in repr(captured["payload"]["format"])


def test_configured_llm_selects_ollama_without_openai(monkeypatch):
	monkeypatch.delenv("OPENAI_API_KEY", raising=False)
	monkeypatch.setenv("INVOICE_LLM_PROVIDER", "ollama")
	monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:1.5b")
	assert isinstance(configured_llm(), OllamaInvoiceLLM)


def test_provider_does_not_fall_back_to_openai(monkeypatch):
	monkeypatch.setenv("INVOICE_LLM_PROVIDER", "openai")
	monkeypatch.setenv("OPENAI_API_KEY", "ignored-test-value")
	with pytest.raises(LLMUnavailable):
		configured_llm()


def test_ollama_malformed_json_is_rejected(monkeypatch):
	class FakeResponse:
		def raise_for_status(self):
			return None

		def json(self):
			return {"response": "{not-json", "done": True, "done_reason": "stop"}

	monkeypatch.setattr("backend.app.invoice_reader.requests.post", lambda *args, **kwargs: FakeResponse())
	with pytest.raises(LLMUnavailable, match="schema-invalid") as exc_info:
		OllamaInvoiceLLM().extract([PageText(1, "synthetic invoice", 1.0)])
	assert exc_info.value.category == "schema_invalid"


def test_ollama_missing_fields_are_rejected(monkeypatch):
	missing_invoice_number = sample_compact_extraction().model_dump()
	del missing_invoice_number["invoice_number"]

	class FakeResponse:
		def raise_for_status(self):
			return None

		def json(self):
			return {"response": json.dumps(missing_invoice_number), "done": True, "done_reason": "stop"}

	monkeypatch.setattr("backend.app.invoice_reader.requests.post", lambda *args, **kwargs: FakeResponse())
	with pytest.raises(LLMUnavailable, match="schema-invalid") as exc_info:
		OllamaInvoiceLLM().extract([PageText(1, "synthetic invoice", 1.0)])
	assert exc_info.value.category == "schema_invalid"


def test_ollama_timeout_and_unavailable_are_safe(monkeypatch):
	llm = OllamaInvoiceLLM()
	monkeypatch.setattr("backend.app.invoice_reader.requests.post", lambda *args, **kwargs: (_ for _ in ()).throw(requests.Timeout()))
	with pytest.raises(LLMUnavailable, match="timed out") as timeout_exc:
		llm.extract([PageText(1, "synthetic invoice", 1.0)])
	assert timeout_exc.value.category == "timeout"

	monkeypatch.setattr("backend.app.invoice_reader.requests.post", lambda *args, **kwargs: (_ for _ in ()).throw(requests.ConnectionError()))
	with pytest.raises(LLMUnavailable, match="unavailable") as conn_exc:
		llm.extract([PageText(1, "synthetic invoice", 1.0)])
	assert conn_exc.value.category == "connection_error"


def test_ollama_calls_are_serialized(monkeypatch):
	llm = OllamaInvoiceLLM()
	active = 0
	max_active = 0
	guard = threading.Lock()

	class FakeResponse:
		def raise_for_status(self):
			return None

		def json(self):
			return {"response": sample_compact_extraction().model_dump_json(), "done": True, "done_reason": "stop"}

	def fake_post(*args, **kwargs):
		nonlocal active, max_active
		with guard:
			active += 1
			max_active = max(max_active, active)
		try:
			time.sleep(0.02)
			return FakeResponse()
		finally:
			with guard:
				active -= 1

	monkeypatch.setattr("backend.app.invoice_reader.requests.post", fake_post)
	threads = [threading.Thread(target=llm.extract, args=([PageText(1, "invoice", 1.0)],)) for _ in range(2)]
	for thread in threads:
		thread.start()
	for thread in threads:
		thread.join()
	assert max_active == 1


def test_document_preview_and_review_do_not_change_stock(client, tmp_path):
	client.app.state.invoice_llm = StubInvoiceLLM()
	with client.app.state.TestingSessionLocal() as session:
		session.add(Product(sku="TEST-WIDGET-1", name="Test widget", stock_quantity=8, unit_price=5.0))
		session.commit()

	_, image_bytes = make_invoice_image()
	response = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice.png", image_bytes, "image/png")},
	)
	assert response.status_code == 200
	preview = response.json()
	upload_path = next(client.app.state.upload_dir.iterdir())
	assert preview["reviewed"] is False
	assert preview["can_approve"] is False
	assert preview["extraction"]["line_items"][0]["sku"] == "TEST-WIDGET-1"

	reviewed = client.put(
		f"/invoices/documents/{preview['document_id']}/review",
		json={"extraction": preview["extraction"]},
	)
	assert reviewed.status_code == 200
	assert reviewed.json()["reviewed"] is True
	assert reviewed.json()["can_approve"] is True

	invalid_extraction = {
		**preview["extraction"],
		"invoice_number": None,
	}
	invalid_review = client.put(
		f"/invoices/documents/{preview['document_id']}/review",
		json={"extraction": invalid_extraction},
	)
	assert invalid_review.status_code == 200
	assert invalid_review.json()["can_approve"] is False
	assert client.post("/invoices/OCR-TEST-INV-1/approve").status_code == 404

	reviewed = client.put(
		f"/invoices/documents/{preview['document_id']}/review",
		json={"extraction": preview["extraction"]},
	)
	assert reviewed.status_code == 200
	assert reviewed.json()["can_approve"] is True

	with client.app.state.TestingSessionLocal() as session:
		product = session.scalar(select(Product).where(Product.sku == "TEST-WIDGET-1"))
		assert product.stock_quantity == 8

	approved = client.post("/invoices/OCR-TEST-INV-1/approve")
	assert approved.status_code == 200
	with client.app.state.TestingSessionLocal() as session:
		product = session.scalar(select(Product).where(Product.sku == "TEST-WIDGET-1"))
		assert product.stock_quantity == 10
	assert not upload_path.exists()


def test_document_upload_rejects_bad_type_and_missing_llm(client, monkeypatch):
	monkeypatch.setattr("backend.app.main.configured_llm", lambda: None)
	invalid = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice.txt", b"not an invoice", "text/plain")},
	)
	assert invalid.status_code == 400

	missing_provider = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice.pdf", make_pdf(), "application/pdf")},
	)
	assert missing_provider.status_code == 503
	assert missing_provider.json()["detail"] == "Structured invoice extraction is unavailable."
	assert list(client.app.state.upload_dir.iterdir()) == []


def test_low_memory_fails_before_ocr_and_cleans_upload(client, monkeypatch):
	client.app.state.invoice_llm = StubInvoiceLLM()
	monkeypatch.setattr("backend.app.invoice_reader.available_memory_bytes", lambda: 512 * 1024**2)
	monkeypatch.setattr(
		"backend.app.invoice_reader.extract_document_text",
		lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("OCR must not run under memory pressure")),
	)
	response = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice.pdf", make_pdf(), "application/pdf")},
	)
	assert response.status_code == 503
	assert "insufficient available ram" in response.json()["detail"].lower()
	assert "1 gib" in response.json()["detail"].lower()
	assert list(client.app.state.upload_dir.iterdir()) == []


def test_jpg_invoice_upload_and_ocr_workflow(client):
	client.app.state.invoice_llm = StubInvoiceLLM()
	with client.app.state.TestingSessionLocal() as session:
		session.add(Product(sku="TEST-WIDGET-1", name="Test widget", stock_quantity=3, unit_price=5.0))
		session.commit()

	image, jpg_bytes = make_invoice_image(image_format="JPEG")
	image.close()
	preview = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice.jpg", jpg_bytes, "image/jpeg")},
	)
	assert preview.status_code == 200
	body = preview.json()
	assert body["media_type"] == "image/jpeg"
	assert body["ocr_confidence"] > 0
	assert body["can_approve"] is False

	reviewed = client.put(
		f"/invoices/documents/{body['document_id']}/review",
		json={"extraction": body["extraction"]},
	)
	assert reviewed.status_code == 200
	assert reviewed.json()["can_approve"] is True

	approved = client.post("/invoices/OCR-TEST-INV-1/approve")
	assert approved.status_code == 200
	assert list(client.app.state.upload_dir.iterdir()) == []


def test_digital_pdf_end_to_end_multi_product_workflow(client):
	item1 = ExtractedLineItem(
		product_name="Ceiling Fan",
		product_name_confidence=0.98,
		sku="FAN-001",
		sku_confidence=0.99,
		quantity=5,
		quantity_confidence=0.99,
		unit_price=1000.0,
		unit_price_confidence=0.99,
		tax_percent=18.0,
		tax_percent_confidence=0.96,
		tax_amount=900.0,
		tax_amount_confidence=0.96,
		line_total=5900.0,
		line_total_confidence=0.99,
		confidence=0.98,
		page_number=1,
	)
	item2 = ExtractedLineItem(
		product_name="Mixer Grinder",
		product_name_confidence=0.97,
		sku="MIX-002",
		sku_confidence=0.99,
		quantity=2,
		quantity_confidence=0.99,
		unit_price=2500.0,
		unit_price_confidence=0.99,
		tax_percent=18.0,
		tax_percent_confidence=0.95,
		tax_amount=900.0,
		tax_amount_confidence=0.95,
		line_total=5900.0,
		line_total_confidence=0.99,
		confidence=0.97,
		page_number=1,
	)
	multi_extraction = InvoiceExtraction(
		supplier_name="Demo Electronics Supplier",
		supplier_confidence=0.99,
		invoice_number="MULTI-PDF-2026-01",
		invoice_number_confidence=0.99,
		invoice_date="2026-12-10",
		invoice_date_confidence=0.99,
		due_date=None,
		due_date_confidence=0.0,
		currency="INR",
		currency_confidence=0.99,
		subtotal=10000.0,
		subtotal_confidence=0.99,
		tax_total=1800.0,
		tax_total_confidence=0.99,
		grand_total=11800.0,
		grand_total_confidence=0.99,
		line_items=[item1, item2],
		confidence=0.98,
		page_numbers=[1],
	)

	class MultiStubLLM:
		def extract(self, pages: list[PageText]) -> InvoiceExtraction:
			return multi_extraction

	client.app.state.invoice_llm = MultiStubLLM()
	with client.app.state.TestingSessionLocal() as session:
		session.add_all([
			Product(sku="FAN-001", name="Ceiling Fan", stock_quantity=10, unit_price=950.0),
			Product(sku="MIX-002", name="Mixer Grinder", stock_quantity=4, unit_price=2400.0),
		])
		session.commit()

	pdf_bytes = make_pdf(
		"Demo Electronics Supplier\nINVOICE: MULTI-PDF-2026-01\nDATE: 2026-12-10\n"
		"FAN-001 Ceiling Fan Qty 5 Rate 1000 GST 18%\nMIX-002 Mixer Grinder Qty 2 Rate 2500 GST 18%"
	)
	preview = client.post(
		"/invoices/documents/preview",
		files={"file": ("multi.pdf", pdf_bytes, "application/pdf")},
	)
	assert preview.status_code == 200
	body = preview.json()
	assert body["issues"] == []
	assert body["can_approve"] is False

	with client.app.state.TestingSessionLocal() as session:
		assert session.scalar(select(Product).where(Product.sku == "FAN-001")).stock_quantity == 10
		assert session.scalar(select(Product).where(Product.sku == "MIX-002")).stock_quantity == 4

	reviewed = client.put(
		f"/invoices/documents/{body['document_id']}/review",
		json={"extraction": body["extraction"]},
	)
	assert reviewed.status_code == 200
	assert reviewed.json()["can_approve"] is True

	approved = client.post("/invoices/MULTI-PDF-2026-01/approve")
	assert approved.status_code == 200
	assert approved.json()["updated_products"] == 2

	with client.app.state.TestingSessionLocal() as session:
		fan = session.scalar(select(Product).where(Product.sku == "FAN-001"))
		mix = session.scalar(select(Product).where(Product.sku == "MIX-002"))
		assert fan.stock_quantity == 15
		assert fan.unit_price == 1000.0
		assert mix.stock_quantity == 6
		assert mix.unit_price == 2500.0
		items = session.scalars(select(InvoiceItem)).all()
		assert len(items) == 2
		audit = session.scalar(select(AuditLog))
		assert audit is not None
		assert "FAN-001:+5" in audit.details
		assert "MIX-002:+2" in audit.details
	assert list(client.app.state.upload_dir.iterdir()) == []


def test_unknown_product_and_name_match_suggestion(client):
	with client.app.state.TestingSessionLocal() as session:
		session.add(Product(sku="FAN-001", name="Ceiling Fan", stock_quantity=5, unit_price=2000.0))
		session.commit()
		extraction = sample_extraction().model_copy(
			update={
				"line_items": [
					sample_extraction().line_items[0].model_copy(
						update={"sku": "WRONG-FAN", "product_name": "Ceiling Fan"}
					)
				]
			}
		)
		issues = validate_extraction(extraction, session, 0.99)
	messages = [issue.message for issue in issues]
	assert any("Unknown SKU 'WRONG-FAN'" in m and "FAN-001" in m for m in messages)


def test_empty_line_items_flagged_without_crash(client):
	extraction = sample_extraction().model_copy(update={"line_items": []})
	with client.app.state.TestingSessionLocal() as session:
		issues = validate_extraction(extraction, session, 0.99)
	assert any("no extracted line items" in issue.message for issue in issues)


def test_incorrect_subtotal_and_gst_tax_flagged(client):
	with client.app.state.TestingSessionLocal() as session:
		session.add(Product(sku="TEST-WIDGET-1", name="Test widget", stock_quantity=5, unit_price=5.0))
		session.commit()
		bad_item = sample_extraction().line_items[0].model_copy(
			update={"tax_amount": 3.0, "line_total": 13.0}
		)
		extraction = sample_extraction().model_copy(
			update={
				"subtotal": 20.0,
				"tax_total": 2.0,
				"grand_total": 13.0,
				"line_items": [bad_item],
			}
		)
		issues = validate_extraction(extraction, session, 0.99)
	messages = [issue.message for issue in issues]
	assert any("Tax amount does not match" in m for m in messages)
	assert any("Subtotal does not match" in m for m in messages)
	assert any("Tax total does not match" in m for m in messages)


def test_low_confidence_blocks_until_human_review(client):
	client.app.state.invoice_llm = StubInvoiceLLM()
	with client.app.state.TestingSessionLocal() as session:
		session.add(Product(sku="TEST-WIDGET-1", name="Test widget", stock_quantity=2, unit_price=5.0))
		session.commit()

	low_conf_extraction = sample_extraction("LOW-CONF-1").model_copy(
		update={"supplier_confidence": 0.4}
	)

	class LowConfLLM:
		def extract(self, pages: list[PageText]) -> InvoiceExtraction:
			return low_conf_extraction

	client.app.state.invoice_llm = LowConfLLM()
	preview = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice.pdf", make_pdf(), "application/pdf")},
	)
	assert preview.status_code == 200
	body = preview.json()
	assert any("Low-confidence extraction: supplier_name" in i["message"] for i in body["issues"])
	assert client.post("/invoices/LOW-CONF-1/approve").status_code == 404

	reviewed = client.put(
		f"/invoices/documents/{body['document_id']}/review",
		json={"extraction": body["extraction"]},
	)
	assert reviewed.status_code == 200
	assert reviewed.json()["can_approve"] is True
	assert client.post("/invoices/LOW-CONF-1/approve").status_code == 200


def test_duplicate_invoice_blocked_on_document_review_and_approval(client):
	client.app.state.invoice_llm = StubInvoiceLLM()
	with client.app.state.TestingSessionLocal() as session:
		session.add(Product(sku="TEST-WIDGET-1", name="Test widget", stock_quantity=4, unit_price=5.0))
		session.add(
			Invoice(
				invoice_no="OCR-TEST-INV-1",
				supplier="Existing Supplier",
				invoice_date="2026-12-09",
				status="APPROVED",
			)
		)
		session.commit()

	preview = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice.pdf", make_pdf(), "application/pdf")},
	)
	assert preview.status_code == 200
	body = preview.json()
	assert any("already been processed" in i["message"] for i in body["issues"])

	reviewed = client.put(
		f"/invoices/documents/{body['document_id']}/review",
		json={"extraction": body["extraction"]},
	)
	assert reviewed.status_code == 200
	assert reviewed.json()["can_approve"] is False
	assert client.post("/invoices/OCR-TEST-INV-1/approve").status_code == 409


def test_ollama_connection_error_during_preview_cleans_upload(client, monkeypatch):
	client.app.state.invoice_llm = OllamaInvoiceLLM()
	monkeypatch.setattr(
		"backend.app.invoice_reader.requests.post",
		lambda *args, **kwargs: (_ for _ in ()).throw(requests.ConnectionError("offline")),
	)
	response = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice.pdf", make_pdf(), "application/pdf")},
	)
	assert response.status_code == 503
	assert "ollama" in response.json()["detail"].lower()
	assert "could not be reached" in response.json()["detail"].lower()
	assert list(client.app.state.upload_dir.iterdir()) == []


def test_context_limit_exceeded_returns_review_required_and_cleans_upload(client):
	client.app.state.invoice_llm = OllamaInvoiceLLM(num_ctx=512, num_predict=256)
	document = fitz.open()
	for page_idx in range(4):
		page = document.new_page()
		chunk = "\n".join(
			f"ITEM-{page_idx}-{i:02d} Synthetic Line Description Qty 1 Price 10.00"
			for i in range(25)
		)
		page.insert_textbox(fitz.Rect(30, 30, 560, 760), chunk, fontsize=11)
	long_pdf_bytes = document.tobytes()
	document.close()

	response = client.post(
		"/invoices/documents/preview",
		files={"file": ("long.pdf", long_pdf_bytes, "application/pdf")},
	)
	assert response.status_code == 422
	assert "Review required" in response.json()["detail"]
	assert list(client.app.state.upload_dir.iterdir()) == []


def test_oversized_pdf_page_handled_safely(tmp_path):
	_, image_bytes = make_invoice_image()
	document = fitz.open()
	page = document.new_page(width=3000, height=3000)
	page.insert_image(page.rect, stream=image_bytes)
	scaled_pdf = document.tobytes()
	document.close()

	uploaded = store_upload("large_page.pdf", "application/pdf", scaled_pdf, tmp_path)
	seen_sizes = []

	class InspectOCR:
		def extract(self, image: Image.Image) -> tuple[str, float]:
			seen_sizes.append(image.size)
			return "INVOICE NO: SCALED-1", 0.9

	pages = extract_document_text(uploaded, ocr_provider=InspectOCR())
	assert len(pages) == 1
	assert seen_sizes[0][0] <= MAX_RENDERED_PAGE_DIMENSION
	assert seen_sizes[0][1] <= MAX_RENDERED_PAGE_DIMENSION
	assert seen_sizes[0][0] * seen_sizes[0][1] <= MAX_RENDERED_PAGE_PIXELS

	extreme_doc = fitz.open()
	extreme_doc.new_page(width=MAX_PDF_PAGE_POINTS + 100, height=MAX_PDF_PAGE_POINTS + 100)
	extreme_pdf = extreme_doc.tobytes()
	extreme_doc.close()
	extreme_upload = store_upload("extreme.pdf", "application/pdf", extreme_pdf, tmp_path)
	with pytest.raises(DocumentInputError, match="safe rendering limit"):
		extract_document_text(extreme_upload, ocr_provider=InspectOCR())


def test_discard_document_and_ttl_cleanup(client, monkeypatch):
	client.app.state.invoice_llm = StubInvoiceLLM()
	preview = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice.pdf", make_pdf(), "application/pdf")},
	)
	assert preview.status_code == 200
	document_id = preview.json()["document_id"]
	assert len(list(client.app.state.upload_dir.iterdir())) == 1

	discarded = client.delete(f"/invoices/documents/{document_id}")
	assert discarded.status_code == 200
	assert discarded.json() == {"status": "discarded", "document_id": document_id}
	assert list(client.app.state.upload_dir.iterdir()) == []

	second = client.post(
		"/invoices/documents/preview",
		files={"file": ("invoice2.pdf", make_pdf(), "application/pdf")},
	)
	assert second.status_code == 200
	assert len(list(client.app.state.upload_dir.iterdir())) == 1

	from backend.app import main as main_module

	monkeypatch.setattr(main_module, "monotonic", lambda: 10**9)
	main_module._expire_pending_documents()
	assert list(client.app.state.upload_dir.iterdir()) == []


def test_memory_guard_boundary(monkeypatch):
	import backend.app.invoice_reader as ir

	monkeypatch.setattr(ir, "available_memory_bytes", lambda: 1024**3 - 1)
	with pytest.raises(LLMUnavailable, match="Insufficient available memory"):
		ensure_memory_headroom()

	monkeypatch.setattr(ir, "available_memory_bytes", lambda: 1024**3)
	ensure_memory_headroom()


def test_oversized_image_downscaled_and_closed_during_ocr(tmp_path):
	large_image = Image.new("RGBA", (3200, 3200), (255, 255, 255, 255))
	output = io.BytesIO()
	large_image.save(output, format="PNG")
	large_image.close()

	uploaded = store_upload("oversized.png", "image/png", output.getvalue(), tmp_path)
	seen = []

	class InspectOCR:
		def extract(self, image: Image.Image) -> tuple[str, float]:
			seen.append((image.mode, image.size))
			return "INVOICE NO: IMG-RESIZED-1", 0.92

	pages = extract_document_text(uploaded, ocr_provider=InspectOCR())
	assert len(pages) == 1
	assert seen[0][0] == "RGB"
	assert max(seen[0][1]) <= MAX_RENDERED_PAGE_DIMENSION
	assert seen[0][1][0] * seen[0][1][1] <= MAX_RENDERED_PAGE_PIXELS


def test_upload_size_limits_return_413_and_clean_up(client):
	oversize_pdf = b"%PDF-" + (b"0" * (10 * 1024 * 1024 + 10))
	doc_resp = client.post(
		"/invoices/documents/preview",
		files={"file": ("huge.pdf", oversize_pdf, "application/pdf")},
	)
	assert doc_resp.status_code == 413
	assert "10 MB" in doc_resp.json()["detail"]
	assert list(client.app.state.upload_dir.iterdir()) == []

	oversize_csv = b"invoice_no,supplier,invoice_date,sku,product_name,quantity,unit_price\n" + (
		b"0" * (5 * 1024 * 1024 + 10)
	)
	csv_resp = client.post(
		"/invoices/preview",
		files={"file": ("huge.csv", oversize_csv, "text/csv")},
	)
	assert csv_resp.status_code == 413
	assert "5 MB" in csv_resp.json()["detail"]


def test_compact_json_mapping_preserves_values_and_null_confidences():
	compact = CompactInvoiceExtraction(
		supplier_name="Demo Supplier",
		invoice_number=None,
		invoice_date="2026-12-10",
		due_date=None,
		currency="INR",
		subtotal=2350.0,
		tax_total=None,
		grand_total=2350.0,
		line_items=[
			CompactLineItem(
				product_name="Ceiling Fan",
				sku="FAN-001",
				quantity=1,
				unit_price=2350.0,
				tax_percent=None,
				tax_amount=None,
				line_total=2350.0,
				confidence=0.87,
				page_number=1,
			)
		],
		confidence=0.91,
		page_numbers=[1],
	)
	expanded = compact.to_invoice_extraction()
	assert isinstance(expanded, InvoiceExtraction)
	assert expanded.supplier_name == "Demo Supplier"
	assert expanded.supplier_confidence == 0.91
	assert expanded.invoice_number is None
	assert expanded.invoice_number_confidence == 0.0
	assert expanded.due_date is None
	assert expanded.due_date_confidence == 0.0
	assert expanded.tax_total is None
	assert expanded.tax_total_confidence == 0.0
	assert expanded.line_items[0].tax_percent is None
	assert expanded.line_items[0].tax_percent_confidence == 0.0
	assert expanded.line_items[0].sku_confidence == 0.87


def test_ollama_truncation_done_reason_length_is_rejected(client, monkeypatch, caplog):
	class TruncatedResponse:
		def raise_for_status(self):
			return None

		def json(self):
			return {
				"response": '{"supplier_name":"Demo Supplier","invoice_number":"INV-1"',
				"done": True,
				"done_reason": "length",
			}

	client.app.state.invoice_llm = OllamaInvoiceLLM()
	monkeypatch.setattr(
		"backend.app.invoice_reader.requests.post",
		lambda *args, **kwargs: TruncatedResponse(),
	)
	with pytest.raises(LLMUnavailable, match="truncated") as exc_info:
		client.app.state.invoice_llm.extract([PageText(1, "SECRET_INVOICE_LINE_TEXT", 1.0)])
	assert exc_info.value.category == "output_truncated"

	caplog.clear()
	with caplog.at_level("WARNING", logger="stockpilot.api"):
		response = client.post(
			"/invoices/documents/preview",
			files={"file": ("invoice.pdf", make_pdf("SECRET_INVOICE_LINE_TEXT"), "application/pdf")},
		)
	assert response.status_code == 503
	assert "truncated" in response.json()["detail"].lower()
	assert list(client.app.state.upload_dir.iterdir()) == []
	log_text = "\n".join(rec.getMessage() for rec in caplog.records)
	assert "category=output_truncated" in log_text
	assert "SECRET_INVOICE_LINE_TEXT" not in log_text


def test_ollama_error_categories_and_sanitized_logging(client, monkeypatch, caplog):
	import backend.app.invoice_reader as ir

	# 1. memory_blocked
	monkeypatch.setattr(ir, "available_memory_bytes", lambda: 512 * 1024**2)
	with pytest.raises(LLMUnavailable) as mem_exc:
		ir.ensure_memory_headroom()
	assert mem_exc.value.category == "memory_blocked"

	monkeypatch.setattr(ir, "available_memory_bytes", lambda: 2 * 1024**3)
	client.app.state.invoice_llm = OllamaInvoiceLLM()

	# 2. model_unavailable (HTTP error / error field)
	class ErrorPayload:
		def raise_for_status(self):
			return None

		def json(self):
			return {"error": "model 'qwen2.5:1.5b' not found"}

	monkeypatch.setattr(
		"backend.app.invoice_reader.requests.post",
		lambda *args, **kwargs: ErrorPayload(),
	)
	with pytest.raises(LLMUnavailable) as model_exc:
		client.app.state.invoice_llm.extract([PageText(1, "invoice", 1.0)])
	assert model_exc.value.category == "model_unavailable"

	# Verify backend logs sanitized category without invoice contents
	caplog.clear()
	with caplog.at_level("WARNING", logger="stockpilot.api"):
		resp = client.post(
			"/invoices/documents/preview",
			files={"file": ("invoice.pdf", make_pdf("CONFIDENTIAL_SUPPLIER_DATA"), "application/pdf")},
		)
	assert resp.status_code == 503
	log_text = "\n".join(rec.getMessage() for rec in caplog.records)
	assert "category=model_unavailable" in log_text
	assert "CONFIDENTIAL_SUPPLIER_DATA" not in log_text


def test_compact_multi_item_invoice_extraction_and_read_only(client, monkeypatch):
	compact = CompactInvoiceExtraction(
		supplier_name="Demo Electronics Supplier",
		invoice_number="DEMO-COMPACT-3",
		invoice_date="2026-12-10",
		due_date=None,
		currency="INR",
		subtotal=45850.0,
		tax_total=8253.0,
		grand_total=54103.0,
		line_items=[
			CompactLineItem(
				product_name="Ceiling Fan",
				sku="FAN-001",
				quantity=5,
				unit_price=2350.0,
				tax_percent=18.0,
				tax_amount=2115.0,
				line_total=13865.0,
				confidence=0.95,
				page_number=1,
			),
			CompactLineItem(
				product_name="Mixer Grinder",
				sku="MIX-002",
				quantity=3,
				unit_price=3100.0,
				tax_percent=18.0,
				tax_amount=1674.0,
				line_total=10974.0,
				confidence=0.94,
				page_number=1,
			),
			CompactLineItem(
				product_name="LED Television 32 inch",
				sku="TV-003",
				quantity=2,
				unit_price=12400.0,
				tax_percent=18.0,
				tax_amount=4464.0,
				line_total=29264.0,
				confidence=0.93,
				page_number=1,
			),
		],
		confidence=0.95,
		page_numbers=[1],
	)

	class MultiResponse:
		def raise_for_status(self):
			return None

		def json(self):
			return {"response": compact.model_dump_json(), "done": True, "done_reason": "stop"}

	with client.app.state.TestingSessionLocal() as session:
		session.add_all([
			Product(sku="FAN-001", name="Ceiling Fan", stock_quantity=10, unit_price=2350.0),
			Product(sku="MIX-002", name="Mixer Grinder", stock_quantity=5, unit_price=3100.0),
			Product(sku="TV-003", name="LED Television 32 inch", stock_quantity=4, unit_price=12400.0),
		])
		session.commit()

	client.app.state.invoice_llm = OllamaInvoiceLLM()
	monkeypatch.setattr(
		"backend.app.invoice_reader.requests.post",
		lambda *args, **kwargs: MultiResponse(),
	)

	preview = client.post(
		"/invoices/documents/preview",
		files={"file": ("multi3.pdf", make_pdf("Demo Electronics Supplier 3 items"), "application/pdf")},
	)
	assert preview.status_code == 200
	body = preview.json()
	assert body["issues"] == []
	assert body["can_approve"] is False
	assert len(body["extraction"]["line_items"]) == 3

	with client.app.state.TestingSessionLocal() as session:
		assert session.scalar(select(Product).where(Product.sku == "FAN-001")).stock_quantity == 10
		assert session.scalar(select(Product).where(Product.sku == "MIX-002")).stock_quantity == 5
		assert session.scalar(select(Product).where(Product.sku == "TV-003")).stock_quantity == 4
		assert session.scalar(select(Invoice)) is None
		assert session.scalar(select(AuditLog)) is None


@pytest.mark.parametrize(
	("category", "expected_substrings"),
	[
		("memory_blocked", ["insufficient available ram", "1 gib"]),
		("connection_error", ["ollama", "could not be reached"]),
		("timeout", ["timed out"]),
		("schema_invalid", ["malformed or incomplete"]),
		("output_truncated", ["truncated", "manual review"]),
		("model_unavailable", ["structured invoice extraction is unavailable."]),
		("unexpected_category", ["structured invoice extraction is unavailable."]),
	],
)
def test_llm_unavailable_categories_map_to_sanitized_503_details(client, caplog, category, expected_substrings):
	from backend.app.main import LLM_ERROR_DETAILS

	class CategoryFailingLLM:
		def extract(self, pages):
			raise LLMUnavailable(
				"internal trace with mysql://user:secret@localhost/db SENSITIVE_INVOICE_SECRET_TOKEN",
				category=category,
			)

	client.app.state.invoice_llm = CategoryFailingLLM()
	caplog.clear()
	with caplog.at_level("WARNING", logger="stockpilot.api"):
		response = client.post(
			"/invoices/documents/preview",
			files={"file": ("invoice.pdf", make_pdf("SENSITIVE_INVOICE_SECRET_TOKEN"), "application/pdf")},
		)

	assert response.status_code == 503
	detail = response.json()["detail"]
	expected_detail = LLM_ERROR_DETAILS.get(category, LLM_ERROR_DETAILS["model_unavailable"])
	assert detail == expected_detail
	for expected in expected_substrings:
		assert expected in detail.lower()
	assert "SENSITIVE_INVOICE_SECRET_TOKEN" not in detail
	assert "mysql://" not in detail
	assert "Traceback" not in detail
	log_text = "\n".join(rec.getMessage() for rec in caplog.records)
	assert f"category={category}" in log_text
	assert "SENSITIVE_INVOICE_SECRET_TOKEN" not in log_text
	assert "mysql://" not in log_text
	assert list(client.app.state.upload_dir.iterdir()) == []


