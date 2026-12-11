import logging
import os
import threading
from contextlib import asynccontextmanager
from time import monotonic

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sqlalchemy import desc, func, or_, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from .agents import execute_approved_invoice, invoice_reader_agent, validation_agent
from .database import get_db, initialize_database
from .invoice_reader import (
    DocumentInputError,
    DocumentReviewRequiredError,
    DocumentTooLargeError,
    LLMUnavailable,
    InvoiceLLM,
    OCRProvider,
    OCRUnavailable,
    StoredUpload,
    configured_llm,
    extract_invoice_document,
    store_upload_stream,
    validate_extraction,
)
from .models import AuditLog, Invoice, InvoiceItem, Product
from .schemas import (
    ApprovalResponse,
    AuditPage,
    DemoProductSeedResponse,
    HealthResponse,
    InvoiceLineInput,
    InvoicePage,
    InvoicePreviewResponse,
    DocumentPreviewResponse,
    DocumentReviewRequest,
    ProductCreate,
    ProductPage,
    ProductResponse,
    ProductUpdate,
)

logger = logging.getLogger("stockpilot.api")
MAX_INVOICE_BYTES = 5 * 1024 * 1024
DEMO_PRODUCTS = (
    ("FAN-001", "Ceiling Fan", 10, 2350.0),
    ("MIX-002", "Mixer Grinder", 5, 3100.0),
    ("TV-003", "LED Television 32 inch", 4, 12400.0),
)
pending_previews: dict[str, dict] = {}
pending_documents: dict[str, dict] = {}
PENDING_DOCUMENT_TTL_SECONDS = 30 * 60
_pending_state_lock = threading.Lock()
LLM_ERROR_DETAILS: dict[str, str] = {
    "memory_blocked": (
        "Insufficient available RAM (below the 1 GiB safety guard) for local AI extraction. "
        "Close unused applications and retry, or upload a CSV invoice instead."
    ),
    "connection_error": (
        "Local Ollama extraction service could not be reached. "
        "Ensure Ollama is running locally and retry."
    ),
    "timeout": "Local AI extraction timed out before completing; please retry or review manually.",
    "output_truncated": (
        "Structured invoice extraction output was truncated; "
        "manual review or splitting the invoice is required."
    ),
    "schema_invalid": (
        "Local AI extraction returned malformed or incomplete invoice data; "
        "manual review or CSV upload is required."
    ),
    "model_unavailable": "Structured invoice extraction is unavailable.",
}


def _remove_document_upload(document: dict):
    try:
        document["upload"].path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Invoice upload cleanup failed (%s)", type(exc).__name__)


def _expire_pending_documents():
    now = monotonic()
    with _pending_state_lock:
        expired_ids = [
            document_id
            for document_id, document in pending_documents.items()
            if now - document["created_at"] > PENDING_DOCUMENT_TTL_SECONDS
        ]
        for document_id in expired_ids:
            document = pending_documents.pop(document_id)
            _remove_document_upload(document)
            invoice_no = document.get("staged_invoice_no")
            preview = pending_previews.get(invoice_no) if invoice_no else None
            if preview and preview.get("document_id") == document_id:
                pending_previews.pop(invoice_no, None)


def _database_error_code(exc: Exception) -> int | None:
    original = getattr(exc, "orig", None)
    args = getattr(original, "args", ())
    return args[0] if args and isinstance(args[0], int) else None


def _ensure_single_worker():
    concurrency = os.getenv("WEB_CONCURRENCY")
    if concurrency is None or not concurrency.strip():
        return
    try:
        workers = int(concurrency)
    except ValueError as exc:
        raise RuntimeError("WEB_CONCURRENCY must be set to 1.") from exc
    if workers != 1:
        raise RuntimeError("StockPilot AI requires a single backend worker (WEB_CONCURRENCY=1).")


def create_app(initialize_schema: bool = True) -> FastAPI:
    _ensure_single_worker()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if initialize_schema:
            try:
                initialize_database()
                api.state.database_ready = True
            except Exception as exc:
                api.state.database_ready = False
                logger.error("Database initialization failed (%s)", type(exc).__name__)
        yield

    api = FastAPI(
        title="StockPilot AI",
        version="0.2.0",
        description="Invoice-to-inventory autopilot with human approval.",
        lifespan=lifespan,
    )
    api.state.database_ready = not initialize_schema
    api.state.invoice_llm = None
    api.state.ocr_provider = None

    @api.exception_handler(RequestValidationError)
    async def request_validation_handler(_: Request, exc: RequestValidationError):
        errors = [
            {"loc": error.get("loc", []), "msg": error.get("msg", "Invalid input."), "type": error.get("type", "value_error")}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    @api.exception_handler(SQLAlchemyError)
    async def database_error_handler(_: Request, exc: SQLAlchemyError):
        logger.error(
            "Database operation failed (%s, code=%s)",
            type(exc).__name__,
            _database_error_code(exc),
        )
        return JSONResponse(status_code=503, content={"detail": "Database operation failed."})

    @api.exception_handler(Exception)
    async def unexpected_error_handler(_: Request, exc: Exception):
        logger.error("Unhandled API error (%s)", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    @api.get("/", include_in_schema=False)
    def root():
        return {"name": "StockPilot AI", "status": "running", "docs": "/docs"}

    @api.get("/health", response_model=HealthResponse)
    def health(db: Session = Depends(get_db)):
        if not api.state.database_ready:
            raise HTTPException(status_code=503, detail="Database is unavailable.")
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}

    @api.get("/products", response_model=ProductPage)
    def list_products(
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        q: str | None = Query(default=None, max_length=120),
        db: Session = Depends(get_db),
    ):
        query = select(Product)
        count_query = select(func.count()).select_from(Product)
        search = (q or "").strip().lower()
        if search:
            condition = or_(
                func.lower(Product.sku).contains(search),
                func.lower(Product.name).contains(search),
            )
            query = query.where(condition)
            count_query = count_query.where(condition)
        total = db.scalar(count_query) or 0
        products = db.scalars(
            query.order_by(Product.name, Product.id).offset(offset).limit(limit)
        ).all()
        return {"items": products, "total": total, "limit": limit, "offset": offset}

    @api.post("/products", response_model=ProductResponse, status_code=201)
    def create_product(payload: ProductCreate, db: Session = Depends(get_db)):
        try:
            with db.begin():
                existing = db.scalar(
                    select(Product.id).where(func.lower(Product.sku) == payload.sku.lower())
                )
                if existing is not None:
                    raise HTTPException(status_code=409, detail=f"Product SKU '{payload.sku}' already exists.")
                product = Product(
                    sku=payload.sku,
                    name=payload.name,
                    stock_quantity=payload.stock_quantity,
                    unit_price=payload.unit_price,
                )
                db.add(product)
                db.flush()
                db.add(
                    AuditLog(
                        event="PRODUCT_CREATED",
                        entity=product.sku,
                        details=(
                            f"Name={product.name}; stock={product.stock_quantity}; "
                            f"unit_price={product.unit_price:.2f}"
                        ),
                    )
                )
                db.flush()
                db.refresh(product)
                return product
        except IntegrityError as exc:
            raise HTTPException(status_code=409, detail=f"Product SKU '{payload.sku}' already exists.") from exc

    @api.put("/products/{product_id}", response_model=ProductResponse)
    def update_product(product_id: int, payload: ProductUpdate, db: Session = Depends(get_db)):
        try:
            with db.begin():
                product = db.get(Product, product_id)
                if product is None:
                    raise HTTPException(status_code=404, detail="Product not found.")
                conflict = db.scalar(
                    select(Product.id).where(
                        Product.id != product_id,
                        func.lower(Product.sku) == payload.sku.lower(),
                    )
                )
                if conflict is not None:
                    raise HTTPException(status_code=409, detail=f"Product SKU '{payload.sku}' already exists.")
                previous_stock = product.stock_quantity
                previous_price = product.unit_price
                product.sku = payload.sku
                product.name = payload.name
                product.stock_quantity = payload.stock_quantity
                product.unit_price = payload.unit_price
                db.add(
                    AuditLog(
                        event="PRODUCT_UPDATED",
                        entity=product.sku,
                        details=(
                            f"Name={product.name}; stock={previous_stock}->{product.stock_quantity}; "
                            f"unit_price={previous_price:.2f}->{product.unit_price:.2f}"
                        ),
                    )
                )
                db.flush()
                db.refresh(product)
                return product
        except IntegrityError as exc:
            raise HTTPException(status_code=409, detail=f"Product SKU '{payload.sku}' already exists.") from exc

    @api.post("/products/demo-seed", response_model=DemoProductSeedResponse)
    def register_demo_products(db: Session = Depends(get_db)):
        """User-triggered registration of demonstration products without overwriting existing rows."""
        created: list[Product] = []
        skipped_skus: list[str] = []
        try:
            with db.begin():
                for sku, name, stock_quantity, unit_price in DEMO_PRODUCTS:
                    existing = db.scalar(
                        select(Product.id).where(func.lower(Product.sku) == sku.lower())
                    )
                    if existing is not None:
                        skipped_skus.append(sku)
                        continue
                    product = Product(
                        sku=sku,
                        name=name,
                        stock_quantity=stock_quantity,
                        unit_price=unit_price,
                    )
                    db.add(product)
                    db.flush()
                    created.append(product)
                if created:
                    created_summary = ", ".join(f"{item.sku} (stock={item.stock_quantity})" for item in created)
                    db.add(
                        AuditLog(
                            event="DEMO_PRODUCTS_REGISTERED",
                            entity="CATALOG",
                            details=f"Registered demo products: {created_summary}",
                        )
                    )
                    db.flush()
        except IntegrityError as exc:
            raise HTTPException(status_code=409, detail="One or more demo SKUs conflict with existing products.") from exc

        for product in created:
            db.refresh(product)
        if created and skipped_skus:
            message = f"Registered {len(created)} demo product(s); skipped existing SKU(s): {', '.join(skipped_skus)}."
        elif created:
            message = f"Registered {len(created)} demo product(s)."
        else:
            message = "All demonstration products are already registered."
        return {"created": created, "skipped_skus": skipped_skus, "message": message}

    @api.get("/invoices", response_model=InvoicePage)
    def list_invoices(
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(get_db),
    ):
        total = db.scalar(select(func.count()).select_from(Invoice)) or 0
        invoices = db.scalars(
            select(Invoice)
            .options(selectinload(Invoice.items))
            .order_by(desc(Invoice.id))
            .offset(offset)
            .limit(limit)
        ).all()
        serialized = [
            {
                "id": inv.id,
                "invoice_no": inv.invoice_no,
                "supplier": inv.supplier,
                "invoice_date": inv.invoice_date,
                "status": inv.status,
                "created_at": inv.created_at,
                "item_count": len(inv.items),
                "total_amount": round(sum(item.quantity * item.unit_price for item in inv.items), 2),
            }
            for inv in invoices
        ]
        return {"items": serialized, "total": total, "limit": limit, "offset": offset}

    @api.post("/invoices/preview", response_model=InvoicePreviewResponse)
    async def preview_invoice(file: UploadFile = File(...), db: Session = Depends(get_db)):
        try:
            content = await file.read(MAX_INVOICE_BYTES + 1)
        finally:
            await file.close()
        if len(content) > MAX_INVOICE_BYTES:
            del content
            raise HTTPException(status_code=413, detail="Invoice file exceeds the 5 MB limit.")
        try:
            raw_rows = invoice_reader_agent(content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            del content

        rows = []
        for row_number, row in enumerate(raw_rows, start=2):
            try:
                rows.append(InvoiceLineInput.model_validate(row).model_dump())
            except ValidationError as exc:
                details = [
                    {"loc": error.get("loc", []), "msg": error.get("msg", "Invalid input."), "type": error.get("type", "value_error")}
                    for error in exc.errors()
                ]
                raise HTTPException(
                    status_code=422,
                    detail={"row": row_number, "errors": details},
                ) from exc

        data = validation_agent(db, rows)
        with _pending_state_lock:
            pending_previews[data["invoice_no"]] = {"rows": rows}
        return {
            "preview_id": data["invoice_no"],
            "invoice_no": data["invoice_no"],
            "supplier": data["supplier"],
            "item_count": len(rows),
            "total_amount": data["total"],
            "issues": data["issues"],
            "can_approve": not data["issues"],
            "items": [
                {
                    "sku": row["sku"],
                    "product_name": row["product_name"],
                    "quantity": row["quantity"],
                    "unit_price": row["unit_price"],
                }
                for row in rows
            ],
        }

    @api.post("/invoices/documents/preview", response_model=DocumentPreviewResponse)
    async def preview_invoice_document(
        request: Request,
        file: UploadFile = File(...),
        db: Session = Depends(get_db),
    ):
        _expire_pending_documents()
        stored: StoredUpload | None = None
        try:
            try:
                await file.seek(0)
                stored = await run_in_threadpool(
                    store_upload_stream,
                    file.filename,
                    file.content_type,
                    file.file,
                    getattr(request.app.state, "upload_dir", None),
                )
            finally:
                await file.close()
            llm: InvoiceLLM | None = request.app.state.invoice_llm or configured_llm()
            if llm is None:
                raise LLMUnavailable("Local Ollama invoice provider is unavailable.", category="model_unavailable")
            ocr_provider: OCRProvider | None = getattr(request.app.state, "ocr_provider", None)
            pages, extraction = await run_in_threadpool(
                extract_invoice_document,
                stored,
                llm,
                ocr_provider,
            )
            ocr_confidence = sum(page.confidence for page in pages) / len(pages)
            page_confidence = [
                {"page_number": page.page_number, "confidence": page.confidence}
                for page in pages
            ]
            del pages
            issues = validate_extraction(extraction, db, ocr_confidence)
            with _pending_state_lock:
                pending_documents[stored.document_id] = {
                    "upload": stored,
                    "page_count": len(page_confidence),
                    "page_confidence": page_confidence,
                    "ocr_confidence": ocr_confidence,
                    "extraction": extraction,
                    "reviewed": False,
                    "created_at": monotonic(),
                    "staged_invoice_no": None,
                }
            return {
                "document_id": stored.document_id,
                "media_type": stored.media_type,
                "page_count": len(page_confidence),
                "ocr_confidence": ocr_confidence,
                "page_confidence": page_confidence,
                "extraction": extraction,
                "issues": issues,
                "can_approve": False,
                "reviewed": False,
            }
        except HTTPException:
            if stored is not None:
                stored.path.unlink(missing_ok=True)
            raise
        except DocumentTooLargeError as exc:
            if stored is not None:
                stored.path.unlink(missing_ok=True)
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except DocumentReviewRequiredError as exc:
            if stored is not None:
                stored.path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except DocumentInputError as exc:
            if stored is not None:
                stored.path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OCRUnavailable as exc:
            if stored is not None:
                stored.path.unlink(missing_ok=True)
            logger.warning("Invoice OCR failed (%s)", type(exc).__name__)
            raise HTTPException(status_code=503, detail="Invoice OCR is unavailable.") from exc
        except LLMUnavailable as exc:
            if stored is not None:
                stored.path.unlink(missing_ok=True)
            category = getattr(exc, "category", "model_unavailable")
            logger.warning("Invoice extraction provider failed (%s, category=%s)", type(exc).__name__, category)
            detail = LLM_ERROR_DETAILS.get(category, LLM_ERROR_DETAILS["model_unavailable"])
            raise HTTPException(status_code=503, detail=detail) from exc

    @api.put("/invoices/documents/{document_id}/review", response_model=DocumentPreviewResponse)
    def review_invoice_document(
        document_id: str,
        review: DocumentReviewRequest,
        db: Session = Depends(get_db),
    ):
        _expire_pending_documents()
        with _pending_state_lock:
            document = pending_documents.get(document_id)
            if document is None:
                raise HTTPException(status_code=404, detail="Document preview was not found or has expired.")
            ocr_confidence = document["ocr_confidence"]
            media_type = document["upload"].media_type
            page_count = document["page_count"]
            page_confidence = document["page_confidence"]

        extraction = review.extraction
        issues = validate_extraction(
            extraction,
            db,
            ocr_confidence,
            human_reviewed=True,
        )

        with _pending_state_lock:
            document = pending_documents.get(document_id)
            if document is None:
                raise HTTPException(status_code=404, detail="Document preview was not found or has expired.")
            previous_invoice_no = document.get("staged_invoice_no")
            previous_preview = pending_previews.get(previous_invoice_no) if previous_invoice_no else None
            if previous_preview and previous_preview.get("document_id") == document_id:
                pending_previews.pop(previous_invoice_no, None)
            document["staged_invoice_no"] = None
            document["extraction"] = extraction
            document["reviewed"] = True

            invoice_no = (extraction.invoice_number or "").strip()
            if not issues and invoice_no:
                rows = [
                    {
                        "invoice_no": invoice_no,
                        "supplier": (extraction.supplier_name or "").strip(),
                        "invoice_date": (extraction.invoice_date or "").strip(),
                        "sku": (item.sku or "").strip(),
                        "product_name": (item.product_name or "").strip(),
                        "quantity": (
                            str(int(item.quantity))
                            if item.quantity is not None and float(item.quantity).is_integer()
                            else ""
                        ),
                        "unit_price": str(item.unit_price) if item.unit_price is not None else "",
                    }
                    for item in extraction.line_items
                ]
                pending_previews[invoice_no] = {"rows": rows, "document_id": document_id}
                document["staged_invoice_no"] = invoice_no

        return {
            "document_id": document_id,
            "media_type": media_type,
            "page_count": page_count,
            "ocr_confidence": ocr_confidence,
            "page_confidence": page_confidence,
            "extraction": extraction,
            "issues": issues,
            "can_approve": not issues,
            "reviewed": True,
        }

    @api.delete("/invoices/documents/{document_id}")
    def discard_pending_document(document_id: str):
        _expire_pending_documents()
        with _pending_state_lock:
            document = pending_documents.pop(document_id, None)
            if document is None:
                raise HTTPException(status_code=404, detail="Document preview was not found or has expired.")
            staged_invoice_no = document.get("staged_invoice_no")
            if staged_invoice_no:
                staged_preview = pending_previews.get(staged_invoice_no)
                if staged_preview and staged_preview.get("document_id") == document_id:
                    pending_previews.pop(staged_invoice_no, None)
            _remove_document_upload(document)
        return {"status": "discarded", "document_id": document_id}

    @api.post("/invoices/{invoice_no}/approve", response_model=ApprovalResponse)
    def approve_invoice(invoice_no: str, db: Session = Depends(get_db)):
        invoice_no = invoice_no.strip()
        _expire_pending_documents()
        with _pending_state_lock:
            preview = pending_previews.get(invoice_no)
        if preview is None:
            existing = db.scalar(select(Invoice.id).where(Invoice.invoice_no == invoice_no))
            if existing is not None:
                raise HTTPException(status_code=409, detail="Invoice has already been processed.")
            raise HTTPException(status_code=404, detail="No pending preview. Upload the invoice again.")

        try:
            with db.begin():
                existing = db.scalar(select(Invoice.id).where(Invoice.invoice_no == invoice_no))
                if existing is not None:
                    raise HTTPException(status_code=409, detail="Invoice has already been processed.")
                fresh = validation_agent(db, preview["rows"])
                if fresh["issues"]:
                    raise HTTPException(
                        status_code=409,
                        detail={"message": "Approval blocked on revalidation.", "issues": fresh["issues"]},
                    )
                updated_count = execute_approved_invoice(db, fresh)
        except IntegrityError as exc:
            raise HTTPException(status_code=409, detail="Invoice conflicts with an existing record.") from exc

        with _pending_state_lock:
            approved_preview = pending_previews.pop(invoice_no, None)
            if approved_preview and approved_preview.get("document_id"):
                document = pending_documents.pop(approved_preview["document_id"], None)
                if document:
                    _remove_document_upload(document)
        return {
            "status": "approved",
            "invoice_no": invoice_no,
            "updated_products": updated_count,
            "message": "Inventory updated and audit event recorded.",
        }

    @api.get("/audit", response_model=AuditPage)
    def audit_logs(
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(get_db),
    ):
        total = db.scalar(select(func.count()).select_from(AuditLog)) or 0
        logs = db.scalars(
            select(AuditLog).order_by(desc(AuditLog.created_at), desc(AuditLog.id)).offset(offset).limit(limit)
        ).all()
        return {"items": logs, "total": total, "limit": limit, "offset": offset}

    return api


app = create_app()
