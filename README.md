# StockPilot AI — Local AI Invoice-to-Inventory Autopilot

StockPilot AI is a zero-cost, local-first business operations assistant that converts supplier invoices (CSV, digital PDF, scanned PDF, PNG, JPG, JPEG) into validated, human-approved MySQL inventory updates with a full execution audit trail.

---

## Problem Statement
Small and mid-sized retail and distribution teams receive supplier invoices in inconsistent formats (PDFs, phone scans, images, and spreadsheets). Manual entry into inventory systems causes SKU mismatches, arithmetic/GST errors, duplicate invoice entries, and stock drift—while sending sensitive financial documents to cloud LLM APIs introduces recurring costs and privacy exposure.

## Proposed Solution
StockPilot AI runs **100% locally** on standard laptop hardware (8 GB RAM) using **PyMuPDF + RapidOCR** for document text extraction, **Ollama (`qwen2.5:1.5b`)** with compact structured JSON extraction, **Pydantic** validation, **FastAPI** transactional orchestration, **MySQL** persistence, and a **Streamlit** human-in-the-loop review dashboard.

### How StockPilot AI Differs from a Normal Invoice Management System
| Capability | Normal Invoice System | StockPilot AI |
| :--- | :--- | :--- |
| Document ingestion | Manual typing or rigid templates | Digital PDF, scanned PDF/PNG/JPG (RapidOCR), and CSV |
| Extraction engine | Fixed rules or paid cloud APIs | Local `qwen2.5:1.5b` via Ollama (`keep_alive=0`, zero API cost) |
| Validation & matching | Basic required fields | Live MySQL SKU matching, name hints, GST/subtotal/grand-total checks, confidence flags |
| Safety control | Direct save or auto-post | Explicit human review + approval checkpoint; preview never mutates stock |
| Failure & duplicate defense | Partial writes possible | Single atomic MySQL transaction (`with db.begin():`), rollback on error, `409` duplicate block |
| Auditability | Minimal status timestamp | Immutable `audit_logs` with per-SKU stock deltas (`SKU:+qty (old->new@price)`) |

---

## Main Features
- **Multi-format invoice upload:** Digital PDF, scanned PDF, PNG, JPG, JPEG (up to 10 MB) and CSV (up to 5 MB).
- **Local OCR & AI extraction:** PyMuPDF direct text extraction, bounded RapidOCR rendering for scans/images, and compact structured extraction via local Ollama (`qwen2.5:1.5b`).
- **Validation & SKU matching:** Detects missing/low-confidence fields (`< 0.60`), duplicate invoice numbers, unknown SKUs (with product-name suggestions), invalid quantities/prices, and subtotal/GST/grand-total mismatches.
- **Human-in-the-loop review:** Interactive Streamlit form for correcting extracted headers and line items before revalidating against live MySQL products.
- **Product catalog management:** Search, add, and edit catalog products (`SKU`, `name`, `stock_quantity`, `unit_price`) plus user-controlled demonstration catalog registration (`FAN-001`, `MIX-002`, `TV-003`).
- **Transactional stock & audit updates:** Explicit approval commits `invoices`, `invoice_items`, `products`, and `audit_logs` atomically or rolls back cleanly on any error.
- **Resource & memory safeguards:** Single-worker enforcement, sequential OCR/inference locks, streaming `64 KiB` uploads, PDF/image pixel bounds, context-limit `422` protection, `keep_alive=0`, and a `1 GiB` physical RAM guard before OCR/inference.

---

## Architecture

```
Streamlit UI (frontend/dashboard.py)
  ├─ Invoice Autopilot ──► FastAPI (backend/app/main.py, --workers 1)
  ├─ Inventory Catalog         ├─ Upload stream (64 KiB chunks -> .uploads/)
  ├─ Processed Invoices        ├─ PyMuPDF / RapidOCR (sequential, bounded px)
  └─ Execution Audit           ├─ Ollama qwen2.5:1.5b (1K ctx, compact JSON, keep_alive=0)
                               ├─ Pydantic + Business Validation (agents.py, schemas.py)
                               └─ Transactional MySQL Commit (models.py -> stockpilot DB)
```

## Technology Stack
- **Frontend:** Streamlit (`1.43.2`), Pandas (`2.2.3`)
- **Backend:** FastAPI (`0.115.12`), Uvicorn (`0.34.0`), Pydantic v2
- **Database:** MySQL + SQLAlchemy (`2.0.38`) + PyMySQL (`1.1.1`)
- **Document & OCR:** PyMuPDF (`1.28.2`), RapidOCR ONNX Runtime (`1.4.4`), Pillow, NumPy
- **Local LLM:** Ollama (`qwen2.5:1.5b`) over loopback HTTP (`http://127.0.0.1:11434`)
- **Testing:** Pytest (`8.3.5`), HTTPX (`0.28.1`), Streamlit `AppTest`

---

## Installation Prerequisites
- Python `3.10+`
- Local MySQL server (`stockpilot` database created)
- Local Ollama installed with `qwen2.5:1.5b` pulled (`ollama pull qwen2.5:1.5b`)
- Windows 10/11 or Linux/macOS (8 GB RAM minimum; `>= 1 GiB` free physical RAM required at runtime for local AI extraction)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Environment Configuration
1. Create the MySQL database:
   ```sql
   CREATE DATABASE stockpilot;
   ```
2. Copy `.env.example` to `.env` and set your local MySQL credentials (**never commit `.env`** — it is ignored by `.gitignore`):
   ```env
   DATABASE_URL=mysql+pymysql://root:YOUR_PASSWORD@127.0.0.1:3306/stockpilot
   INVOICE_LLM_PROVIDER=ollama
   OLLAMA_BASE_URL=http://127.0.0.1:11434
   OLLAMA_MODEL=qwen2.5:1.5b
   OLLAMA_NUM_CTX=1024
   OLLAMA_NUM_PREDICT=512
   ```
   > Use `configure_mysql_credentials.py` if you want an interactive helper to test and update `.env` safely without echoing passwords.

---

## Application Startup Instructions

Run from the `stockpilot_ai` directory:

**Terminal 1 — FastAPI Backend (single worker required):**
```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
- Interactive API docs (Swagger UI): http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

**Terminal 2 — Streamlit Dashboard:**
```bash
streamlit run frontend/dashboard.py
```
- Dashboard URL: http://localhost:8501

---

## Database Structure (`stockpilot`)
- `products`: `id`, `sku` (unique), `name`, `stock_quantity`, `unit_price`
- `invoices`: `id`, `invoice_no` (unique), `supplier`, `invoice_date`, `status`, `created_at`
- `invoice_items`: `id`, `invoice_id` (FK), `product_id` (FK), `sku`, `product_name`, `quantity`, `unit_price`
- `audit_logs`: `id`, `event`, `entity`, `details`, `created_at`

---

## Sample Invoice Testing Procedure
1. **CSV Preview & Approval (offline, works even under tight RAM):**
   - In the **Inventory** tab, register demo products (`FAN-001`, `MIX-002`, `TV-003`) via **Demo Products Setup**.
   - In **Invoice Autopilot**, upload `sample_data/sample_invoice.csv` and click **Extract invoice** -> inspect items -> click **Approve and update inventory**.
2. **Automated Test Suite (isolated in-memory SQLite, zero production DB mutations):**
   ```bash
   pytest -v
   ```

## Live Ollama Testing Procedure
1. Ensure Ollama is running (`ollama serve` if needed) and `>= 1 GiB` physical RAM is available.
2. Regenerate synthetic PDF/PNG invoices if needed:
   ```bash
   python sample_data/generate_demo_invoice.py
   ```
3. In **Invoice Autopilot**, upload `sample_data/demo_supplier_invoice.pdf` (or `sample_data/demo_scanned_invoice.png`) and click **Extract invoice**.
4. Inspect extracted fields and confidence scores, click **Save corrections and validate**, and only then click **Approve and update inventory**.

See [DEMO_GUIDE.md](DEMO_GUIDE.md) for the complete 5-minute hackathon presentation script.

---

## Security Precautions
- `.env` and `.uploads/` are excluded by `.gitignore`.
- No OpenAI or paid cloud LLM dependencies exist anywhere in the codebase (`INVOICE_LLM_PROVIDER` accepts only `ollama` on loopback addresses).
- Uploaded files are validated by extension, MIME type, magic signature, and size (`10 MB` documents, `5 MB` CSV), stored under random UUID names, and removed after approval, discard, failure, or TTL expiration.
- API error responses and logs record sanitized failure categories without database credentials, request bodies, or invoice text.
- All database writes use SQLAlchemy parameterized queries and atomic transactions (`with db.begin():`).

## Known Limitations
- Local `qwen2.5:1.5b` extraction requires at least `1 GiB` of free physical RAM; under tight memory (`< 1024 MiB`), document extraction safely returns `503` while CSV workflows remain operational.
- Multi-page invoices whose extracted text exceeds the `1024`-token context limit or `512`-token structured output budget are rejected cleanly (`422` or `503` truncation notice) rather than silently discarding line items.
- Pending previews are stored in process memory, so the backend must run with `--workers 1`.
