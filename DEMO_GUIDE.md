# StockPilot AI — 5-Minute Hackathon Demonstration Guide

This guide walks through a complete, verified 5-minute demonstration of **StockPilot AI** using synthetic data only.

---

## Pre-Demo Checklist (30 seconds before presenting)
1. Confirm MySQL is running (`stockpilot` database reachable).
2. Confirm Ollama is running locally (`ollama list` shows `qwen2.5:1.5b`) and close heavy background apps so free physical RAM is **>= 1.5 GiB** for live PDF/image AI extraction (or keep `sample_data/sample_invoice.csv` ready for an instant offline fallback).
3. Start Terminal 1 (Backend, single worker):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
   ```
4. Start Terminal 2 (Frontend):
   ```powershell
   .\.venv\Scripts\streamlit.exe run frontend\dashboard.py
   ```
5. Open http://localhost:8501 (and keep http://127.0.0.1:8000/docs open in a second tab for API inspection).
6. Verify the sidebar shows **`Backend: Connected (connected)`** and **`Upload limits: 10 MB PDF/PNG/JPG, 5 MB CSV`**.

---

## 5-Minute Live Demonstration Script

### 1. Business Problem (0:00 – 0:35)
- **Talking point:** *"Retailers and wholesalers receive dozens of supplier invoices daily as PDFs, photos, and CSVs. Typing them manually causes SKU mistakes, GST calculation errors, and duplicate stock entries—while cloud AI APIs expose sensitive vendor pricing and add recurring per-page fees."*

### 2. StockPilot AI Solution (0:35 – 1:05)
- **Talking point:** *"StockPilot AI is a zero-cost, local-first invoice-to-inventory autopilot built for an 8 GB laptop. It pairs PyMuPDF and RapidOCR with a local `qwen2.5:1.5b` model via Ollama, validates every number and SKU against MySQL, and enforces a mandatory human-in-the-loop approval checkpoint before any inventory changes."*
- **Action:** Show the **Inventory** tab (`FAN-001`, `MIX-002`, `TV-003` — or register them live with one click via **Demo Products Setup** if starting from an empty catalog) and note the current stock quantities.

### 3. Supplier Invoice Upload (1:05 – 1:35)
- **Action:** Switch to **Invoice Autopilot**. Point out the enforced upload rules (`10 MB` for PDF/PNG/JPG, `5 MB` for CSV).
- Upload `sample_data/demo_supplier_invoice.pdf` (`DEMO-2026-101`, 3 products with 18% GST) and click **Extract invoice**.
- **Talking point:** *"The file streams in 64 KB chunks, passes signature and pixel/page safety checks, and enters a serialized OCR + AI pipeline."*

### 4. AI Invoice Extraction (1:35 – 2:20)
- **Action:** While the spinner runs (~60–75s on CPU, or show pre-extracted preview if demonstrating quickly), explain the architecture:
  - *"Digital PDFs extract text directly; scanned PDFs and photos run through RapidOCR page-by-page."*
  - *"Our compact JSON schema prevents output truncation, maps cleanly into Pydantic `InvoiceExtraction`, enforces the 1 GiB RAM guard, and unloads `qwen2.5:1.5b` (`keep_alive=0`) immediately after the request."*
- Show the rendered preview: `DEMO-2026-101`, `Demo Electronics Supplier`, `3` line items, `Subtotal`, `Tax / GST`, and `Grand Total` (`₹54,103.00`), plus `100%` OCR and field confidences.

### 5. Product Matching & Validation (2:20 – 3:05)
- **Action:** Point to the line-item summary table showing **`Matched: Ceiling Fan`**, **`Matched: Mixer Grinder`**, and **`Matched: LED Television 32 inch`** with live stock counts.
- Explain what StockPilot catches automatically:
  - Missing or low-confidence (`< 60%`) fields highlighted in orange.
  - Unknown SKUs flagged with product-name suggestions.
  - Subtotal, line GST (`tax_amount` vs `tax_percent`), and grand total arithmetic verified with `Decimal` precision.
  - Duplicate invoice numbers checked against MySQL `invoices`.
- **Action:** Point to the **Inventory** tab or note that **stock has NOT changed yet** during preview.

### 6. Human Review & Explicit Approval (3:05 – 3:50)
- **Action:** Demonstrate the editable form (e.g., review fields, optionally edit a value, and click **Save corrections and validate**).
- Show the confirmation banner (`Corrections saved and validation passed. Ready for explicit human approval.`) and the newly unlocked **Approve and update inventory** button.
- Click **Approve and update inventory**.
- **Talking point:** *"Only after human review and validation does StockPilot open an atomic MySQL transaction (`with db.begin():`) to revalidate everything and commit together."*

### 7. Automatic Inventory Update, Invoices & Execution Audit (3:50 – 4:35)
- **Action:**
  1. Open **Inventory**: show updated stock quantities (`+5 FAN-001`, `+3 MIX-002`, `+2 TV-003`) and updated unit prices.
  2. Open **Invoices**: show `DEMO-2026-101` listed immediately with `3` line items, `₹45,850.00` base item total, and `APPROVED` status.
  3. Open **Execution Audit**: show the `INVOICE_APPROVED_AND_STOCK_UPDATED` entry with exact per-SKU stock deltas (`FAN-001:+5 (...->...)`, etc.).
- *(Optional duplicate check if time allows)*: Re-upload the same invoice to show duplicate invoice protection blocking re-approval (`409`).

### 8. Business Value & Future Scope (4:35 – 5:00)
- **Talking point:** *"StockPilot AI eliminates manual data entry and cloud AI bills while guaranteeing financial accuracy, duplicate protection, and full auditability on an 8 GB laptop. Next steps include multi-warehouse support, automated purchase-order three-way matching, and supplier GSTIN verification."*
