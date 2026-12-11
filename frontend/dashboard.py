import math
import os
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

API = os.getenv("STOCKPILOT_API_URL", "http://127.0.0.1:8000")
CONFIDENCE_THRESHOLD = 0.60
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_DOCUMENT_BYTES = 10 * 1024 * 1024


def optional_number(value):
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    parsed = float(text)
    if not math.isfinite(parsed):
        raise ValueError("Numeric values must be finite.")
    return parsed


def currency_prefix(currency: str | None) -> str:
    code = (currency or "").strip().upper()
    if not code or code == "INR":
        return "₹"
    return f"{code} "


def format_api_error(exc: requests.RequestException) -> str:
    if exc.response is None:
        return "Unable to reach the FastAPI backend. Ensure it is running on port 8000."
    try:
        payload = exc.response.json()
    except ValueError:
        return f"Request failed with HTTP {exc.response.status_code}."
    detail = payload.get("detail") if isinstance(payload, dict) else payload
    if isinstance(detail, str):
        return detail
    if isinstance(detail, dict):
        message = detail.get("message", "Validation failed.")
        issues = detail.get("issues") or []
        if issues:
            lines = "; ".join(f"Row {item.get('row')}: {item.get('message')}" for item in issues)
            return f"{message} ({lines})"
        errors = detail.get("errors") or []
        if errors:
            row = detail.get("row", "?")
            msgs = "; ".join(str(err.get("msg", "Invalid value")) for err in errors)
            return f"Row {row}: {msgs}"
        return message
    if isinstance(detail, list):
        return "; ".join(str(item.get("msg", item)) if isinstance(item, dict) else str(item) for item in detail)
    return str(detail)


def field_status(label: str, value, confidence: float) -> tuple[str, bool]:
    is_missing = value is None or str(value).strip() == ""
    if is_missing:
        return f":orange[Missing {label}] · confidence {confidence:.0%}", True
    if confidence < CONFIDENCE_THRESHOLD:
        return f":orange[Low confidence {label}: {confidence:.0%}] — verify manually", True
    return f"{label} confidence: {confidence:.0%}", False


def fetch_health() -> tuple[bool, str]:
    try:
        response = requests.get(f"{API}/health", timeout=3)
        response.raise_for_status()
        data = response.json()
        return True, f"Connected ({data.get('database', 'ok')})"
    except requests.RequestException as exc:
        return False, format_api_error(exc)


def fetch_products(search_query: str = "", limit: int = 100) -> tuple[list[dict], int, str | None]:
    try:
        params = {"limit": limit, "offset": 0}
        if search_query.strip():
            params["q"] = search_query.strip()
        response = requests.get(f"{API}/products", params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
        return payload.get("items", []), int(payload.get("total", 0)), None
    except requests.RequestException as exc:
        return [], 0, format_api_error(exc)


st.set_page_config(page_title="StockPilot AI", page_icon="📦", layout="wide")
st.title("📦 StockPilot AI")
st.caption("Invoice-to-inventory autopilot | Local AI + Human Approval")

with st.sidebar:
    st.subheader("System status")
    healthy, health_detail = fetch_health()
    if healthy:
        st.success(f"Backend: {health_detail}")
    else:
        st.error(f"Backend unavailable: {health_detail}")
    st.caption("Safety checkpoint: stock changes require explicit human approval.")
    st.caption("Upload limits: 10 MB PDF/PNG/JPG, 5 MB CSV.")
    st.caption("Resource mode: local Ollama (keep_alive=0, 1 worker, 1 GiB RAM guard).")

invoice_tab, inventory_tab, invoices_tab, audit_tab = st.tabs(
    ["Invoice Autopilot", "Inventory", "Invoices", "Execution Audit"]
)

with invoice_tab:
    last_message = st.session_state.pop("last_action_message", None)
    if last_message:
        st.success(last_message)
    review_message = st.session_state.pop("review_action_message", None)
    if review_message:
        level, text = review_message
        if level == "success":
            st.success(text)
        else:
            st.warning(text)

    st.subheader("Process supplier invoice")
    st.caption(
        "Upload a supplier invoice (PDF, PNG, JPG, JPEG up to 10 MB; CSV up to 5 MB) to extract line items, "
        "validate totals and SKUs, and stage for explicit human approval."
    )
    upload = st.file_uploader("Upload supplier invoice", type=["csv", "pdf", "png", "jpg", "jpeg"])
    if upload and st.button("Extract invoice", type="primary"):
        suffix = upload.name.rsplit(".", 1)[-1].lower()
        file_bytes = upload.getvalue()
        max_allowed = MAX_CSV_BYTES if suffix == "csv" else MAX_DOCUMENT_BYTES
        max_label = "5 MB" if suffix == "csv" else "10 MB"
        if len(file_bytes) == 0:
            st.error("Uploaded file is empty. Please choose a valid invoice file.")
        elif len(file_bytes) > max_allowed:
            st.error(f"File exceeds the {max_label} upload limit for {suffix.upper()} invoices.")
        else:
            endpoint = "/invoices/preview" if suffix == "csv" else "/invoices/documents/preview"
            spinner_text = (
                "Validating CSV invoice..."
                if suffix == "csv"
                else "Running OCR and local AI extraction (this may take a moment)..."
            )
            with st.spinner(spinner_text):
                try:
                    r = requests.post(
                        f"{API}{endpoint}",
                        files={"file": (upload.name, file_bytes, upload.type or "application/octet-stream")},
                        timeout=180,
                    )
                    r.raise_for_status()
                    payload = r.json()
                    if suffix == "csv":
                        st.session_state["preview"] = payload
                        st.session_state.pop("document_preview", None)
                    else:
                        st.session_state["document_preview"] = payload
                        st.session_state.pop("preview", None)
                except requests.RequestException as e:
                    st.error(format_api_error(e))

    document = st.session_state.get("document_preview")
    if document:
        st.divider()
        extraction = document["extraction"]
        catalog_items, _, catalog_err = fetch_products(limit=100)
        catalog_by_sku = {item["sku"]: item for item in catalog_items}

        st.caption(
            f"Document `{document['document_id']}` · {document['page_count']} page(s) · "
            f"OCR confidence {document['ocr_confidence']:.0%}"
        )
        for page in document["page_confidence"]:
            st.caption(f"Page {page['page_number']} OCR confidence: {page['confidence']:.0%}")

        head_left, head_right = st.columns([2, 3])
        head_left.metric("Invoice Number", extraction["invoice_number"] or "Missing")
        head_right.metric("Supplier", extraction["supplier_name"] or "Missing")

        prefix = currency_prefix(extraction.get("currency"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Line Items", len(extraction["line_items"]))
        m2.metric("Subtotal", "—" if extraction["subtotal"] is None else f"{prefix}{extraction['subtotal']:,.2f}")
        m3.metric("Tax / GST", "—" if extraction["tax_total"] is None else f"{prefix}{extraction['tax_total']:,.2f}")
        grand_display = "Missing" if extraction["grand_total"] is None else f"{prefix}{extraction['grand_total']:,.2f}"
        m4.metric("Grand Total", grand_display)

        if extraction["line_items"]:
            line_rows = []
            unknown_skus = []
            for item in extraction["line_items"]:
                sku_val = (item["sku"] or "").strip()
                matched = catalog_by_sku.get(sku_val)
                if matched:
                    match_label = f"Matched: {matched['name']} (Stock: {matched['stock_quantity']})"
                else:
                    match_label = "Unknown SKU (add in Inventory tab)"
                    if sku_val:
                        unknown_skus.append(sku_val)
                line_rows.append({
                    "SKU": sku_val or "Missing",
                    "Product Name": item["product_name"] or "Missing",
                    "Quantity": item["quantity"],
                    "Unit Price": item["unit_price"],
                    "Line Total": item["line_total"],
                    "Catalog Status": match_label,
                })
            st.dataframe(pd.DataFrame(line_rows), use_container_width=True, hide_index=True)
            if unknown_skus and not catalog_err:
                st.warning(
                    f"Unknown SKU(s): {', '.join(unknown_skus)}. Register them in the **Inventory** tab, "
                    "then click **Save corrections and validate** below."
                )

        uncertain_fields = []
        for fname, val, conf in (
            ("Supplier", extraction["supplier_name"], extraction["supplier_confidence"]),
            ("Invoice number", extraction["invoice_number"], extraction["invoice_number_confidence"]),
            ("Invoice date", extraction["invoice_date"], extraction["invoice_date_confidence"]),
            ("Currency", extraction["currency"], extraction["currency_confidence"]),
            ("Grand total", extraction["grand_total"], extraction["grand_total_confidence"]),
        ):
            _, flagged = field_status(fname, val, conf)
            if flagged:
                uncertain_fields.append(fname)
        if uncertain_fields:
            st.info(f"Highlighted fields needing attention: {', '.join(uncertain_fields)}")

        if document["issues"]:
            st.warning("Review required. Resolve the listed issues before approval.")
            for issue in document["issues"]:
                st.write(f"- Row {issue['row']}: {issue['message']}")

        with st.expander("Catalog SKU reference (read-only)", expanded=False):
            if catalog_err:
                st.warning(f"Could not load catalog reference: {catalog_err}")
            elif catalog_items:
                st.dataframe(
                    pd.DataFrame(catalog_items)[["sku", "name", "stock_quantity", "unit_price"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No products registered yet. Add products in the Inventory tab.")

        with st.form(f"review-{document['document_id']}"):
            st.markdown("**Review & correct extracted invoice details**")
            col_a, col_b = st.columns(2)
            with col_a:
                supplier = st.text_input("Supplier", value=extraction["supplier_name"] or "")
                msg, _ = field_status("Supplier", extraction["supplier_name"], extraction["supplier_confidence"])
                st.caption(msg)

                invoice_number = st.text_input("Invoice number", value=extraction["invoice_number"] or "")
                msg, _ = field_status("Invoice number", extraction["invoice_number"], extraction["invoice_number_confidence"])
                st.caption(msg)

                invoice_date = st.text_input("Invoice date", value=extraction["invoice_date"] or "")
                msg, _ = field_status("Invoice date", extraction["invoice_date"], extraction["invoice_date_confidence"])
                st.caption(msg)

                due_date = st.text_input("Due date", value=extraction["due_date"] or "")
                st.caption(f"Due date confidence: {extraction['due_date_confidence']:.0%}")
            with col_b:
                currency = st.text_input("Currency", value=extraction["currency"] or "")
                msg, _ = field_status("Currency", extraction["currency"], extraction["currency_confidence"])
                st.caption(msg)

                subtotal = st.text_input("Subtotal", value="" if extraction["subtotal"] is None else str(extraction["subtotal"]))
                msg, _ = field_status("Subtotal", extraction["subtotal"], extraction["subtotal_confidence"])
                st.caption(msg)

                tax_total = st.text_input("Tax total", value="" if extraction["tax_total"] is None else str(extraction["tax_total"]))
                msg, _ = field_status("Tax total", extraction["tax_total"], extraction["tax_total_confidence"])
                st.caption(msg)

                grand_total = st.text_input("Grand total", value="" if extraction["grand_total"] is None else str(extraction["grand_total"]))
                msg, _ = field_status("Grand total", extraction["grand_total"], extraction["grand_total_confidence"])
                st.caption(msg)

            corrected_items = []
            for index, item in enumerate(extraction["line_items"]):
                st.markdown(f"**Line {index + 1}**")
                left, middle, right = st.columns(3)
                with left:
                    product_name = st.text_input(f"Product name {index + 1}", value=item["product_name"] or "")
                    sku = st.text_input(f"SKU / code {index + 1}", value=item["sku"] or "")
                    name_msg, _ = field_status("Name", item["product_name"], item["product_name_confidence"])
                    sku_msg, _ = field_status("SKU", item["sku"], item["sku_confidence"])
                    st.caption(f"{name_msg} · {sku_msg}")
                with middle:
                    quantity = st.text_input(f"Quantity {index + 1}", value="" if item["quantity"] is None else str(item["quantity"]))
                    unit_price = st.text_input(f"Unit price {index + 1}", value="" if item["unit_price"] is None else str(item["unit_price"]))
                    qty_msg, _ = field_status("Qty", item["quantity"], item["quantity_confidence"])
                    price_msg, _ = field_status("Price", item["unit_price"], item["unit_price_confidence"])
                    st.caption(f"{qty_msg} · {price_msg}")
                with right:
                    tax_percent = st.text_input(f"Tax % {index + 1}", value="" if item["tax_percent"] is None else str(item["tax_percent"]))
                    tax_amount = st.text_input(f"Tax amount {index + 1}", value="" if item["tax_amount"] is None else str(item["tax_amount"]))
                    line_total = st.text_input(f"Line total {index + 1}", value="" if item["line_total"] is None else str(item["line_total"]))
                    total_msg, _ = field_status("Line total", item["line_total"], item["line_total_confidence"])
                    st.caption(
                        f"Tax % {item['tax_percent_confidence']:.0%} · Tax {item['tax_amount_confidence']:.0%} · {total_msg}"
                    )
                    st.caption(f"Source page: {item['page_number'] or 'not identified'} · Overall confidence: {item['confidence']:.0%}")
                corrected_items.append({
                    **item,
                    "product_name": product_name or None,
                    "sku": sku or None,
                    "quantity": optional_number(quantity),
                    "unit_price": optional_number(unit_price),
                    "tax_percent": optional_number(tax_percent),
                    "tax_amount": optional_number(tax_amount),
                    "line_total": optional_number(line_total),
                })

            submitted = st.form_submit_button("Save corrections and validate")
        if submitted:
            with st.spinner("Validating corrections..."):
                try:
                    corrected = {
                        **extraction,
                        "supplier_name": supplier or None,
                        "invoice_number": invoice_number or None,
                        "invoice_date": invoice_date or None,
                        "due_date": due_date or None,
                        "currency": currency or None,
                        "subtotal": optional_number(subtotal),
                        "tax_total": optional_number(tax_total),
                        "grand_total": optional_number(grand_total),
                        "line_items": corrected_items,
                    }
                    response = requests.put(
                        f"{API}/invoices/documents/{document['document_id']}/review",
                        json={"extraction": corrected},
                        timeout=30,
                    )
                    response.raise_for_status()
                    updated_doc = response.json()
                    st.session_state["document_preview"] = updated_doc
                    if updated_doc["can_approve"]:
                        st.session_state["review_action_message"] = (
                            "success",
                            "Corrections saved and validation passed. Ready for explicit human approval.",
                        )
                    else:
                        st.session_state["review_action_message"] = (
                            "warning",
                            "Corrections saved, but validation issues remain below.",
                        )
                    st.rerun()
                except ValueError:
                    st.error("Enter valid numeric values for amounts and quantities.")
                except requests.RequestException as e:
                    st.error(format_api_error(e))

        action_left, action_right = st.columns([3, 1])
        with action_left:
            if document["reviewed"] and document["can_approve"]:
                st.success("Review passed. Explicit approval is required to update inventory.")
                if st.button("Approve and update inventory", type="primary", key=f"approve-{document['document_id']}"):
                    with st.spinner("Applying transactional inventory update..."):
                        try:
                            invoice_no = quote(document["extraction"]["invoice_number"].strip(), safe="")
                            response = requests.post(f"{API}/invoices/{invoice_no}/approve", timeout=30)
                            response.raise_for_status()
                            res_data = response.json()
                            st.session_state["last_action_message"] = (
                                f"Invoice {res_data['invoice_no']} approved: {res_data['message']} "
                                f"({res_data['updated_products']} line(s) updated)."
                            )
                            st.session_state.pop("document_preview", None)
                            st.rerun()
                        except requests.RequestException as e:
                            st.error(format_api_error(e))
            elif not document["reviewed"]:
                st.info("Human review required: inspect fields above and click **Save corrections and validate** before approval.")
        with action_right:
            if st.button("Discard preview", key=f"discard-{document['document_id']}"):
                try:
                    requests.delete(f"{API}/invoices/documents/{document['document_id']}", timeout=10)
                except requests.RequestException:
                    pass
                st.session_state.pop("document_preview", None)
                st.session_state["last_action_message"] = "Pending preview discarded."
                st.rerun()

    data = st.session_state.get("preview")
    if data:
        st.divider()
        a, b, c = st.columns(3)
        a.metric("Invoice", data["invoice_no"])
        b.metric("Line items", data["item_count"])
        c.metric("Invoice total", f"₹{data['total_amount']:,.2f}")
        st.dataframe(pd.DataFrame(data["items"]), use_container_width=True, hide_index=True)
        if data["issues"]:
            st.error("Approval blocked. Fix these validation issues:")
            for issue in data["issues"]:
                st.write(f"- Row {issue['row']}: {issue['message']}")
            st.info(
                "If SKUs are missing from the catalog, register them in the **Inventory** tab and click **Extract invoice** again."
            )
            if st.button("Discard CSV preview", key="discard-csv-preview-blocked"):
                st.session_state.pop("preview", None)
                st.session_state["last_action_message"] = "CSV preview discarded."
                st.rerun()
        else:
            st.success("Validation passed. Review and approve to update stock.")
            csv_left, csv_right = st.columns([3, 1])
            with csv_left:
                if st.button("Approve and update inventory", type="primary"):
                    with st.spinner("Applying transactional inventory update..."):
                        try:
                            invoice_no = quote(data["invoice_no"].strip(), safe="")
                            r = requests.post(f"{API}/invoices/{invoice_no}/approve", timeout=30)
                            r.raise_for_status()
                            res_data = r.json()
                            st.session_state["last_action_message"] = (
                                f"Invoice {res_data['invoice_no']} approved: {res_data['message']} "
                                f"({res_data['updated_products']} line(s) updated)."
                            )
                            st.session_state.pop("preview", None)
                            st.rerun()
                        except requests.RequestException as e:
                            st.error(format_api_error(e))
            with csv_right:
                if st.button("Discard CSV preview", key="discard-csv-preview-valid"):
                    st.session_state.pop("preview", None)
                    st.session_state["last_action_message"] = "CSV preview discarded."
                    st.rerun()

with inventory_tab:
    inv_msg = st.session_state.pop("inventory_action_message", None)
    if inv_msg:
        st.success(inv_msg)

    st.subheader("Product Catalog & Inventory")
    st.caption("Search, add, and edit catalog SKUs stored in MySQL. Stock changes from invoices require explicit approval.")
    search_query = st.text_input(
        "Search products by SKU or name",
        placeholder="e.g. FAN-001 or Ceiling Fan",
        key="product_search_query",
    )
    items, total_matching, prod_error = fetch_products(search_query=search_query, limit=100)
    if prod_error:
        st.warning(f"Inventory unavailable: {prod_error}")
    else:
        df = pd.DataFrame(items)
        if not df.empty:
            total_units = int(df["stock_quantity"].sum())
            low = df[df["stock_quantity"] <= 5]
            c1, c2, c3 = st.columns(3)
            c1.metric("Products shown", total_matching)
            c2.metric("Total stock units", total_units)
            c3.metric("Low-stock products (<= 5)", len(low))

            display_df = df.rename(
                columns={
                    "id": "ID",
                    "sku": "SKU",
                    "name": "Product Name",
                    "stock_quantity": "Stock Quantity",
                    "unit_price": "Purchase Price (₹)",
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            if not low.empty:
                st.warning("Low-stock items (5 units or fewer)")
                low_display = low.rename(
                    columns={
                        "id": "ID",
                        "sku": "SKU",
                        "name": "Product Name",
                        "stock_quantity": "Stock Quantity",
                        "unit_price": "Purchase Price (₹)",
                    }
                )
                st.dataframe(low_display, use_container_width=True, hide_index=True)
        elif search_query.strip():
            st.info(f"No products matched '{search_query.strip()}'.")
        else:
            st.info(
                "Inventory catalog is empty. Add products below or use **Demo Products Setup** to register sample SKUs."
            )

    manage_left, manage_right = st.columns(2)
    with manage_left:
        st.markdown("#### Add new product")
        with st.form("add_product_form", clear_on_submit=True):
            new_sku = st.text_input("SKU", placeholder="e.g. FAN-001")
            new_name = st.text_input("Product name", placeholder="e.g. Ceiling Fan")
            new_stock = st.number_input("Initial stock quantity", min_value=0, step=1, value=0)
            new_price = st.number_input("Purchase / unit price (₹)", min_value=0.0, step=10.0, value=0.0, format="%.2f")
            add_submitted = st.form_submit_button("Add product", type="primary")
        if add_submitted:
            if not new_sku.strip() or not new_name.strip():
                st.error("Both SKU and product name are required.")
            else:
                with st.spinner("Saving product..."):
                    try:
                        resp = requests.post(
                            f"{API}/products",
                            json={
                                "sku": new_sku.strip(),
                                "name": new_name.strip(),
                                "stock_quantity": int(new_stock),
                                "unit_price": float(new_price),
                            },
                            timeout=10,
                        )
                        resp.raise_for_status()
                        created = resp.json()
                        st.session_state["inventory_action_message"] = (
                            f"Product '{created['sku']}' ({created['name']}) added with stock {created['stock_quantity']}."
                        )
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(format_api_error(exc))

    with manage_right:
        st.markdown("#### Edit existing product")
        all_products, _, all_err = fetch_products(limit=100) if search_query.strip() else (items, total_matching, prod_error)
        if all_err:
            st.caption("Connect backend to edit products.")
        elif not all_products:
            st.info("Add a product first before editing.")
        else:
            options = {f"{p['sku']} — {p['name']}": p for p in all_products}
            selected_label = st.selectbox("Select product to edit", list(options.keys()), key="edit_product_select")
            selected = options[selected_label]
            with st.form(f"edit_product_form-{selected['id']}"):
                edit_sku = st.text_input("SKU", value=selected["sku"])
                edit_name = st.text_input("Product name", value=selected["name"])
                edit_stock = st.number_input(
                    "Stock quantity",
                    min_value=0,
                    step=1,
                    value=int(selected["stock_quantity"]),
                )
                edit_price = st.number_input(
                    "Purchase / unit price (₹)",
                    min_value=0.0,
                    step=10.0,
                    value=float(selected["unit_price"]),
                    format="%.2f",
                )
                edit_submitted = st.form_submit_button("Save product changes")
            if edit_submitted:
                if not edit_sku.strip() or not edit_name.strip():
                    st.error("Both SKU and product name are required.")
                else:
                    with st.spinner("Updating product..."):
                        try:
                            resp = requests.put(
                                f"{API}/products/{selected['id']}",
                                json={
                                    "sku": edit_sku.strip(),
                                    "name": edit_name.strip(),
                                    "stock_quantity": int(edit_stock),
                                    "unit_price": float(edit_price),
                                },
                                timeout=10,
                            )
                            resp.raise_for_status()
                            updated = resp.json()
                            st.session_state["inventory_action_message"] = (
                                f"Product '{updated['sku']}' updated (stock={updated['stock_quantity']}, "
                                f"price=₹{updated['unit_price']:,.2f})."
                            )
                            st.rerun()
                        except requests.RequestException as exc:
                            st.error(format_api_error(exc))

    with st.expander("Demo Products Setup (user-controlled)", expanded=False):
        st.write(
            "Register the hackathon demonstration catalog without modifying any existing products:\n"
            "- `FAN-001` | Ceiling Fan | Initial stock: 10 | Price: ₹2,350.00\n"
            "- `MIX-002` | Mixer Grinder | Initial stock: 5 | Price: ₹3,100.00\n"
            "- `TV-003` | LED Television 32 inch | Initial stock: 4 | Price: ₹12,400.00"
        )
        if st.button("Register Demo Products", key="register_demo_products_btn"):
            with st.spinner("Registering demo products..."):
                try:
                    resp = requests.post(f"{API}/products/demo-seed", timeout=10)
                    resp.raise_for_status()
                    res = resp.json()
                    st.session_state["inventory_action_message"] = res["message"]
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(format_api_error(exc))

with invoices_tab:
    st.subheader("Processed invoices")
    st.caption("Approved supplier invoices persisted transactionally in MySQL with line counts and total value.")
    try:
        r = requests.get(f"{API}/invoices", timeout=10)
        r.raise_for_status()
        payload = r.json()
        items = payload.get("items", [])
        df = pd.DataFrame(items)
        if not df.empty:
            total_value = float(df["total_amount"].sum()) if "total_amount" in df.columns else 0.0
            i1, i2 = st.columns(2)
            i1.metric("Total invoices", payload["total"])
            i2.metric("Approved value (shown)", f"₹{total_value:,.2f}")
            display_df = df.rename(
                columns={
                    "id": "ID",
                    "invoice_no": "Invoice Number",
                    "supplier": "Supplier",
                    "invoice_date": "Invoice Date",
                    "item_count": "Line Items",
                    "total_amount": "Total Amount (₹)",
                    "status": "Status",
                    "created_at": "Recorded At",
                }
            )
            ordered_cols = [
                col
                for col in (
                    "Invoice Number",
                    "Supplier",
                    "Invoice Date",
                    "Line Items",
                    "Total Amount (₹)",
                    "Status",
                    "Recorded At",
                )
                if col in display_df.columns
            ]
            st.dataframe(display_df[ordered_cols], use_container_width=True, hide_index=True)
        else:
            st.info(
                "No approved invoices yet. Upload and approve an invoice in the **Invoice Autopilot** tab to see it here."
            )
    except requests.RequestException as e:
        st.warning(f"Invoices unavailable: {format_api_error(e)}")

with audit_tab:
    st.subheader("Agent execution audit")
    st.caption("Immutable execution history of catalog updates and human-approved inventory transactions.")
    try:
        r = requests.get(f"{API}/audit", timeout=10)
        r.raise_for_status()
        payload = r.json()
        items = payload.get("items", [])
        df = pd.DataFrame(items)
        st.caption(f"Total audit events: {payload['total']}")
        if not df.empty:
            display_df = df.rename(
                columns={
                    "id": "ID",
                    "event": "Event",
                    "entity": "Entity",
                    "details": "Details",
                    "created_at": "Timestamp",
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.info("No audit events recorded yet. Product changes and invoice approvals will appear here.")
    except requests.RequestException as e:
        st.warning(f"Audit log unavailable: {format_api_error(e)}")
