from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ProductResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    sku: str
    name: str
    stock_quantity: int
    unit_price: float


class ProductCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    sku: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=200)
    stock_quantity: int = Field(ge=0)
    unit_price: float = Field(ge=0, allow_inf_nan=False)


class ProductUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    sku: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=200)
    stock_quantity: int = Field(ge=0)
    unit_price: float = Field(ge=0, allow_inf_nan=False)


class DemoProductSeedResponse(BaseModel):
    created: list[ProductResponse]
    skipped_skus: list[str]
    message: str


class ProductPage(BaseModel):
    items: list[ProductResponse]
    total: int
    limit: int
    offset: int


class InvoiceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    invoice_no: str
    supplier: str
    invoice_date: str
    status: str
    created_at: datetime | None
    item_count: int = 0
    total_amount: float = 0.0


class InvoicePage(BaseModel):
    items: list[InvoiceResponse]
    total: int
    limit: int
    offset: int


class AuditResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    event: str
    entity: str
    details: str
    created_at: datetime | None


class AuditPage(BaseModel):
    items: list[AuditResponse]
    total: int
    limit: int
    offset: int


class InvoiceLineInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    invoice_no: str = Field(min_length=1, max_length=100)
    supplier: str = Field(min_length=1, max_length=200)
    invoice_date: str = Field(min_length=1, max_length=40)
    sku: str = Field(min_length=1, max_length=80)
    product_name: str = Field(min_length=1, max_length=200)
    quantity: int = Field(gt=0)
    unit_price: float = Field(ge=0, allow_inf_nan=False)


class PreviewLine(BaseModel):
    sku: str
    product_name: str
    quantity: int
    unit_price: float


class ValidationIssue(BaseModel):
    row: int
    message: str


class InvoicePreviewResponse(BaseModel):
    preview_id: str
    invoice_no: str
    supplier: str
    item_count: int
    total_amount: float
    issues: list[ValidationIssue]
    can_approve: bool
    items: list[PreviewLine]


class ApprovalResponse(BaseModel):
    status: str
    invoice_no: str
    updated_products: int
    message: str


class HealthResponse(BaseModel):
    status: str
    database: str


class ExtractedLineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_name: str | None
    product_name_confidence: float = Field(ge=0, le=1)
    sku: str | None
    sku_confidence: float = Field(ge=0, le=1)
    quantity: float | None = Field(ge=0, allow_inf_nan=False)
    quantity_confidence: float = Field(ge=0, le=1)
    unit_price: float | None = Field(ge=0, allow_inf_nan=False)
    unit_price_confidence: float = Field(ge=0, le=1)
    tax_percent: float | None = Field(ge=0, allow_inf_nan=False)
    tax_percent_confidence: float = Field(ge=0, le=1)
    tax_amount: float | None = Field(ge=0, allow_inf_nan=False)
    tax_amount_confidence: float = Field(ge=0, le=1)
    line_total: float | None = Field(ge=0, allow_inf_nan=False)
    line_total_confidence: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    page_number: int | None = Field(ge=1)


class InvoiceExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supplier_name: str | None
    supplier_confidence: float = Field(ge=0, le=1)
    invoice_number: str | None
    invoice_number_confidence: float = Field(ge=0, le=1)
    invoice_date: str | None
    invoice_date_confidence: float = Field(ge=0, le=1)
    due_date: str | None
    due_date_confidence: float = Field(ge=0, le=1)
    currency: str | None
    currency_confidence: float = Field(ge=0, le=1)
    subtotal: float | None = Field(ge=0, allow_inf_nan=False)
    subtotal_confidence: float = Field(ge=0, le=1)
    tax_total: float | None = Field(ge=0, allow_inf_nan=False)
    tax_total_confidence: float = Field(ge=0, le=1)
    grand_total: float | None = Field(ge=0, allow_inf_nan=False)
    grand_total_confidence: float = Field(ge=0, le=1)
    line_items: list[ExtractedLineItem]
    confidence: float = Field(ge=0, le=1)
    page_numbers: list[int] = Field(min_length=1)


class DocumentPreviewResponse(BaseModel):
    document_id: str
    media_type: str
    page_count: int
    ocr_confidence: float = Field(ge=0, le=1)
    page_confidence: list["PageConfidence"]
    extraction: InvoiceExtraction
    issues: list[ValidationIssue]
    can_approve: bool
    reviewed: bool


class PageConfidence(BaseModel):
    page_number: int = Field(ge=1)
    confidence: float = Field(ge=0, le=1)


class DocumentReviewRequest(BaseModel):
    extraction: InvoiceExtraction


def _field_confidence(value: object, confidence: float) -> float:
    return 0.0 if value is None or value == "" else confidence


class CompactLineItem(BaseModel):
    """Compact line-item schema for local Ollama extraction to avoid token-cap truncation."""

    model_config = ConfigDict(extra="forbid")

    product_name: str | None
    sku: str | None
    quantity: float | None = Field(ge=0, allow_inf_nan=False)
    unit_price: float | None = Field(ge=0, allow_inf_nan=False)
    tax_percent: float | None = Field(ge=0, allow_inf_nan=False)
    tax_amount: float | None = Field(ge=0, allow_inf_nan=False)
    line_total: float | None = Field(ge=0, allow_inf_nan=False)
    confidence: float = Field(ge=0, le=1)
    page_number: int | None = Field(ge=1)

    def to_extracted_line_item(self) -> ExtractedLineItem:
        return ExtractedLineItem(
            product_name=self.product_name,
            product_name_confidence=_field_confidence(self.product_name, self.confidence),
            sku=self.sku,
            sku_confidence=_field_confidence(self.sku, self.confidence),
            quantity=self.quantity,
            quantity_confidence=_field_confidence(self.quantity, self.confidence),
            unit_price=self.unit_price,
            unit_price_confidence=_field_confidence(self.unit_price, self.confidence),
            tax_percent=self.tax_percent,
            tax_percent_confidence=_field_confidence(self.tax_percent, self.confidence),
            tax_amount=self.tax_amount,
            tax_amount_confidence=_field_confidence(self.tax_amount, self.confidence),
            line_total=self.line_total,
            line_total_confidence=_field_confidence(self.line_total, self.confidence),
            confidence=self.confidence,
            page_number=self.page_number,
        )


class CompactInvoiceExtraction(BaseModel):
    """Compact invoice schema mapped into InvoiceExtraction without repeating field confidences."""

    model_config = ConfigDict(extra="forbid")

    supplier_name: str | None
    invoice_number: str | None
    invoice_date: str | None
    due_date: str | None
    currency: str | None
    subtotal: float | None = Field(ge=0, allow_inf_nan=False)
    tax_total: float | None = Field(ge=0, allow_inf_nan=False)
    grand_total: float | None = Field(ge=0, allow_inf_nan=False)
    line_items: list[CompactLineItem]
    confidence: float = Field(ge=0, le=1)
    page_numbers: list[int] = Field(min_length=1)

    def to_invoice_extraction(self) -> InvoiceExtraction:
        return InvoiceExtraction(
            supplier_name=self.supplier_name,
            supplier_confidence=_field_confidence(self.supplier_name, self.confidence),
            invoice_number=self.invoice_number,
            invoice_number_confidence=_field_confidence(self.invoice_number, self.confidence),
            invoice_date=self.invoice_date,
            invoice_date_confidence=_field_confidence(self.invoice_date, self.confidence),
            due_date=self.due_date,
            due_date_confidence=_field_confidence(self.due_date, self.confidence),
            currency=self.currency,
            currency_confidence=_field_confidence(self.currency, self.confidence),
            subtotal=self.subtotal,
            subtotal_confidence=_field_confidence(self.subtotal, self.confidence),
            tax_total=self.tax_total,
            tax_total_confidence=_field_confidence(self.tax_total, self.confidence),
            grand_total=self.grand_total,
            grand_total_confidence=_field_confidence(self.grand_total, self.confidence),
            line_items=[item.to_extracted_line_item() for item in self.line_items],
            confidence=self.confidence,
            page_numbers=self.page_numbers,
        )