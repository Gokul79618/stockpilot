import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import backend.app.invoice_reader as invoice_reader
from backend.app.database import Base, get_db
from backend.app.main import create_app, pending_documents, pending_previews


@pytest.fixture(autouse=True)
def mock_available_memory(monkeypatch):
    monkeypatch.setattr(invoice_reader, "available_memory_bytes", lambda: 2 * 1024**3)


@pytest.fixture
def client(tmp_path, monkeypatch):
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=test_engine)
    app = create_app(initialize_schema=False)
    app.state.TestingSessionLocal = TestingSessionLocal
    app.state.upload_dir = tmp_path / "uploads"

    def override_get_db():
        with TestingSessionLocal() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    pending_previews.clear()
    pending_documents.clear()
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        pending_previews.clear()
        pending_documents.clear()
        test_engine.dispose()