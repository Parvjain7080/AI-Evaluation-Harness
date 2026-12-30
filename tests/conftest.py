import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.main import app
from database import models  # noqa: F401
from database.db import Base, get_db, get_session_factory, make_engine
from evaluation import judge
from tests import fake_ollama as fake


@pytest.fixture
def session_factory():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine, expire_on_commit=False)
    engine.dispose()


@pytest.fixture
def db(session_factory):
    with session_factory() as session:
        yield session


@pytest.fixture
def client(session_factory):
    def override():
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override
    app.dependency_overrides[get_session_factory] = lambda: session_factory
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def sample_case():
    return {
        "case_id": "T-1",
        "question": "What is the capital of France?",
        "expected_answer": "Paris.",
        "category": "general_qa",
    }


@pytest.fixture
def golden_id(db):
    """The full 104-case golden dataset, loaded into the test database."""
    from backend.config import get_settings
    from backend.services import dataset_io, repository

    path = get_settings().golden_dataset_path
    cases = dataset_io.parse_cases(path.name, path.read_bytes(), 5 * 1024 * 1024)
    return repository.create_dataset(db, "golden-qa", "1.0", "", cases).id


@pytest.fixture
def fake_ollama():
    """Point the judge at the in-process fake Ollama for the duration of a test."""
    fake.CALLS.clear()
    judge.set_test_transport(fake.transport())
    yield fake
    judge.set_test_transport(None)


@pytest.fixture
def no_ollama():
    def refuse(request: httpx.Request):
        raise httpx.ConnectError("connection refused", request=request)

    judge.set_test_transport(httpx.MockTransport(refuse))
    yield
    judge.set_test_transport(None)
