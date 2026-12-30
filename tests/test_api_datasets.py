import json


def upload(client, rows, name="demo", version="1.0", filename="data.json"):
    return client.post(
        "/datasets/upload",
        files={"file": (filename, json.dumps(rows), "application/json")},
        data={"name": name, "version": version},
    )


ROWS = [
    {"case_id": "a", "question": "What colour is the sky?", "expected_answer": "Blue", "category": "general_qa"},
    {"case_id": "b", "question": "What is Ollama used for?", "expected_answer": "Running LLMs locally", "category": "rag_qa"},
]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_then_list(client):
    res = upload(client, ROWS)
    assert res.status_code == 201
    assert res.json()["case_count"] == 2
    assert client.get("/datasets").json()[0]["name"] == "demo"


def test_upload_invalid_file_gives_422_with_details(client):
    res = upload(client, [{"case_id": "bad id", "question": "ok question"}])
    assert res.status_code == 422
    assert res.json()["errors"]


def test_upload_wrong_extension(client):
    res = upload(client, ROWS, filename="data.txt")
    assert res.status_code == 422


def test_duplicate_dataset_is_409(client):
    upload(client, ROWS)
    assert upload(client, ROWS).status_code == 409


def test_case_crud(client, sample_case):
    ds_id = upload(client, ROWS).json()["id"]
    base = f"/datasets/{ds_id}/cases"

    created = client.post(base, json=sample_case)
    assert created.status_code == 201
    assert client.post(base, json=sample_case).status_code == 409

    updated = client.put(f"{base}/T-1", json={"expected_answer": "Paris, France", "status": "passed"})
    assert updated.status_code == 200
    assert updated.json()["expected_answer"] == "Paris, France"
    assert updated.json()["status"] == "passed"

    assert client.get(f"{base}/T-1").json()["question"] == sample_case["question"]
    assert client.delete(f"{base}/T-1").status_code == 204
    assert client.get(f"{base}/T-1").status_code == 404


def test_listing_supports_filters(client):
    ds_id = upload(client, ROWS).json()["id"]
    page = client.get(f"/datasets/{ds_id}/cases", params={"category": "rag_qa"}).json()
    assert page["total"] == 1
    assert page["items"][0]["case_id"] == "b"
    assert client.get(f"/datasets/{ds_id}/cases", params={"category": "nope"}).status_code == 422


def test_export_round_trip(client):
    ds_id = upload(client, ROWS).json()["id"]
    exported = client.get(f"/datasets/{ds_id}/export", params={"format": "csv"})
    assert exported.status_code == 200
    assert "attachment" in exported.headers["content-disposition"]

    res = client.post(
        "/datasets/upload",
        files={"file": ("again.csv", exported.content, "text/csv")},
        data={"name": "copy"},
    )
    assert res.status_code == 201
    assert res.json()["case_count"] == 2


def test_unknown_dataset_is_404(client):
    assert client.get("/datasets/999").status_code == 404
