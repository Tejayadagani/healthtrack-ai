"""SQLite persistence tests for saved symptom results."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_save_list_and_delete_results(client: TestClient) -> None:
    # Initially empty.
    empty_resp = client.get("/api/results")
    assert empty_resp.status_code == 200
    assert empty_resp.json() == []

    # Save a result.
    payload = {
        "symptoms_input": "itching, skin rash, nodal skin eruptions",
        "conditions": [
            {"name": "Fungal infection", "confidence": 0.91, "explanation": ["Itching"]},
            {"name": "Allergy", "confidence": 0.03, "explanation": []},
            {"name": "Acne", "confidence": 0.02, "explanation": ["Skin rash"]},
        ],
        "unrecognised": [],
        "urgent": False,
    }
    create_resp = client.post("/api/results", json=payload)
    assert create_resp.status_code == 201
    created = create_resp.json()
    result_id = created["id"]
    assert created["symptoms_input"] == payload["symptoms_input"]
    assert len(created["conditions"]) == 3

    # List returns the saved record.
    list_resp = client.get("/api/results")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 1
    assert items[0]["id"] == result_id

    # Delete removes it.
    del_resp = client.delete(f"/api/results/{result_id}")
    assert del_resp.status_code == 204

    # Deleting again returns 404.
    del_missing = client.delete(f"/api/results/{result_id}")
    assert del_missing.status_code == 404

    assert client.get("/api/results").json() == []
