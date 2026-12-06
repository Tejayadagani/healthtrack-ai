"""SQLite persistence, session isolation, and prediction integrity tests."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import text

from healthtrack.api.session_cookie import (
    SESSION_COOKIE_NAME,
    issue_signed_cookie_value,
    verify_signed_cookie_value,
)
from healthtrack.config import BACKEND_DIR, Settings
from healthtrack.db.session import create_db_engine, init_db
from healthtrack.main import create_app


def _make_client(settings: Settings) -> TestClient:
    app = create_app(settings)
    return TestClient(app, raise_server_exceptions=False)


def test_session_a_save_list_delete_and_cookie_attributes(client: TestClient) -> None:
    empty_resp = client.get("/api/results")
    assert empty_resp.status_code == 200
    assert empty_resp.json() == []

    set_cookie_header = empty_resp.headers.get("set-cookie", "").lower()
    assert f"{SESSION_COOKIE_NAME}=" in set_cookie_header
    assert "httponly" in set_cookie_header
    assert "samesite=lax" in set_cookie_header
    assert "path=/" in set_cookie_header

    predict_resp = client.post(
        "/api/predict",
        json={"symptoms": "itching, skin rash, nodal skin eruptions"},
    )
    assert predict_resp.status_code == 200
    model_version = predict_resp.json()["model_version"]
    assert model_version.startswith("BernoulliNB:")

    create_resp = client.post(
        "/api/results",
        json={
            "symptoms_input": "itching, skin rash, nodal skin eruptions",
            "model_version": model_version,
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    result_id = created["id"]
    assert "session_id" not in created
    assert created["model_version"] == model_version
    assert created["conditions"][0]["name"] == "Fungal infection"

    # Persistence across separate GET calls using the same session cookie.
    list_resp = client.get("/api/results")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 1
    assert items[0]["id"] == result_id

    del_resp = client.delete(f"/api/results/{result_id}")
    assert del_resp.status_code == 204
    assert client.delete(f"/api/results/{result_id}").status_code == 404
    assert client.get("/api/results").json() == []


def test_cross_session_isolation_prevents_read_and_delete(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        session_secret="test-signing-secret-for-isolation",
        database_url=f"sqlite:///{tmp_path / 'isolation.db'}",
        model_path=str(BACKEND_DIR / "models" / "model.joblib"),
        metrics_path=str(BACKEND_DIR / "models" / "metrics.json"),
        symptoms_path=str(BACKEND_DIR / "data" / "processed" / "symptoms.json"),
        frontend_dist_dir=str(tmp_path / "no_dist"),
    )
    with _make_client(settings) as client_a, _make_client(settings) as client_b:
        save_resp = client_a.post(
            "/api/results",
            json={"symptoms_input": "itching, skin rash, nodal skin eruptions"},
        )
        assert save_resp.status_code == 201
        saved_id = save_resp.json()["id"]

        # Session B cannot list Session A's records.
        assert client_b.get("/api/results").json() == []

        # Session B cannot delete Session A's record (returns 404).
        del_b = client_b.delete(f"/api/results/{saved_id}")
        assert del_b.status_code == 404

        # Session A's record remains intact.
        list_a = client_a.get("/api/results").json()
        assert len(list_a) == 1
        assert list_a[0]["id"] == saved_id


def test_forged_conditions_are_ignored_and_recomputed_server_side(client: TestClient) -> None:
    resp = client.post(
        "/api/results",
        json={
            "symptoms_input": "itching, skin rash, nodal skin eruptions",
            "conditions": [
                {"name": "Forged Condition", "confidence": 0.9999, "explanation": ["Fake"]}
            ],
            "unrecognised": ["fake"],
            "urgent": True,
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    names = [c["name"] for c in data["conditions"]]
    assert "Forged Condition" not in names
    assert names[0] == "Fungal infection"
    assert data["urgent"] is False
    assert data["unrecognised"] == []


def test_model_version_mismatch_returns_409_and_unrecognised_fails_safely(
    client: TestClient,
) -> None:
    mismatch = client.post(
        "/api/results",
        json={
            "symptoms_input": "itching, skin rash",
            "model_version": "BernoulliNB:outdated000000",
        },
    )
    assert mismatch.status_code == 409
    assert "refresh" in mismatch.json()["detail"].lower()

    unrec = client.post("/api/results", json={"symptoms_input": "xyzabc_not_a_symptom"})
    assert unrec.status_code == 422
    assert client.get("/api/results").json() == []


def test_tampered_and_expired_cookies_are_rejected(client: TestClient) -> None:
    client.post("/api/results", json={"symptoms_input": "itching, skin rash"})
    assert len(client.get("/api/results").json()) == 1

    # Tampered signature cookie cannot read existing results.
    client.cookies.set(SESSION_COOKIE_NAME, "fake_session_id_1234567890123456.9999999999.badhex")
    tampered_list = client.get("/api/results")
    assert tampered_list.status_code == 200
    assert tampered_list.json() == []

    # Verify helper rejects expired tokens.
    secret = b"0" * 32
    _, token = issue_signed_cookie_value(secret, ttl_seconds=-10)
    assert verify_signed_cookie_value(token, secret) is None

    # Verify helper accepts valid unexpired tokens and rejects modified ones.
    sid, valid_token = issue_signed_cookie_value(secret, ttl_seconds=3600)
    assert verify_signed_cookie_value(valid_token, secret) == sid
    assert (
        verify_signed_cookie_value(
            valid_token[:-1] + ("0" if valid_token[-1] != "0" else "1"), secret
        )
        is None
    )
    assert int(time.time()) > 0


def test_legacy_sqlite_schema_migrates_without_losing_data(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    db_url = f"sqlite:///{db_path}"
    engine = create_db_engine(db_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE saved_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symptoms_input VARCHAR(500) NOT NULL,
                    conditions_json TEXT NOT NULL,
                    unrecognised_json TEXT NOT NULL,
                    urgent BOOLEAN NOT NULL,
                    created_at DATETIME NOT NULL
                )
                """
            )
        )
        cond_json = '[{"name": "Drug Reaction", "confidence": 0.35, "explanation": ["Itching"]}]'
        conn.execute(
            text(
                """
                INSERT INTO saved_results (
                    symptoms_input, conditions_json, unrecognised_json, urgent, created_at
                ) VALUES (
                    'itching', :cond_json, '[]', 0, '2026-01-01 00:00:00'
                )
                """
            ),
            {"cond_json": cond_json},
        )
    init_db(engine)

    # Legacy row is preserved in SQLite under '__legacy__' sentinel.
    with engine.begin() as conn:
        row = conn.execute(
            text("SELECT symptoms_input, session_id FROM saved_results WHERE id = 1")
        ).first()
        assert row is not None
        assert row[0] == "itching"
        assert row[1] == "__legacy__"
    engine.dispose()

    # New anonymous sessions cannot see the legacy row.
    settings = Settings(
        environment="test",
        database_url=db_url,
        model_path=str(BACKEND_DIR / "models" / "model.joblib"),
        metrics_path=str(BACKEND_DIR / "models" / "metrics.json"),
        symptoms_path=str(BACKEND_DIR / "data" / "processed" / "symptoms.json"),
        frontend_dist_dir=str(tmp_path / "no_dist"),
    )
    with _make_client(settings) as client:
        assert client.get("/api/results").json() == []


def test_csrf_origin_and_https_secure_cookie_flag(tmp_path: Path) -> None:
    settings = Settings(
        environment="production",
        cors_origins="http://localhost:5173",
        session_secret="prod-test-secret",
        database_url=f"sqlite:///{tmp_path / 'csrf.db'}",
        model_path=str(BACKEND_DIR / "models" / "model.joblib"),
        metrics_path=str(BACKEND_DIR / "models" / "metrics.json"),
        symptoms_path=str(BACKEND_DIR / "data" / "processed" / "symptoms.json"),
        frontend_dist_dir=str(tmp_path / "no_dist"),
    )
    with _make_client(settings) as client:
        blocked = client.post(
            "/api/results",
            headers={"Origin": "https://evil.example"},
            json={"symptoms_input": "itching"},
        )
        assert blocked.status_code == 403

        https_resp = client.get(
            "/api/results",
            headers={"X-Forwarded-Proto": "https"},
        )
        assert https_resp.status_code == 200
        cookie_hdr = https_resp.headers.get("set-cookie", "").lower()
        assert "secure" in cookie_hdr
        assert "httponly" in cookie_hdr
