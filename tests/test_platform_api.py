"""Tests for interactive platform endpoints: UI, policy vault, SSE streaming, and Q&A."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import create_app
from data.generate_sample_policies import generate_sample_policies


def test_platform_ui_and_status(tmp_path: Path) -> None:
    app = create_app(policies_dir=tmp_path / "policies", chroma_dir=tmp_path / "chroma")
    client = TestClient(app)

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "PolicyPilot AI" in home_resp.text

    static_js = client.get("/static/app.js")
    assert static_js.status_code == 200
    assert "runComparison" in static_js.text

    status_resp = client.get("/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["status"] == "ok"
    assert "gemini_configured" in status_data


def test_policy_vault_load_samples_inspect_and_delete(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    chroma_dir = tmp_path / "chroma"
    app = create_app(policies_dir=policies_dir, chroma_dir=chroma_dir)
    client = TestClient(app)

    load_resp = client.post("/policies/load-samples")
    assert load_resp.status_code == 200
    load_data = load_resp.json()
    assert len(load_data["generated_files"]) == 3

    indexed_resp = client.get("/policies/indexed")
    assert indexed_resp.status_code == 200
    indexed_data = indexed_resp.json()
    names = [p["policy_name"] for p in indexed_data["policies"]]
    assert set(names) == {
        "Policy_A_BudgetCare",
        "Policy_B_ShieldPlus",
        "Policy_C_MidGuard",
    }
    assert all(p["page_count"] >= 1 and p["chunk_count"] > 0 for p in indexed_data["policies"])

    page_resp = client.get("/policies/Policy_B_ShieldPlus/pages/1")
    assert page_resp.status_code == 200
    page_data = page_resp.json()
    assert page_data["page_number"] == 1
    assert "ShieldPlus" in page_data["text"]

    del_resp = client.delete("/policies/Policy_A_BudgetCare")
    assert del_resp.status_code == 200
    assert del_resp.json()["removed_file"] is True
    assert del_resp.json()["removed_chunks"] > 0

    after_resp = client.get("/policies/indexed")
    after_names = [p["policy_name"] for p in after_resp.json()["policies"]]
    assert "Policy_A_BudgetCare" not in after_names
    assert len(after_names) == 2


def test_stream_compare_premium_overrides_and_ask_qa(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    chroma_dir = tmp_path / "chroma"
    generated = generate_sample_policies(output_dir=policies_dir)
    app = create_app(policies_dir=policies_dir, chroma_dir=chroma_dir)
    client = TestClient(app)

    # Re-upload two PDFs via multipart upload
    with generated[0].open("rb") as f0, generated[1].open("rb") as f1:
        up_resp = client.post(
            "/upload-policies",
            files=[
                ("files", (generated[0].name, f0, "application/pdf")),
                ("files", (generated[1].name, f1, "application/pdf")),
            ],
        )
    assert up_resp.status_code == 200
    assert len(up_resp.json()["uploaded_details"]) == 2

    # Stream 4-agent workflow with premium override
    stream_resp = client.post(
        "/compare/stream",
        json={
            "age": 52,
            "city": "Mumbai",
            "family_size": 2,
            "pre_existing_conditions": ["diabetes"],
            "annual_budget": 25000.0,
            "policy_names": ["Policy_A_BudgetCare", "Policy_B_ShieldPlus"],
            "premium_overrides": {"Policy_B_ShieldPlus": 21000.0},
        },
    )
    assert stream_resp.status_code == 200
    events = []
    for block in stream_resp.text.strip().split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

    event_types = [e["event"] for e in events]
    assert "agent_start" in event_types
    assert "agent_complete" in event_types
    assert event_types[-1] == "complete"

    final_data = events[-1]["data"]
    assert len(final_data["cost_rankings"]) == 2
    shield_rank = next(
        r for r in final_data["cost_rankings"] if r["policy_name"] == "Policy_B_ShieldPlus"
    )
    assert shield_rank["annual_premium"] == 21000.0

    # Test grounded Q&A
    ask_resp = client.post(
        "/ask",
        json={
            "question": "Which policy covers consumables and has zero co-pay?",
            "policy_names": ["Policy_A_BudgetCare", "Policy_B_ShieldPlus"],
            "use_llm": False,
        },
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["mode"] == "offline"
    assert len(ask_data["citations"]) >= 2
    assert any(c["policy_name"] == "Policy_B_ShieldPlus" for c in ask_data["citations"])
