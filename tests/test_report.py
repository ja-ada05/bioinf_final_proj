from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from openai import OpenAI

from biomarker.report import (
    DeepSeekSettings,
    LLMReportError,
    MissingAPIKeyError,
    build_deterministic_report,
    build_report_messages,
    evidence_digest,
    generate_llm_report,
    get_deepseek_settings,
    llm_report_cache_path,
)


def sample_bundle() -> dict:
    return {
        "genes": ["GENE1", "GENE2"],
        "mygene": [
            {
                "gene": "GENE1",
                "status": "ok",
                "hit": {
                    "symbol": "GENE1",
                    "name": "gene one",
                    "summary": "A supplied summary for gene one.",
                    "entrezgene": 111,
                    "type_of_gene": "protein-coding",
                },
            },
            {
                "gene": "GENE2",
                "status": "not_found",
                "hit": None,
            },
        ],
        "enrichr": {
            "KEGG_2026": {
                "status": "ok",
                "library": "KEGG_2026",
                "terms": [
                    {
                        "rank": 1,
                        "term": "Example pathway",
                        "p_value": 0.01,
                        "adjusted_p_value": 0.20,
                        "combined_score": 42.0,
                        "overlap_genes": ["GENE1"],
                        "overlap_count": 1,
                    }
                ],
            }
        },
    }


def fake_client(content="# Generated report\n\nGrounded text."):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content=content)
        usage = SimpleNamespace(prompt_tokens=123, completion_tokens=45, total_tokens=168)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, calls


def test_deterministic_report_is_grounded_and_flags_nonsignificant_terms():
    report = build_deterministic_report(sample_bundle())
    assert "No language model was used" in report
    assert "GENE1" in report and "A supplied summary for gene one." in report
    assert "not_found" not in report.split("## Gene annotations")[1] or "no human MyGene.info match" in report
    assert "No term passed adjusted p < 0.05" in report
    assert "Example pathway" in report and "adjusted p = 0.2" in report
    assert "not clinical advice" in report
    assert "not a diagnostic" not in report  # no accidental templating

    significant = sample_bundle()
    significant["enrichr"]["KEGG_2026"]["terms"][0]["adjusted_p_value"] = 0.01
    report2 = build_deterministic_report(significant)
    assert "1 term(s) passed adjusted p < 0.05" in report2


def test_report_messages_supply_only_evidence_and_digest_tracks_content():
    bundle = sample_bundle()
    system, user = build_report_messages(bundle)
    assert "Use ONLY the evidence" in system
    assert "not clinical advice" in system
    assert "EVIDENCE_JSON_START" in user and "A supplied summary for gene one." in user
    digest1 = evidence_digest(bundle)
    bundle["mygene"][0]["hit"]["summary"] = "Changed evidence."
    digest2 = evidence_digest(bundle)
    assert digest1 != digest2


def test_missing_key_raises_without_network_and_cached_report_needs_no_key(tmp_path):
    bundle = sample_bundle()
    settings = DeepSeekSettings(api_key=None)
    with pytest.raises(MissingAPIKeyError):
        generate_llm_report(bundle, tmp_path, settings=settings, env_path=tmp_path / "absent.env")

    fake, calls = fake_client()
    configured = DeepSeekSettings(api_key="test-secret-key", model="deepseek-flash", base_url="https://api.deepseek.com")
    result = generate_llm_report(bundle, tmp_path, settings=configured, client=fake, force=False)
    assert result["status"] == "ok"
    assert result["model"] == "deepseek-flash"
    assert result["cache_status"] == "miss_written"
    assert result["usage"]["total_tokens"] == 168
    assert len(calls) == 1
    request = calls[0]
    assert request["model"] == "deepseek-flash"
    assert request["messages"][0]["role"] == "system"
    assert "EVIDENCE_JSON_START" in request["messages"][1]["content"]
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "test-secret-key" not in json.dumps(result)
    assert "test-secret-key" not in "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())
    path = llm_report_cache_path(bundle["genes"], evidence_digest(bundle), tmp_path)
    assert path.exists()
    assert "test-secret-key" not in path.read_text(encoding="utf-8")
    assert "test-secret-key" not in repr(configured)

    # Cached content is available even in a process with no key and no API client.
    cached = generate_llm_report(bundle, tmp_path, settings=DeepSeekSettings(api_key=None), force=False)
    assert cached["cache_status"] == "hit"
    assert cached["report_markdown"] == "# Generated report\n\nGrounded text."
    assert len(calls) == 1


def test_llm_provider_error_is_sanitized(tmp_path):
    class BrokenCompletions:
        def create(self, **kwargs):
            raise RuntimeError("request failed with secret test-key in upstream debug")

    client = SimpleNamespace(chat=SimpleNamespace(completions=BrokenCompletions()))
    settings = DeepSeekSettings(api_key="test-key")
    with pytest.raises(LLMReportError) as excinfo:
        generate_llm_report(sample_bundle(), tmp_path, settings=settings, client=client)
    assert "test-key" not in str(excinfo.value)


def test_env_file_parsing_and_environment_precedence(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=file-key\nDEEPSEEK_MODEL=file-model\n", encoding="utf-8")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    settings = get_deepseek_settings(env_file)
    assert settings.available
    assert settings.key_source == ".env"
    assert settings.model == "file-model"
    assert "file-key" not in repr(settings)

    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
    settings2 = get_deepseek_settings(env_file)
    assert settings2.key_source == "environment"
    assert settings2.api_key == "env-key"  # used for auth, never surfaced by the app
    assert "env-key" not in repr(settings2)


def test_actual_openai_sdk_transports_deepseek_request_to_local_mock(tmp_path):
    """Exercise the real OpenAI SDK transport without a real key or external network."""
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
            size = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            received.append({"path": self.path, "payload": payload, "authorization": self.headers.get("Authorization")})
            body = {
                "id": "chatcmpl-local-mock",
                "object": "chat.completion",
                "created": 0,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "# Local mock report\n\nGrounded test."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args, **kwargs):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        local_key = "dummy-local-key-not-real"
        client = OpenAI(
            api_key=local_key,
            base_url=f"http://127.0.0.1:{server.server_port}",
            timeout=10.0,
            max_retries=0,
        )
        result = generate_llm_report(
            sample_bundle(),
            tmp_path,
            settings=DeepSeekSettings(api_key=None, model="deepseek-flash"),
            client=client,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result["status"] == "ok"
    assert result["report_markdown"].startswith("# Local mock report")
    assert len(received) == 1
    request = received[0]
    assert request["path"].endswith("/chat/completions")
    assert request["authorization"] == f"Bearer {local_key}"
    payload = request["payload"]
    assert payload["model"] == "deepseek-flash"
    assert payload["max_tokens"] == 1800
    assert payload["thinking"] == {"type": "disabled"}
    assert "EVIDENCE_JSON_START" in payload["messages"][1]["content"]
    # The dummy transport key was never persisted in the cached report.
    assert local_key not in path_text(tmp_path)


def path_text(root):
    return "".join(p.read_text(encoding="utf-8") for p in root.rglob("*") if p.is_file())
