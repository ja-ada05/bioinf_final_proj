from __future__ import annotations

import json

from biomarker.annotations import (
    enrichr_cache_path,
    fetch_annotation_bundle,
    fetch_enrichr,
    fetch_mygene_annotation,
    mygene_cache_path,
)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None, text=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {"Content-Type": "application/json"}
        self.text = text if text is not None else json.dumps(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, get_responses=None, post_responses=None):
        self.get_responses = list(get_responses or [])
        self.post_responses = list(post_responses or [])
        self.get_calls = []
        self.post_calls = []

    def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        return self.get_responses.pop(0)

    def post(self, url, **kwargs):
        self.post_calls.append((url, kwargs))
        return self.post_responses.pop(0)


def test_mygene_fetch_success_is_cached_and_offline_readable(tmp_path):
    payload = {
        "hits": [
            {
                "symbol": "SFTPC",
                "name": "surfactant protein C",
                "summary": "A pulmonary surfactant protein.",
                "entrezgene": 6440,
                "type_of_gene": "protein-coding",
            }
        ],
        "total": 1,
    }
    fake = FakeSession(get_responses=[FakeResponse(200, payload)])
    result = fetch_mygene_annotation("SFTPC", tmp_path, session=fake)
    assert result["status"] == "ok"
    assert result["hit"]["symbol"] == "SFTPC"
    assert result["cache_status"] == "miss_written"
    assert mygene_cache_path("SFTPC", tmp_path).exists()
    assert len(fake.get_calls) == 1
    assert fake.get_calls[0][1]["params"]["species"] == "human"

    # Offline retrieval must not touch the network.
    offline = fetch_mygene_annotation("SFTPC", tmp_path, offline=True)
    assert offline["status"] == "ok"
    assert offline["cache_status"] == "hit"
    assert len(fake.get_calls) == 1


def test_mygene_offline_miss_and_negative_cache(tmp_path):
    missing = fetch_mygene_annotation("UNKNOWN_GENE", tmp_path, offline=True)
    assert missing["status"] == "missing_cache"
    assert missing["cache_status"] == "miss"

    fake = FakeSession(get_responses=[FakeResponse(200, {"hits": [], "total": 0})])
    not_found = fetch_mygene_annotation("NOT_A_GENE", tmp_path, session=fake)
    assert not_found["status"] == "not_found"
    assert mygene_cache_path("NOT_A_GENE", tmp_path).exists()
    again = fetch_mygene_annotation("NOT_A_GENE", tmp_path, offline=True)
    assert again["status"] == "not_found"


def test_enrichr_uses_multipart_parses_html_typed_json_and_caches(tmp_path):
    rows = [
        [1, "Example pathway", 0.01, 3.0, 42.0, ["GENE1", "GENE2"], 0.02],
        [2, "Second pathway", 0.03, 2.0, 20.0, ["GENE1"], 0.04],
    ]
    fake = FakeSession(
        post_responses=[
            FakeResponse(
                200,
                {"shortId": "abc", "userListId": 777},
                headers={"Content-Type": "text/html;charset=UTF-8"},
            )
        ],
        get_responses=[
            FakeResponse(
                200,
                {"KEGG_2026": rows},
                headers={"Content-Type": None},
            )
        ],
    )
    result = fetch_enrichr(["GENE1", "GENE2"], "KEGG_2026", tmp_path, session=fake)
    assert result["status"] == "ok"
    assert result["cache_status"] == "miss_written"
    assert result["terms"][0]["term"] == "Example pathway"
    assert result["terms"][0]["overlap_genes"] == ["GENE1", "GENE2"]
    assert result["terms"][0]["adjusted_p_value"] == 0.02
    post_url, post_kwargs = fake.post_calls[0]
    assert post_url.endswith("/addList")
    assert "files" in post_kwargs  # multipart, not URL-encoded form data
    assert post_kwargs["files"]["list"] == (None, "GENE1\nGENE2")
    get_url, get_kwargs = fake.get_calls[0]
    assert get_url.endswith("/enrich")
    assert get_kwargs["params"] == {"userListId": 777, "backgroundType": "KEGG_2026"}
    assert enrichr_cache_path(["GENE2", "GENE1"], "KEGG_2026", tmp_path).exists()

    cached = fetch_enrichr(["GENE1", "GENE2"], "KEGG_2026", tmp_path, offline=True)
    assert cached["status"] == "ok"
    assert cached["cache_status"] == "hit"
    assert len(fake.post_calls) == 1


def test_enrichr_rate_limit_retries_and_offline_miss(tmp_path, monkeypatch):
    monkeypatch.setattr("biomarker.annotations.time.sleep", lambda _seconds: None)
    rows = [[1, "Term", 0.01, 1.0, 2.0, ["A"], 0.01]]
    fake = FakeSession(
        post_responses=[
            FakeResponse(429, {"error": "rate limited"}, text="Too Many Requests"),
            FakeResponse(200, {"userListId": 5}),
        ],
        get_responses=[FakeResponse(200, {"KEGG_2026": rows})],
    )
    result = fetch_enrichr(["A"], "KEGG_2026", tmp_path, session=fake)
    assert result["status"] == "ok"
    assert len(fake.post_calls) == 2

    missing = fetch_enrichr(["NOT_CACHED"], "KEGG_2026", tmp_path, offline=True)
    assert missing["status"] == "missing_cache"
    assert missing["cache_status"] == "miss"


def test_annotation_bundle_offline_reports_missing_without_network(tmp_path):
    bundle = fetch_annotation_bundle(["A", "B"], tmp_path, libraries=("KEGG_2026",), offline=True)
    assert bundle["genes"] == ["A", "B"]
    assert all(entry["status"] == "missing_cache" for entry in bundle["mygene"])
    assert bundle["enrichr"]["KEGG_2026"]["status"] == "missing_cache"
