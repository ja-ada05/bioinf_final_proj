"""Cached, no-key-needed biological annotations from MyGene.info and Enrichr.

Network access is opt-in. The GUI passes ``offline=True`` in cache-only mode;
the preparation script is the path that populates the JSON cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

from .config import DEFAULT_CACHE_DIR, DEFAULT_ENRICHR_LIBRARIES

MYGENE_URL = "https://mygene.info/v3/query"
ENRICHR_BASE = "https://maayanlab.cloud/Enrichr"
MYGENE_FIELDS = "symbol,name,summary,entrezgene,type_of_gene,genomic_pos"
_USER_AGENT = "biomarker-panel-finder/0.1 (local educational project)"
_enrichr_lock = threading.Lock()
_last_enrichr_call = 0.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_symbol(gene: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", gene.strip()) or "unknown"


def mygene_cache_path(gene: str, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    return Path(cache_dir) / "annotations" / "mygene" / f"{_safe_symbol(gene)}.json"


def _session(session: Any | None) -> Any:
    if session is not None:
        return session
    s = requests.Session()
    s.headers.update({"User-Agent": _USER_AGENT})
    return s


def fetch_mygene_annotation(
    gene: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    offline: bool = False,
    session: Any | None = None,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """Fetch or load a MyGene.info summary for one human gene symbol."""
    gene = gene.strip()
    path = mygene_cache_path(gene, cache_dir)
    if path.exists():
        cached = _read_json(path)
        cached["cache_status"] = "hit"
        return cached
    if offline:
        return {
            "gene": gene,
            "status": "missing_cache",
            "cache_status": "miss",
            "source": "MyGene.info v3",
        }

    client = _session(session)
    params = {"q": f"symbol:{gene}", "species": "human", "fields": MYGENE_FIELDS, "size": 3}
    last_error = ""
    for attempt in range(3):
        try:
            response = client.get(MYGENE_URL, params=params, timeout=timeout)
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}"
                time.sleep(1.5 * (attempt + 1))
                continue
            response.raise_for_status()
            payload = response.json()
            hits = payload.get("hits", [])
            exact = next(
                (h for h in hits if str(h.get("symbol", "")).casefold() == gene.casefold()),
                hits[0] if hits else None,
            )
            if exact is None:
                result: dict[str, Any] = {
                    "gene": gene,
                    "status": "not_found",
                    "fetched_at": _utc_now(),
                    "source": "MyGene.info v3",
                    "query": {"symbol": gene, "species": "human"},
                    "hit": None,
                }
            else:
                clean = {
                    key: exact.get(key)
                    for key in ("symbol", "name", "summary", "entrezgene", "type_of_gene", "genomic_pos")
                    if exact.get(key) is not None
                }
                result = {
                    "gene": gene,
                    "status": "ok",
                    "fetched_at": _utc_now(),
                    "source": "MyGene.info v3",
                    "query": {"symbol": gene, "species": "human"},
                    "hit": clean,
                    "total_hits": payload.get("total"),
                }
            _write_json_atomic(path, result)
            result["cache_status"] = "miss_written"
            return result
        except Exception as exc:  # keep app usable if an API is temporarily unavailable
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
    return {
        "gene": gene,
        "status": "error",
        "cache_status": "miss",
        "error": last_error,
        "source": "MyGene.info v3",
    }


def enrichr_cache_path(
    genes: Iterable[str],
    library: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> Path:
    gene_set = sorted({g.strip().upper() for g in genes if g.strip()})
    digest = hashlib.sha256("\n".join(gene_set).encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / "annotations" / "enrichr" / library / f"genes_{len(gene_set)}_{digest}.json"


def _wait_for_enrichr_slot(min_interval: float = 2.0) -> None:
    global _last_enrichr_call
    with _enrichr_lock:
        now = time.monotonic()
        wait = min_interval - (now - _last_enrichr_call)
        if wait > 0:
            time.sleep(wait)
        _last_enrichr_call = time.monotonic()


def _parse_enrichr_terms(rows: list[list[Any]]) -> list[dict[str, Any]]:
    terms: list[dict[str, Any]] = []
    for row in rows:
        if len(row) < 7:
            continue
        overlap = row[5]
        if isinstance(overlap, str):
            overlap_list = overlap.split(";")
        elif isinstance(overlap, list):
            overlap_list = [str(x) for x in overlap]
        else:
            overlap_list = []
        terms.append(
            {
                "rank": int(row[0]),
                "term": str(row[1]),
                "p_value": float(row[2]),
                "odds_ratio": float(row[3]) if isinstance(row[3], (int, float)) else None,
                "combined_score": float(row[4]) if isinstance(row[4], (int, float)) else None,
                "overlap_genes": overlap_list,
                "overlap_count": len(overlap_list),
                "adjusted_p_value": float(row[6]) if isinstance(row[6], (int, float)) else None,
            }
        )
    return terms


def fetch_enrichr(
    genes: Iterable[str],
    library: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    offline: bool = False,
    session: Any | None = None,
    timeout: float = 40.0,
    description: str = "Biomarker panel feasibility project",
) -> dict[str, Any]:
    """Return Enrichr over-representation results for a gene panel and library.

    Enrichr's documented multipart upload is used. Its response body is JSON even
    though some deployments return a text/html content type, so the body is parsed
    explicitly. Results (including empty results) are cached on disk.
    """
    genes = [str(g).strip().upper() for g in genes if str(g).strip()]
    path = enrichr_cache_path(genes, library, cache_dir)
    if path.exists():
        cached = _read_json(path)
        cached["cache_status"] = "hit"
        return cached
    if offline:
        return {
            "status": "missing_cache",
            "cache_status": "miss",
            "library": library,
            "genes": genes,
            "terms": [],
            "source": "Enrichr",
        }

    client = _session(session)
    use_throttle = session is None
    last_error = ""
    for attempt in range(4):
        try:
            if use_throttle:
                _wait_for_enrichr_slot()
            upload = client.post(
                f"{ENRICHR_BASE}/addList",
                files={
                    "list": (None, "\n".join(genes)),
                    "description": (None, description[:240]),
                },
                timeout=timeout,
            )
            if upload.status_code == 429:
                last_error = "HTTP 429 (rate limited on addList)"
                time.sleep(3.0 * (attempt + 1))
                continue
            upload.raise_for_status()
            uploaded = upload.json()
            user_list_id = uploaded.get("userListId")
            if user_list_id is None:
                raise ValueError(f"Enrichr addList response lacked userListId: {str(uploaded)[:200]}")

            if use_throttle:
                _wait_for_enrichr_slot()
            response = client.get(
                f"{ENRICHR_BASE}/enrich",
                params={"userListId": user_list_id, "backgroundType": library},
                timeout=timeout,
            )
            if response.status_code == 429:
                last_error = "HTTP 429 (rate limited on enrich)"
                time.sleep(3.0 * (attempt + 1))
                continue
            response.raise_for_status()
            payload = response.json()
            rows = payload.get(library, []) if isinstance(payload, dict) else []
            terms = _parse_enrichr_terms(rows)
            result = {
                "status": "ok",
                "fetched_at": _utc_now(),
                "source": "Enrichr",
                "library": library,
                "genes": genes,
                "terms": terms,
                "n_terms_returned": len(terms),
            }
            _write_json_atomic(path, result)
            result["cache_status"] = "miss_written"
            return result
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(2.0 * (attempt + 1))
    return {
        "status": "error",
        "cache_status": "miss",
        "error": last_error,
        "library": library,
        "genes": genes,
        "terms": [],
        "source": "Enrichr",
    }


def fetch_annotation_bundle(
    genes: Iterable[str],
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    libraries: Iterable[str] = DEFAULT_ENRICHR_LIBRARIES,
    offline: bool = False,
) -> dict[str, Any]:
    """Fetch/cache MyGene summaries and Enrichr results for one panel."""
    gene_list = [str(g).strip() for g in genes if str(g).strip()]
    mygene = [fetch_mygene_annotation(g, cache_dir, offline=offline) for g in gene_list]
    enrichr = {
        library: fetch_enrichr(gene_list, library, cache_dir, offline=offline)
        for library in libraries
    }
    return {
        "genes": gene_list,
        "generated_at": _utc_now(),
        "mygene": mygene,
        "enrichr": enrichr,
        "offline_requested": bool(offline),
    }
