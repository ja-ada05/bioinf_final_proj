"""Download the two verified GEO cohorts and build validated processed caches."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biomarker.config import DEFAULT_CACHE_DIR, EXTERNAL_ACCESSION, PRIMARY_ACCESSION
from biomarker.data_loader import deduplicate_technical_replicates, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-parse raw family-SOFT files")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    for accession in (PRIMARY_ACCESSION, EXTERNAL_ACCESSION):
        print(f"[prepare] {accession}")
        ds = load_dataset(accession, args.cache_dir, refresh=args.refresh, download=True)
        print(f"  title: {ds.title}")
        print(f"  platform: {ds.platform}; arrays: {ds.n_arrays}; samples: {ds.class_counts()}")
        print(f"  unique patients: {ds.n_patients}; usable single-symbol genes: {ds.n_genes_usable}")
        print(f"  values checked log2-like range: {float(ds.expression.min().min()):.3f} to {float(ds.expression.max().max()):.3f}")
        if accession == EXTERNAL_ACCESSION:
            dedup_expr, dedup_meta = deduplicate_technical_replicates(ds)
            print(
                f"  technical-replicate dedup: {ds.n_arrays} -> {len(dedup_expr)} rows; "
                f"{int((dedup_meta['n_arrays'] > 1).sum())} patient/tissue groups averaged"
            )
    print("[prepare] done")


if __name__ == "__main__":
    main()
