# Tabel

Given a natural-language question about an e-commerce database, identify and
rank the minimum set of tables required to answer it — no SQL generation, no
hosted LLM API, fully local.

**Status:** in progress. Steps 1-5 of the development plan are done (schema
loading, metadata generation, BM25, dense retrieval, RRF hybrid fusion).
Schema-graph reasoning and adaptive cutoff are not implemented yet — see
`AGENTS.md` for the full spec and remaining steps.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

This runs the four baseline queries through BM25, Dense, and the RRF hybrid
fusion, and prints the top-5 ranking from each, then drops into an
interactive prompt for ad-hoc questions.

## Run tests

```bash
python -m pytest tests/ -q
```

(`tests/test_bm25.py` and `tests/test_dense.py` skip gracefully if
`rank-bm25` / `sentence-transformers` aren't installed yet. `tests/test_hybrid.py`
covers the RRF fusion logic itself with fake rankers so it runs regardless,
plus one end-to-end check that's skipped under the same condition.)

## Architecture (current)

```
Natural-language query
        │
        ├──> BM25Retriever   (rank_bm25, tokenizes on underscores/case) ──┐
        │                                                                 ├──> HybridRetriever (RRF)
        └──> DenseRetriever  (sentence-transformers/all-MiniLM-L6-v2,     │
                               cosine similarity via normalized dot)  ────┘
```

All three rankers work against the same per-table metadata text built by
`MetadataBuilder` from `data/schema.json` (table description, concepts,
columns, primary key, foreign keys). `HybridRetriever` (`src/hybrid_retriever.py`)
fuses the BM25 and Dense rankings via Reciprocal Rank Fusion: each table's
fused score is the sum, over both rankers, of `1 / (k + rank)` — using rank
position rather than raw score sidesteps the fact that BM25 scores and
cosine similarities live on incomparable scales. Default `k=60`, the
commonly-used RRF constant.

Planned next (see AGENTS.md §12-15):
- `schema_graph.py` (NetworkX) for FK-based bridge-table reasoning, used
  conservatively — not blind neighbor expansion
- Adaptive cutoff instead of a fixed top-k
- Full precision/recall/F1/MRR evaluation suite

## Schema

18-19 tables (see `data/schema.json`) covering customers, addresses,
sellers, categories, products, inventory/warehouses, orders/order items,
payments, shipments, returns/refunds, coupons, reviews, and the
non-purchase interaction tables (cart, wishlist, recently viewed,
recommendations) — the last four are deliberately kept semantically
distinct from a completed purchase.

> Note: the source spec's prose says "18 tables" but its own enumerated
> table list contains 19 entries (`recommendation_log` included). This repo
> follows the enumerated list, per "treat the original supplied schema as
> the source of truth."

## Design decisions

- **BM25 tokenizer** lowercases and splits on underscores so
  `refund_status` matches queries containing "refund" or "status"
  separately.
- **Dense embeddings are normalized** (`normalize_embeddings=True`) so
  cosine similarity reduces to a plain NumPy dot product.
- Table metadata (not just table names) is embedded/indexed, per the
  requirement that metadata quality matters more than raw table names.
- No hosted LLM API is used anywhere in this system.

## Limitations (current)

- No schema-graph reasoning yet, so multi-hop joins (e.g., customer →
  order → order item → product → review) rely entirely on whatever BM25/
  dense surface individually.
- No adaptive cutoff yet — the dev CLI just shows a fixed top-5 for
  inspection.
- Developed and reviewed in a sandboxed environment without internet
  access, so `rank-bm25` and `sentence-transformers` (and the MiniLM model
  weights) have not been installed/downloaded or execution-tested here;
  code targets their documented public APIs and should run once installed
  in an environment with network access.
