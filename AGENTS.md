# Tabel — Project Context & Agent Instructions

(See original spec provided by the user; this file mirrors it verbatim for
in-repo reference. Sections 1-30 describe the goal, constraints, tech stack,
schema semantics, target architecture, and development order.)

## Status snapshot (this session)

Implemented so far (steps 1-5 of Section 19's development order):

1. Schema loading — `src/schema_loader.py` + `data/schema.json`
2. Metadata generation — `src/metadata_builder.py`
3. BM25 retrieval — `src/bm25_retriever.py` (+ `src/text_utils.py` tokenizer)
4. Dense retrieval — `src/dense_retriever.py`
5. RRF hybrid fusion — `src/hybrid_retriever.py` (+ `tests/test_hybrid.py`),
   wired into `main.py` as a third column alongside BM25/Dense

Not yet implemented: schema graph reasoning, adaptive cutoff, full
evaluation suite, final CLI cleanup.

## Known environment limitation

This sandbox has no network access, so `rank-bm25` and `sentence-transformers`
(and the MiniLM model weights) could not be installed or downloaded here.
The code is written against the real APIs of both libraries and should run
as-is once `pip install -r requirements.txt` succeeds with internet access.
Tests for those two components (`tests/test_bm25.py`, `tests/test_dense.py`)
detect the missing packages and skip rather than fail, so `schema` and
`metadata_builder` tests can still be verified in this environment.
