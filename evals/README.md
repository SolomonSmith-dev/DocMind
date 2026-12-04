# Page-citation eval

Twenty questions, each with one gold page. The runner reports whether retrieval returns that page. It does not call Ollama or any other language model, and it does not spend an API key.

## What is measured

`python evals/page_citation.py` builds a PDF from each file in `corpus/`, then calls `ingest_pdf`, `store_chunks`, and `retrieve_chunks` (top 5, the product default). A hit is a retrieved chunk whose file name and page number match the gold page. Re-ranking is not called. The embedding model is whatever `generate_embeddings` uses by default.

The measured rates are written to `results/page_citation.json` and copied into the repository README. Per-question pages and scores are only in the JSON file.

`--check-only` checks that each evidence string is on the gold page of the source text and of the extracted PDF, and on no other page. It does not load the embedding model.

Pages with no question are distractors. Several questions sit next to similar passages (the ages required for representative, senator, and president; democracy and republic in Federalist No. 10; the two emancipation wordings).

Three questions reuse a distinctive phrase from the gold page: q03 ("the most common and durable source of factions"), q04 ("no cure for the mischiefs of faction"), and q13 ("the judicial power of the United States"). Five gold pages are one chunk because they are shorter than the 500-character chunk: q01, q12, q13, q14, and q15. Fourteen of the 44 pages are one chunk. The Gettysburg Address is a single page, so any chunk from that file is the gold page.

## Run

From the repository root, with the package installed (`pip install -e ".[dev]"`):

```bash
python evals/page_citation.py --check-only
python evals/page_citation.py
```

The score run changes to an empty directory before it imports ChromaDB or the embedding library, drops `CHROMA_*`, proxy, and Hub token variables, and sets `HF_HUB_OFFLINE=1` plus `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`. It replaces Chroma's HTTP client with one that raises, so `get_client` uses the in-process client and does not send a heartbeat. It does not read a .env file and does not send a Hugging Face token. It uses a local cache of `all-MiniLM-L6-v2` and in-process ChromaDB. If those weights are not already cached, the run stops. It does not connect to port 8000.
