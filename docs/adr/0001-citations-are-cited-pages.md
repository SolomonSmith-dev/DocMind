---
status: accepted
---

# Citations are the pages the answer names, not the retrieved sources

`/api/ask` returns every retrieved chunk as a "citation", so the list shows what retrieval found, not what the answer used. We will split the response: `sources` holds the retrieved Sources, and `citations` holds only the Cited pages that the answer text names. This breaks the old response shape (the web CitationCard changes in the same PR), but the old name misled users and made an answer-level eval meaningless. Declared citations (pages the LLM lists in structured output) are measured in the eval only, and they replace text parsing only if the eval shows they score better.

Built in ticket 47 (`src/docmind/core/cited_pages.py`, `src/docmind/api/ask.py`, the web `AskPanel`). A Cited page takes its file name from the highest-ranked Source with that page, or "" when none has it. The Ollama-down fallback and every refusal return Sources (none for a refusal) and an empty `citations`. The eval runner reads both lists when it looks for a leak, so its rows are the same for either shape (`field/tests/test_eval_scoring_pin.py`).
