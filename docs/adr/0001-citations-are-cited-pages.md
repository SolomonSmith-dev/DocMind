---
status: proposed
---

# Citations are the pages the answer names, not the retrieved sources

`/api/ask` returns every retrieved chunk as a "citation", so the list shows what retrieval found, not what the answer used. We will split the response: `sources` holds the retrieved Sources, and `citations` holds only the Cited pages that the answer text names. This breaks the old response shape (the web CitationCard changes in the same PR), but the old name misled users and made an answer-level eval meaningless. Declared citations (pages the LLM lists in structured output) are measured in the eval only, and they replace text parsing only if the eval shows they score better.
