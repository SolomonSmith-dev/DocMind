# DocMind

DocMind answers questions about uploaded PDFs and shows which pages the answer comes from. This glossary names the parts of a cited answer and how the evals score them.

## Language

### Answers

**Source**:
A passage of a document, with its page number, that retrieval returned for a question.
_Avoid_: Retrieved chunk, citation

**Cited page**:
A page number that the answer text names, such as "page 3", read as a page of the document the question was asked about.
_Avoid_: Citation (alone), reference, source

**Declared citation**:
A page that the LLM lists in its structured output as a page it used.
_Avoid_: Cited page, source

### Evals

**Gold page**:
The one page of an eval document that holds the evidence for an eval question.
_Avoid_: Answer page, correct page, ground truth

**Page hit@k**:
An eval question where one of the top k Sources comes from the gold page.
_Avoid_: Accuracy, recall

**Citation hit**:
An eval question where the gold page is among the answer's cited pages.
_Avoid_: Accuracy, answer hit

**Stray citation**:
A cited page that is not the gold page of the eval question.
_Avoid_: Wrong citation, false positive
