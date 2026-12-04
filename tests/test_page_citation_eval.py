"""Gold-page checks for the page-citation eval. No embedding model."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_eval():
    path = ROOT / "evals" / "page_citation.py"
    spec = importlib.util.spec_from_file_location("page_citation_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gold_page_is_unique_in_the_source_and_in_the_pdf(tmp_path):
    mod = load_eval()
    questions = mod.load_questions(mod.questions_path())
    pages = mod.source_pages_by_doc(mod.corpus_dir())

    assert mod.gold_errors(questions, pages) == []

    extracted = mod.extracted_text_by_doc(pages, tmp_path)
    assert mod.check_extracted_evidence(questions, extracted) == []
    assert sum(len(doc_pages) for doc_pages in pages.values()) == 44


def test_hit_requires_the_gold_file_and_the_gold_page():
    mod = load_eval()
    retrieved = [("other.pdf", 2), ("federalist-10.pdf", 2)]

    assert mod.hit_at_k(retrieved, "federalist-10.txt", 2, 5) is True
    assert mod.hit_at_k(retrieved, "federalist-10.txt", 2, 1) is False
    assert mod.hit_at_k([("federalist-10.pdf", 3)], "federalist-10.txt", 2, 5) is False


def test_repeated_evidence_is_rejected():
    mod = load_eval()
    pages = {"a.txt": ["alpha token", "beta token"]}
    questions = []
    for number in range(1, 21):
        questions.append(
            {
                "id": f"q{number:02d}",
                "document": "a.txt",
                "gold_page": 1,
                "question": f"question {number}",
                "evidence": "alpha token",
            }
        )
    errors = mod.gold_errors(questions, pages)
    assert any("repeats an evidence string" in error for error in errors)


def test_readme_matches_the_measured_results():
    mod = load_eval()
    report = json.loads(mod.default_results_path().read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    for line in mod.published_lines(report):
        assert line in readme
    assert report["metric"] == "retrieval_page_hit_rate"
    assert report["llm_called"] is False
    assert report["ollama_called"] is False
    assert report["rerank_called"] is False
    assert report["top_k"] == 5
    assert report["embedding_model"] in readme
    assert "This score is retrieval only." in readme
    assert "Ollama was not called." in readme
    assert "Re-ranking was off." in readme
    assert "does not score a generated answer" in readme
    assert f"{report['n_pages']} pages" in readme
    assert "python evals/page_citation.py" in readme
