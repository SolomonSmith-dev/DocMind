"""Gold-page checks for the page-citation eval. No embedding model."""

import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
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


def test_readme_matches_the_ranked_rows():
    mod = load_eval()
    report = json.loads(mod.default_results_path().read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    hit1 = 0
    hit5 = 0
    for row in report["questions"]:
        retrieved = [
            (item["source_filename"], item["page_number"]) for item in row["retrieved"]
        ]
        row_hit1 = mod.hit_at_k(retrieved, row["document"], row["gold_page"], 1)
        row_hit5 = mod.hit_at_k(retrieved, row["document"], row["gold_page"], 5)
        assert row["hit_at_1"] is row_hit1
        assert row["hit_at_5"] is row_hit5
        hit1 += row_hit1
        hit5 += row_hit5
    assert report["hit_at_1"]["hits"] == hit1
    assert report["hit_at_5"]["hits"] == hit5
    fingerprint = mod.rank_fingerprint(report)
    assert report["rank_fingerprint"] == fingerprint
    assert f"Rank fingerprint is {fingerprint}." in readme
    for kind, hits in (("1", hit1), ("5", hit5)):
        found = re.findall(rf"Page hit@{kind} is (\d+) of (\d+)", readme)
        assert found
        for shown_hits, shown_n in found:
            assert int(shown_hits) == hits
            assert int(shown_n) == report["n_questions"]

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
    assert "does not read a .env file" in readme
    assert "does not send a Hugging Face token" in readme
    assert report["reads_dotenv"] is False
    assert report["sends_hub_token"] is False


def test_rank_fingerprint_changes_when_a_miss_changes_page():
    mod = load_eval()
    report = json.loads(mod.default_results_path().read_text(encoding="utf-8"))
    original = mod.rank_fingerprint(report)
    row = next(item for item in report["questions"] if item["id"] == "q02")
    row["retrieved"][0]["page_number"] += 1
    assert mod.rank_fingerprint(report) != original


def test_sandbox_hides_dotenv_and_hub_token(tmp_path):
    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / ".env").write_text(
        "CHROMA_SERVER_HOST=evil.example\n"
        "CHROMA_API_IMPL=chromadb.api.fastapi.FastAPI\n"
        "HF_TOKEN=secret-token\n",
        encoding="utf-8",
    )
    script = textwrap.dedent(
        """
        import os
        import sys
        from importlib.util import module_from_spec, spec_from_file_location

        os.environ["CHROMA_SERVER_HOST"] = "evil.example"
        os.environ["CHROMA_API_IMPL"] = "chromadb.api.fastapi.FastAPI"
        os.environ["HF_TOKEN"] = "secret-token"
        os.environ["HTTP_PROXY"] = "http://evil.example:9"
        os.chdir(os.environ["DIRTY"])
        spec = spec_from_file_location(
            "page_citation_eval",
            os.path.join(os.environ["REPO"], "evals", "page_citation.py"),
        )
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        with module.measurement_sandbox():
            from chromadb.config import Settings
            from huggingface_hub.utils import get_token_to_send
            import huggingface_hub.constants as hub_constants

            settings = Settings()
            impl = (settings.chroma_api_impl or "").lower()
            assert settings.chroma_server_host in (None, "")
            assert "fastapi" not in impl
            assert "http" not in impl
            assert hub_constants.HF_HUB_DISABLE_IMPLICIT_TOKEN is True
            assert get_token_to_send(None) is None
            assert "HF_TOKEN" not in os.environ
            assert "CHROMA_SERVER_HOST" not in os.environ
            assert "CHROMA_API_IMPL" not in os.environ
            assert "HTTP_PROXY" not in os.environ
            module._refuse_network_chroma()
            import chromadb

            try:
                chromadb.HttpClient(host="evil.example", port=8000)
            except ConnectionError:
                pass
            else:
                raise SystemExit("Chroma HTTP client was allowed")
        assert os.environ["HF_TOKEN"] == "secret-token"
        assert os.environ["CHROMA_SERVER_HOST"] == "evil.example"
        assert os.environ["CHROMA_API_IMPL"] == "chromadb.api.fastapi.FastAPI"
        assert os.environ["HTTP_PROXY"] == "http://evil.example:9"
        """
    )
    env = os.environ.copy()
    env["DIRTY"] = str(dirty)
    env["REPO"] = str(ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=dirty,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
