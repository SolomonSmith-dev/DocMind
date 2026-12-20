from pathlib import Path

import pytest

from field.corpus.make_corpus import DEFAULT_VENDORED_DIR, build_corpus


@pytest.fixture(scope="session")
def seed42_corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The seed-42 corpus in a temp folder.

    The 80 files are in the returned folder. ``manifest.json`` and
    ``ground_truth_pages.json`` are in its parent.
    """
    files_dir = tmp_path_factory.mktemp("harbor_ridge") / "files"
    build_corpus(42, files_dir, DEFAULT_VENDORED_DIR)
    return files_dir
