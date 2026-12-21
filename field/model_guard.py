"""The synthetic-corpus guard for the Anthropic backend.

Document text may leave this machine only when the corpus is proven
synthetic. The proof has two halves that must agree: `manifest.json` says
`synthetic: true`, and the Chroma collection was filled from that exact
manifest (`field-ingest` stamps `synthetic` and `manifest_sha256` on the
collection). Anything else fails closed.
"""

import hashlib
import json
from pathlib import Path


class SyntheticCorpusGuardError(RuntimeError):
    """The corpus is not proven synthetic. No text goes to Anthropic."""


def assert_synthetic_corpus_allowed(
    manifest_path: Path, collection_metadata: dict[str, object] | None
) -> None:
    """Raise SyntheticCorpusGuardError unless the corpus is proven synthetic.

    `collection_metadata` comes from `core.retrieval.get_collection_metadata`.
    It is None when the collection does not exist, and None fails.
    """
    try:
        manifest_bytes = Path(manifest_path).read_bytes()
        manifest = json.loads(manifest_bytes)
    except (OSError, ValueError) as exc:
        raise SyntheticCorpusGuardError(
            f"cannot read the corpus manifest at {manifest_path}"
        ) from exc
    # `is not True`: the string "true" or the number 1 does not count.
    if not isinstance(manifest, dict) or manifest.get("synthetic") is not True:
        raise SyntheticCorpusGuardError(
            f"the corpus manifest at {manifest_path} is not marked synthetic"
        )
    if not collection_metadata or collection_metadata.get("synthetic") is not True:
        raise SyntheticCorpusGuardError(
            "the Chroma collection is missing or not marked synthetic"
        )
    if (
        collection_metadata.get("manifest_sha256")
        != hashlib.sha256(manifest_bytes).hexdigest()
    ):
        raise SyntheticCorpusGuardError(
            "the Chroma collection was not ingested from this corpus manifest"
        )
