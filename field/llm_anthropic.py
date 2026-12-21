"""The Anthropic backend. For the synthetic corpus only.

`anthropic` is an optional extra (`pip install ".[anthropic]"`). It is
imported inside the call, so an install without it still loads this module.
"""

from pathlib import Path

from field.model_guard import assert_synthetic_corpus_allowed

# The largest answer one call may give. Thinking tokens count toward it.
MAX_TOKENS = 16000


def generate_anthropic_answer(
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_key: str,
    manifest_path: Path,
    collection_metadata: dict | None,
) -> tuple[str, int, int]:
    """One Messages API call. Returns (raw_answer, input_tokens, output_tokens).

    The guard runs first: it raises SyntheticCorpusGuardError before a client
    exists, so no prompt leaves this machine for a corpus that is not proven
    synthetic. The key comes from the caller (Settings), not from os.environ.
    """
    assert_synthetic_corpus_allowed(manifest_path, collection_metadata)

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    # A reply can hold thinking blocks too. Only text blocks are the answer.
    text = "".join(block.text for block in response.content if block.type == "text")
    return text, response.usage.input_tokens, response.usage.output_tokens
