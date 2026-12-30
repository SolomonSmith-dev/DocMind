"""Settings that must agree across the repo. Reads files only: no model, no network."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_IMAGES = ("Dockerfile", "field/deploy/Dockerfile.ingest")
WORKFLOWS = (".github/workflows/ci.yml", ".github/workflows/e2e.yml")
EXACT_TAG = re.compile(r":\d+\.\d+\.\d+(-[a-z]+)?$")


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _python_minor() -> str:
    spec = tomllib.loads(_text("pyproject.toml"))["project"]["requires-python"]
    match = re.fullmatch(r">=(\d+\.\d+)", spec)
    assert match, f"requires-python {spec!r} is not '>=X.Y'"
    return match.group(1)


def test_one_python_version_everywhere():
    minor = _python_minor()
    ruff = tomllib.loads(_text("pyproject.toml"))["tool"]["ruff"]["target-version"]
    assert ruff == "py" + minor.replace(".", "")
    for workflow in WORKFLOWS:
        versions = re.findall(r"python-version:\s*[\"']?([^\s\"'#]+)", _text(workflow))
        assert versions, f"{workflow} sets no python-version"
        assert set(versions) == {minor}, f"{workflow}: {versions}"
    for dockerfile in PYTHON_IMAGES:
        tags = re.findall(r"^FROM python:(\S+)", _text(dockerfile), re.MULTILINE)
        assert len(tags) == 1, f"{dockerfile} needs one python base image"
        assert re.fullmatch(re.escape(minor) + r"\.\d+-slim", tags[0]), tags[0]


def test_field_images_are_pinned():
    for dockerfile in (*PYTHON_IMAGES, "web/Dockerfile"):
        tags = re.findall(r"^FROM\s+(\S+)", _text(dockerfile), re.MULTILINE)
        assert tags, f"{dockerfile} has no FROM line"
        for tag in tags:
            assert EXACT_TAG.search(tag), f"{dockerfile}: {tag} is not pinned"
    images = re.findall(
        r"^\s+image:\s*(\S+)", _text("docker-compose.field.yml"), re.MULTILINE
    )
    assert images, "field compose names no image"
    for image in images:
        assert EXACT_TAG.search(image), f"field compose: {image} is not pinned"


def test_every_pip_audit_ignore_has_a_reason():
    ci = _text(".github/workflows/ci.yml")
    assert ci.count("--ignore-vuln") == 1, "ignore only through the ignores=( ) list"
    block = re.search(r"ignores=\(\n(.*?)\n\s*\)", ci, re.DOTALL)
    assert block, "ci.yml has no ignores=( ... ) list"
    lines = [
        line.strip()
        for line in block.group(1).splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines, "the ignore list is empty: remove the pip-audit wrapper"
    for line in lines:
        assert re.fullmatch(r"(PYSEC|GHSA|CVE)-[\w-]+\s+# .{30,}", line), (
            f"an ignore needs an ID and a reason of 30 characters or more: {line!r}"
        )
