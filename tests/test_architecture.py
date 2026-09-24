"""Enforces Hard Rule 1: the screening core is deterministic and offline.

This test reads every Python file under src/gramsaathi/core/ and fails if it
imports an LLM client, an agent framework, a network library, or the agents
package. We parse the abstract syntax tree rather than grepping text, so a
comment mentioning "requests" is fine but a real `import requests` is not.
"""

from __future__ import annotations

import ast
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "gramsaathi" / "core"

# Top-level module names the core may never import.
FORBIDDEN_MODULES = frozenset(
    {
        # LLM clients and agent frameworks
        "ollama",
        "langgraph",
        "langchain",
        "langchain_core",
        "langchain_community",
        "openai",
        "anthropic",
        "litellm",
        # Anything that can reach the network
        "requests",
        "httpx",
        "urllib",
        "urllib3",
        "http",
        "socket",
        "aiohttp",
        "ftplib",
        "telnetlib",
        "smtplib",
        "xmlrpc",
        # Model loading can reach the internet: `from_pretrained` downloads
        # weights unless told otherwise. Inference itself is offline and
        # deterministic, so torch is allowed in the core — but anything that
        # *fetches* a model lives in gramsaathi.model instead, behind the
        # Predictor protocol in core/screen.py. See decisions.md D-020.
        "transformers",
        "huggingface_hub",
        "datasets",
        "tokenizers",
    }
)

# Fully-qualified prefixes the core may never import from.
FORBIDDEN_PREFIXES = ("gramsaathi.agents", "gramsaathi.api", "gramsaathi.model")


def _imported_names(tree: ast.AST) -> list[str]:
    """Return every dotted module name imported anywhere in the file."""
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        # `from . import x` has module=None; relative imports stay inside core.
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            names.append(node.module)
    return names


def _core_files() -> list[Path]:
    return sorted(CORE_DIR.rglob("*.py"))


def test_core_directory_exists() -> None:
    assert CORE_DIR.is_dir(), f"expected the screening core at {CORE_DIR}"


def test_core_has_no_forbidden_imports() -> None:
    violations: list[str] = []

    for path in _core_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for dotted in _imported_names(tree):
            root = dotted.split(".")[0]
            if root in FORBIDDEN_MODULES:
                violations.append(f"{path.name}: imports forbidden module '{dotted}'")
            if dotted.startswith(FORBIDDEN_PREFIXES):
                violations.append(f"{path.name}: imports '{dotted}' from outside the core")

    assert not violations, (
        "Hard Rule 1 violated — the screening core must stay deterministic and offline:\n  "
        + "\n  ".join(violations)
    )


def test_core_does_not_load_models_itself() -> None:
    """The core may *run* a model but must never *fetch* one.

    `from_pretrained` downloads weights on a cache miss, which is a network call
    in the middle of a screening decision. Loading therefore lives in
    `gramsaathi.model`, and the core receives an already-built predictor.
    """
    offenders: list[str] = []
    for path in _core_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            # AST, not grep: the docstring above explains this rule and must
            # not trip it. Same reason the import scan parses rather than greps.
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "from_pretrained"
            ):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"core code calling from_pretrained: {offenders}"


def test_the_scanner_actually_catches_a_violation(tmp_path: Path) -> None:
    """A test for the test: prove the AST scan is not silently passing."""
    bad = tmp_path / "bad.py"
    bad.write_text("import requests\nfrom gramsaathi.agents import verify\n", encoding="utf-8")

    dotted = _imported_names(ast.parse(bad.read_text(encoding="utf-8")))

    assert "requests" in dotted
    assert any(name.startswith(FORBIDDEN_PREFIXES) for name in dotted)
