"""Conservative path-scope classification for repository evidence invalidation."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any


_SCOPE_ORDER = (
    "implementation",
    "tests",
    "workflows",
    "dependencies",
    "documentation",
    "generated",
    "other",
)
_INVALIDATING_SCOPES = frozenset({
    "implementation", "tests", "workflows", "dependencies", "other",
})
_DEPENDENCY_FILES = frozenset({
    "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt",
    "requirements-dev.txt", "requirements-test.txt", "Pipfile",
    "Pipfile.lock", "poetry.lock", "uv.lock", "pdm.lock",
    "environment.yml", "conda-lock.yml", "Cargo.toml", "Cargo.lock",
    "package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock",
    "go.mod", "go.sum",
})
_GENERATED_ROOTS = frozenset({
    "artifacts", "benchmarks-output", "generated", "outputs", "reports",
    "results", "site",
})
_SOURCE_SUFFIXES = frozenset({
    ".py", ".pyi", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".sh", ".ps1",
})


class ChangeScopeError(ValueError):
    """A changed path cannot be classified safely."""


def _normalize_path(value: Any) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ChangeScopeError("changed paths must be non-empty normalized strings")
    if value.startswith("/") or "\\" in value:
        raise ChangeScopeError(f"changed path is not repository-relative POSIX text: {value!r}")
    path = PurePosixPath(value)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ChangeScopeError(f"changed path contains an unsafe segment: {value!r}")
    return path.as_posix()


def classify_path(path: str) -> str:
    """Classify one repository-relative path into a conservative change scope."""
    normalized = _normalize_path(path)
    parts = PurePosixPath(normalized).parts
    lower = normalized.lower()
    name = parts[-1].lower()
    suffix = PurePosixPath(name).suffix

    if lower.startswith((".github/workflows/", ".github/actions/")):
        return "workflows"
    if (
        name in _DEPENDENCY_FILES
        or lower.startswith(".github/dependabot.")
        or name.startswith("requirements") and suffix in {".txt", ".in"}
    ):
        return "dependencies"
    if (
        parts[0].lower() in {"tests", "test", "spec", "specs"}
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    ):
        return "tests"
    if (
        parts[0].lower() == "docs"
        or suffix in {".md", ".rst", ".adoc"}
        or name in {"license", "licence", "copying", "authors"}
    ):
        return "documentation"
    if parts[0].lower() in _GENERATED_ROOTS:
        return "generated"
    if (
        parts[0].lower() in {"src", "mailcpu", "scripts", "examples"}
        or suffix in _SOURCE_SUFFIXES
    ):
        return "implementation"
    return "other"


@dataclass(frozen=True)
class ChangeScopeAssessment:
    """Immutable assessment of whether changed paths invalidate execution evidence."""

    status: str
    changed_paths: tuple[str, ...]
    path_scopes: tuple[tuple[str, str], ...]
    changed_scopes: tuple[str, ...]
    invalidating_scopes: tuple[str, ...]
    complete: bool
    reason: str

    def __post_init__(self) -> None:
        if self.status not in {"current", "stale", "unknown"}:
            raise ChangeScopeError("status must be current, stale, or unknown")
        if type(self.complete) is not bool:
            raise ChangeScopeError("complete must be a boolean")
        if tuple(sorted(set(self.changed_paths))) != self.changed_paths:
            raise ChangeScopeError("changed_paths must be sorted and unique")
        if tuple(scope for scope in _SCOPE_ORDER if scope in self.changed_scopes) != self.changed_scopes:
            raise ChangeScopeError("changed_scopes must follow canonical scope order")
        if tuple(scope for scope in _SCOPE_ORDER if scope in self.invalidating_scopes) != self.invalidating_scopes:
            raise ChangeScopeError("invalidating_scopes must follow canonical scope order")
        if self.status == "unknown" and self.complete:
            raise ChangeScopeError("a complete classification cannot be unknown")
        if self.status == "stale" and not self.invalidating_scopes:
            raise ChangeScopeError("stale classification requires an invalidating scope")
        if self.status == "current" and self.invalidating_scopes:
            raise ChangeScopeError("current classification cannot contain invalidating scopes")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "virtual-layer.change-scope-assessment.v1",
            "status": self.status,
            "changed_paths": list(self.changed_paths),
            "path_scopes": [
                {"path": path, "scope": scope} for path, scope in self.path_scopes
            ],
            "changed_scopes": list(self.changed_scopes),
            "invalidating_scopes": list(self.invalidating_scopes),
            "complete": self.complete,
            "reason": self.reason,
        }


def assess_change_scope(
    changed_paths: Sequence[str],
    *,
    complete: bool = True,
    reason: str | None = None,
) -> ChangeScopeAssessment:
    """Classify a complete path set; uncertainty never becomes a fresh receipt.

    Documentation and generated-output changes do not invalidate code execution
    evidence. Implementation, tests, workflow definitions, dependencies, and
    unclassified paths invalidate conservatively.
    """
    if isinstance(changed_paths, (str, bytes)) or not isinstance(changed_paths, Sequence):
        raise ChangeScopeError("changed_paths must be a sequence of repository-relative paths")
    if type(complete) is not bool:
        raise ChangeScopeError("complete must be a boolean")
    normalized = tuple(sorted({_normalize_path(path) for path in changed_paths}))
    path_scopes = tuple((path, classify_path(path)) for path in normalized)
    changed_scopes = tuple(scope for scope in _SCOPE_ORDER
                           if any(item_scope == scope for _, item_scope in path_scopes))
    invalidating = tuple(scope for scope in _SCOPE_ORDER
                         if scope in _INVALIDATING_SCOPES and scope in changed_scopes)
    if invalidating:
        status = "stale"
        detail = reason or "Changes include scopes that invalidate execution evidence."
    elif not complete:
        status = "unknown"
        detail = reason or "Changed-file inventory is incomplete."
    else:
        status = "current"
        detail = reason or "Only documentation/generated outputs changed; execution evidence remains applicable."
    return ChangeScopeAssessment(
        status=status,
        changed_paths=normalized,
        path_scopes=path_scopes,
        changed_scopes=changed_scopes,
        invalidating_scopes=invalidating,
        complete=complete,
        reason=detail,
    )


__all__ = ["ChangeScopeAssessment", "ChangeScopeError", "assess_change_scope", "classify_path"]
