"""Provenance records for generated IGSN metadata."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from llm_client import LLMResponse, sha256_text

PROVENANCE_SUFFIX = ".provenance.json"


def _git_revision() -> Optional[str]:
    """The commit the pipeline ran at, so the prompts are recoverable too."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _git_dirty() -> Optional[bool]:
    """True if tracked or new files differ from gitRevision."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal", "--", "*.py"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return bool(result.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return None


class ProvenanceRecorder:
    """Collects one entry per pipeline pass for a single source document."""

    def __init__(self, source_file: Path, source_text: str):
        self.source_file = source_file
        self.source_text = source_text
        self.started_at = datetime.now(timezone.utc)
        self.passes: list[dict] = []
        self.findings: list[dict] = []
        self.changes: list[str] = []
        self.evaluation: Optional[dict] = None
        self.loading: dict = {}
        self.enrichment: Optional[dict] = None
        self.error: Optional[str] = None
        self.last_response: Optional[LLMResponse] = None

    def record_pass(self, name: str, response: LLMResponse, prompt: str) -> None:
        entry = {"pass": name, "promptChars": len(prompt)}
        entry.update(response.provenance())
        self.passes.append(entry)
        self.last_response = response

    def record_failed_pass(self, name: str, error: str, prompt: str) -> None:
        """A model call without a usable answer, e.g. cut off at the token limit."""
        self.passes.append({"pass": name, "promptChars": len(prompt), "error": error})

    def record_findings(self, findings: list) -> None:
        self.findings.extend(f.as_dict() for f in findings)

    def record_loading(self, document) -> None:
        """Format and loader warnings of the source document."""
        self.loading = document.provenance()

    def record_changes(self, changes: list[str]) -> None:
        """Where postprocessing overrode or dropped model output."""
        self.changes.extend(changes)

    def record_evaluation(self, summary: dict) -> None:
        self.evaluation = summary

    def build(self) -> dict:
        try:
            file_hash = hashlib.sha256(self.source_file.read_bytes()).hexdigest()
        except OSError:
            file_hash = None
        return {
            "generatedBy": "igsn_helper",
            "error": self.error,
            "gitRevision": _git_revision(),
            "gitDirty": _git_dirty(),
            "generatedAt": self.started_at.isoformat(),
            "source": {
                "filename": self.source_file.name,
                "fileSha256": file_hash,
                "sha256": sha256_text(self.source_text),  # of the text the loader extracted
                "chars": len(self.source_text),
                **self.loading,
            },
            "passes": self.passes,
            "postprocessing": self.changes,
            "enrichment": self.enrichment,
            "evaluation": self.evaluation,
            "validation": {
                "findings": self.findings,
                "errorCount": sum(1 for f in self.findings if f["severity"] == "error"),
            },
        }

    def write(self, json_output_file: Path) -> Path:
        """Write the sidecar next to the record it describes."""
        target = json_output_file.with_suffix("")
        target = target.parent / f"{target.name}{PROVENANCE_SUFFIX}"
        target.write_text(
            json.dumps(self.build(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target
