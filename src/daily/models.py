from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta, timezone
from typing import Any

BEIJING_TZ = timezone(timedelta(hours=8))

DEFAULT_KINDS = [
    "Paper",
    "Open Source",
    "Release",
    "Engineering",
    "Builder Signal",
    "Industry",
]

DEFAULT_TRACK_NAMES = [
    "Agent & Harness",
    "RSI",
    "Training & Post-Training",
    "AI Infra",
    "Diffusion & Multimodal",
    "Frontier",
]


@dataclass
class ValidationIssue:
    code: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "path": self.path, "message": self.message}


@dataclass
class CurationRunResult:
    curated: dict[str, Any] | None
    attempts: int
    first_pass_ok: bool
    final_ok: bool
    initial_errors: list[ValidationIssue] = field(default_factory=list)
    final_errors: list[ValidationIssue] = field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    raw_outputs: list[str] = field(default_factory=list)
    model: str = ""
    stage1_model: str = ""
    stage1_used: bool = False
    stage1_attempts: int = 0
    stage1_shortlist_count: int = 0
    stage1_macro_signals: list[str] = field(default_factory=list)
    enriched_count: int = 0
