"""Deterministic PII and secret redactor for text and structured payloads."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, computed_field


def luhn_check(number: str) -> bool:
    """Validate a digit string against the Luhn checksum algorithm.

    Rejects non-digit inputs, lengths outside 13-19 digits, and all-zero strings.
    """
    digits = "".join(ch for ch in number if ch.isdigit())
    if not (13 <= len(digits) <= 19):
        return False
    if set(digits) == {"0"}:
        return False

    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


class RedactionResult(BaseModel):
    """Structured output of a PII/secret redaction pass."""

    text: str
    counts: dict[str, int] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_redactions(self) -> int:
        """Total number of redacted spans across all categories."""
        return sum(self.counts.values())

    @property
    def redacted(self) -> bool:
        """True if at least one sensitive value was redacted."""
        return self.total_redactions > 0


@dataclass(frozen=True)
class _RedactionRule:
    category: str
    pattern: re.Pattern[str]
    replacer: Callable[[re.Match[str]], str | None]


def _static_replacer(token: str) -> Callable[[re.Match[str]], str | None]:
    def _replace(_match: re.Match[str]) -> str:
        return token

    return _replace


def _credit_card_replacer(match: re.Match[str]) -> str | None:
    candidate = match.group(0)
    digits = re.sub(r"[^\d]", "", candidate)
    if luhn_check(digits):
        return "[REDACTED:CREDIT_CARD]"
    return None


def _phone_replacer(match: re.Match[str]) -> str | None:
    candidate = match.group(0)
    digits = re.sub(r"[^\d]", "", candidate)
    if 10 <= len(digits) <= 15:
        return "[REDACTED:PHONE]"
    return None


def _bearer_replacer(match: re.Match[str]) -> str | None:
    prefix = match.group(1)
    return f"{prefix}[REDACTED:BEARER_TOKEN]"


def _aws_secret_replacer(match: re.Match[str]) -> str | None:
    prefix = match.group(1)
    suffix = match.group(3)
    return f"{prefix}[REDACTED:AWS_KEY]{suffix}"


# Ordered from highest specificity to lowest to avoid overlapping partial redactions.
_DEFAULT_RULES: tuple[_RedactionRule, ...] = (
    _RedactionRule(
        category="jwt",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{4,}\.eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"
        ),
        replacer=_static_replacer("[REDACTED:JWT]"),
    ),
    _RedactionRule(
        category="aws_key",
        pattern=re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}(?![A-Z0-9])"),
        replacer=_static_replacer("[REDACTED:AWS_KEY]"),
    ),
    _RedactionRule(
        category="aws_key",
        pattern=re.compile(
            r"(?i)(aws_secret_access_key\s*[:=]\s*['\"]?)([A-Za-z0-9/+=]{40})(['\"]?)"
        ),
        replacer=_aws_secret_replacer,
    ),
    _RedactionRule(
        category="github_token",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})(?![A-Za-z0-9_])"
        ),
        replacer=_static_replacer("[REDACTED:GITHUB_TOKEN]"),
    ),
    _RedactionRule(
        category="stripe_key",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_])(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}(?![A-Za-z0-9_])"
        ),
        replacer=_static_replacer("[REDACTED:STRIPE_KEY]"),
    ),
    _RedactionRule(
        category="openai_key",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_-])sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
        ),
        replacer=_static_replacer("[REDACTED:OPENAI_KEY]"),
    ),
    _RedactionRule(
        category="bearer_token",
        pattern=re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9._~+/=-]{16,})"),
        replacer=_bearer_replacer,
    ),
    _RedactionRule(
        category="email",
        pattern=re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
        ),
        replacer=_static_replacer("[REDACTED:EMAIL]"),
    ),
    _RedactionRule(
        category="credit_card",
        pattern=re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])"),
        replacer=_credit_card_replacer,
    ),
    _RedactionRule(
        category="ssn",
        pattern=re.compile(
            r"(?<!\d)(?!000|666|9\d{2})\d{3}([- ])(?!00)\d{2}\1(?!0000)\d{4}(?!\d)"
        ),
        replacer=_static_replacer("[REDACTED:SSN]"),
    ),
    _RedactionRule(
        category="ipv4",
        pattern=re.compile(
            r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])"
        ),
        replacer=_static_replacer("[REDACTED:IPV4]"),
    ),
    _RedactionRule(
        category="phone",
        pattern=re.compile(
            r"(?<!\w)(?:"
            r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}"
            r"|"
            r"\+\d{1,3}(?:[\s.-]\d{2,4}){2,4}"
            r")(?!\d)"
        ),
        replacer=_phone_replacer,
    ),
)

ALL_CATEGORIES: frozenset[str] = frozenset(rule.category for rule in _DEFAULT_RULES)


class PIIRedactor:
    """Deterministic PII & secret redactor supporting strings and recursive containers."""

    def __init__(
        self,
        *,
        enabled_categories: Iterable[str] | None = None,
        disabled_categories: Iterable[str] | None = None,
        extra_patterns: Mapping[str, str | re.Pattern[str]] | None = None,
    ) -> None:
        enabled = (
            frozenset(enabled_categories)
            if enabled_categories is not None
            else ALL_CATEGORIES
        )
        disabled = (
            frozenset(disabled_categories) if disabled_categories is not None else frozenset()
        )
        active = enabled - disabled

        rules: list[_RedactionRule] = [r for r in _DEFAULT_RULES if r.category in active]
        if extra_patterns:
            for category, raw_pattern in extra_patterns.items():
                compiled = (
                    raw_pattern if isinstance(raw_pattern, re.Pattern) else re.compile(raw_pattern)
                )
                placeholder = f"[REDACTED:{category.upper()}]"
                rules.append(
                    _RedactionRule(
                        category=category,
                        pattern=compiled,
                        replacer=_static_replacer(placeholder),
                    )
                )
        self._rules: tuple[_RedactionRule, ...] = tuple(rules)

    def redact(self, text: str) -> RedactionResult:
        """Redact all matching PII/secret patterns from *text* and return counts."""
        if not text:
            return RedactionResult(text=text, counts={})

        counts: dict[str, int] = {}
        current = text

        for rule in self._rules:

            def _apply(match: re.Match[str], r: _RedactionRule = rule) -> str:
                replacement = r.replacer(match)
                if replacement is None:
                    return match.group(0)
                counts[r.category] = counts.get(r.category, 0) + 1
                return replacement

            current = rule.pattern.sub(_apply, current)

        return RedactionResult(text=current, counts=counts)

    def redact_text(self, text: str) -> str:
        """Convenience wrapper returning only the redacted string."""
        return self.redact(text).text

    def sanitize_with_counts(self, data: Any) -> tuple[Any, dict[str, int]]:
        """Recursively sanitize dicts, lists, tuples, sets, and strings without mutation."""
        totals: dict[str, int] = {}

        def _walk(value: Any) -> Any:
            if isinstance(value, str):
                result = self.redact(value)
                for cat, count in result.counts.items():
                    totals[cat] = totals.get(cat, 0) + count
                return result.text
            if isinstance(value, Mapping):
                return {k: _walk(v) for k, v in value.items()}
            if isinstance(value, list):
                return [_walk(item) for item in value]
            if isinstance(value, tuple):
                return tuple(_walk(item) for item in value)
            if isinstance(value, set):
                return {_walk(item) for item in value}
            return value

        sanitized = _walk(data)
        return sanitized, totals

    def sanitize(self, data: Any) -> Any:
        """Recursively sanitize nested dicts/lists/strings, returning a clean copy."""
        sanitized, _ = self.sanitize_with_counts(data)
        return sanitized
