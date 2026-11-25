"""Stable, privacy-safe exception types for the release analysis.

Every user-facing failure carries a machine-readable ``error_code``.  Error
messages deliberately exclude filesystem locations; this keeps CLI failures
useful without leaking author or VM identity into review artifacts.
"""

from __future__ import annotations

import re


_POSIX_ABSOLUTE_PATH = re.compile(r"(?<![A-Za-z0-9:])/(?:[^\s]+)")
_WINDOWS_ABSOLUTE_PATH = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:[A-Z]:[\\/]|\\\\)[^\s]+"
)


def _privacy_safe_message(message: object) -> str:
    """Return text with common absolute-path forms removed.

    Call sites should still avoid placing paths in messages.  This final guard
    prevents an accidentally forwarded ``OSError`` string from exposing an
    absolute local path.
    """

    text = str(message)
    text = _WINDOWS_ABSOLUTE_PATH.sub("<absolute-path>", text)
    text = _POSIX_ABSOLUTE_PATH.sub("<absolute-path>", text)
    return text


class AuditError(RuntimeError):
    """Base class for deterministic, machine-classifiable audit failures.

    The two-argument form is canonical.  The one-argument form is supported so
    internal invariant checks can use the subclass default without losing a
    stable code.
    """

    default_error_code = "AUDIT_ERROR"

    def __init__(self, error_code: str, message: str | None = None) -> None:
        if message is None:
            message = error_code
            error_code = self.default_error_code
        self.error_code = str(error_code)
        self.message = _privacy_safe_message(message)
        super().__init__(self.message)

    def __str__(self) -> str:
        return f"[{self.error_code}] {self.message}"


class InputValidationError(AuditError):
    """A frozen input or its identity metadata violates the contract."""

    default_error_code = "INPUT_VALIDATION_ERROR"


class ContractValidationError(AuditError):
    """The analysis contract, schema, or authorization gate is invalid."""

    default_error_code = "CONTRACT_VALIDATION_ERROR"


class ScientificInvariantError(AuditError):
    """A mathematical or numeric invariant failed."""

    default_error_code = "SCIENTIFIC_INVARIANT_ERROR"


class PackagingError(AuditError):
    """An anonymous or deterministic release-packaging guard failed."""

    default_error_code = "PACKAGING_ERROR"
