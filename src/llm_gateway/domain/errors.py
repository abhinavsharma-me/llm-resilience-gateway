"""Canonical 5-Class Provider Error Taxonomy (Day 28 & Day 37)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ErrorClass(str, Enum):
    TRANSIENT_PROVIDER = "transient_provider"
    RATE_LIMIT_QUOTA = "rate_limit_quota"
    CONTEXT_OVERFLOW = "context_overflow"
    CAPABILITY_MISMATCH = "capability_mismatch"
    NON_RETRYABLE_APP = "non_retryable_app"
    SCHEMA_VALIDATION = "schema_validation"
    SILENT_DEGRADATION = "silent_degradation"
    ALL_PROVIDERS_DOWN = "all_providers_down"


@dataclass
class NormalizedLLMError(Exception):
    provider: str
    error_class: ErrorClass
    http_status: int | None = None
    vendor_code: str = "unknown"
    retry_after_sec: float | None = None
    message: str = ""
    model: str = ""

    def __str__(self) -> str:
        return (
            f"[{self.error_class.value}] provider={self.provider} model={self.model} "
            f"status={self.http_status} code={self.vendor_code}: {self.message}"
        )

    @property
    def should_failover(self) -> bool:
        return self.error_class in {
            ErrorClass.TRANSIENT_PROVIDER,
            ErrorClass.RATE_LIMIT_QUOTA,
            ErrorClass.CONTEXT_OVERFLOW,
            ErrorClass.CAPABILITY_MISMATCH,
            ErrorClass.SCHEMA_VALIDATION,
            ErrorClass.SILENT_DEGRADATION,
        }

    @property
    def impacts_circuit_breaker(self) -> bool:
        return self.error_class in {
            ErrorClass.TRANSIENT_PROVIDER,
            ErrorClass.RATE_LIMIT_QUOTA,
            ErrorClass.SILENT_DEGRADATION,
        }
