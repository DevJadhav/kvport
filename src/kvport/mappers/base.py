"""Shared mapper protocol constants."""

from __future__ import annotations

from kvport.mappers.ridge import PAPER_BASELINE_LAMBDA, intercept_policy_hash

INTERCEPT_FIT = "fit"
INTERCEPT_NONE = "none"

__all__ = ["INTERCEPT_FIT", "INTERCEPT_NONE", "PAPER_BASELINE_LAMBDA", "intercept_policy_hash"]
