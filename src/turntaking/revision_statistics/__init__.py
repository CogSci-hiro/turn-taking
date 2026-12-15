"""Versioned statistical analyses for the eLife Section 1 revision.

This package is deliberately isolated from the legacy mixed-effect entrypoints.
Its defaults are candidate settings, not a frozen scientific protocol.
"""

from .spec import CandidateModelSpec, DEFAULT_CANDIDATE_SPEC

__all__ = ["CandidateModelSpec", "DEFAULT_CANDIDATE_SPEC"]
