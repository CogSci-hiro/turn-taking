"""Explicit, reviewable candidate specifications for Stream D models."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CandidateModelSpec:
    """Candidate full-LMM specification.

    Nothing in this object is presented as a frozen protocol.  In particular,
    centring/scaling, the random-slope structure, and resampling remain review
    decisions.  ``run`` is required to remain numeric.
    """

    fixed_terms: tuple[str, ...] = (
        "latency",
        "log_self_duration",
        "log_other_duration",
        "run",
        "time_within_run",
    )
    tested_terms: tuple[str, ...] = ("latency", "log_self_duration")
    subject_group: str = "subject_id"
    dyad_group: str = "dyad_id"
    subject_random_terms: tuple[str, ...] = (
        "1",
        "latency",
        "log_self_duration",
    )
    independent_subject_random_effects: bool = True
    predictor_transform: str = "candidate_within_analysis_global_zscore"
    run_is_numeric: bool = True
    reml: bool = False
    maxiter: int = 300
    singular_tolerance: float = 1e-4

    @property
    def fixed_formula(self) -> str:
        return "signal ~ " + " + ".join(self.fixed_terms)

    @property
    def random_formula_label(self) -> str:
        slopes = " + ".join(self.subject_random_terms)
        operator = "||" if self.independent_subject_random_effects else "|"
        return f"(1 + {slopes.removeprefix('1 + ')} {operator} {self.subject_group}) + (1 | {self.dyad_group})"

    def reduced_for(self, tested_term: str) -> "CandidateModelSpec":
        """Drop only the tested fixed effect, retaining all random slopes.

        Retaining a tested predictor's subject slope under the fixed-effect
        null permits genuine participant-level deviations around a zero
        population mean.  Removing that slope would test a different null.
        """

        if tested_term not in self.tested_terms:
            raise ValueError(f"{tested_term!r} is not a declared tested term")
        if tested_term not in self.fixed_terms:
            raise ValueError(f"{tested_term!r} is absent from the fixed effects")
        return replace(
            self, fixed_terms=tuple(x for x in self.fixed_terms if x != tested_term)
        )

    def validate_metadata_columns(self, columns: list[str] | tuple[str, ...]) -> None:
        required = set(self.fixed_terms) | {self.subject_group, self.dyad_group}
        missing = sorted(required.difference(columns))
        if missing:
            raise ValueError(f"metadata is missing required columns: {missing}")


DEFAULT_CANDIDATE_SPEC = CandidateModelSpec()
