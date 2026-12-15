"""Runtime capability audit for the Stream D statistical engines."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CapabilityAudit:
    python_packages: dict[str, str | None]
    python_imports: dict[str, bool]
    r_packages: dict[str, str | None]
    lmeeeg_single_random_intercept: bool
    lmeeeg_crossed_subject_dyad_intercepts: bool
    lmeeeg_random_slopes: bool
    notes: tuple[str, ...]

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _r_package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    expression = (
        "pkgs <- c(" + ",".join(json.dumps(name) for name in names) + "); "
        "for (p in pkgs) cat(p, if (requireNamespace(p, quietly=TRUE)) "
        "as.character(packageVersion(p)) else 'NOT_INSTALLED', '\\n')"
    )
    try:
        completed = subprocess.run(
            ["Rscript", "-e", expression],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {name: None for name in names}
    found: dict[str, str | None] = {name: None for name in names}
    for line in completed.stdout.splitlines():
        package, _, version = line.partition(" ")
        if package in found:
            version = version.strip()
            found[package] = None if version == "NOT_INSTALLED" else version
    return found


def audit_capabilities() -> CapabilityAudit:
    """Probe installed APIs rather than inferring support from package names."""

    python_packages = {
        name: _package_version(name)
        for name in ("lmeeeg", "statsmodels", "numpy", "scipy", "pandas", "mne")
    }
    single_intercept = False
    crossed_intercepts = False
    random_slopes = False
    notes: list[str] = []
    python_imports: dict[str, bool] = {}
    for name in python_packages:
        try:
            importlib.import_module(name)
            python_imports[name] = True
        except Exception as error:
            python_imports[name] = False
            notes.append(f"{name} import failed: {type(error).__name__}: {error}")
    if python_packages["lmeeeg"] is not None:
        formulas = importlib.import_module("lmeeeg.core.formulas")
        try:
            formulas.parse_mixed_formula("y ~ latency + (1|subject_id)")
            single_intercept = True
        except Exception as error:  # pragma: no cover - depends on installed API
            notes.append(f"single-intercept lmeEEG probe failed: {error}")
        try:
            parsed = formulas.parse_mixed_formula(
                "y ~ latency + (1|subject_id) + (1|dyad_id)"
            )
            # lmeEEG 0.3.x's regex can greedily accept this text while leaving
            # the first random term inside the Patsy fixed formula.  That is not
            # actual crossed-intercept support.
            crossed_intercepts = "|" not in parsed.fixed_formula
            if not crossed_intercepts:
                notes.append(
                    "crossed-intercept lmeEEG text was greedily parsed but the "
                    "subject term remained in the fixed formula"
                )
        except Exception as error:
            notes.append(f"crossed-intercept lmeEEG probe rejected formula: {error}")
        try:
            parsed = formulas.parse_mixed_formula(
                "y ~ latency + (1+latency|subject_id)"
            )
            random_slopes = (
                "|" not in parsed.fixed_formula
                and parsed.group_variable == "subject_id"
            )
        except Exception as error:
            notes.append(f"random-slope lmeEEG probe rejected formula: {error}")
    else:
        notes.append("lmeEEG is not installed")

    r_packages = _r_package_versions(("lme4", "lmerTest", "Matrix", "jsonlite"))
    if r_packages["lme4"] is not None:
        notes.append(
            "lme4 supports crossed grouping factors and independent subject slopes; "
            "the Stream D Python backend exposes the same candidate structure with "
            "statsmodels variance components."
        )
    return CapabilityAudit(
        python_packages=python_packages,
        python_imports=python_imports,
        r_packages=r_packages,
        lmeeeg_single_random_intercept=single_intercept,
        lmeeeg_crossed_subject_dyad_intercepts=crossed_intercepts,
        lmeeeg_random_slopes=random_slopes,
        notes=tuple(notes),
    )
