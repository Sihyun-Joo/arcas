"""Reads common ionic iteration output from VASP images. No barrier formula is provided."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np

from arcas.calculations.vasp.neb_results import BandFrame, StageResult
from arcas.calculations.vasp.vasp_parser import read_frames
from arcas.calculations.vasp.vasp_results import IonicFrame
from arcas.config.checksums import file_sha256

_STEP = re.compile(r"\bIteration\s+(\d+)\s*\(", re.I)
# VTST 6.5.1 chain.F FORMAT 4693. Fix line start except for ML-Forces(4696).
_RESIDUAL = re.compile(
    r"^\s*FORCES:\s*max\s+atom,\s*RMS\s+([-+0-9.EeDd]+)\s+([-+0-9.EeDd]+)\s*$",
    re.I,
)
_CLIMBER = re.compile(r"^\s*NEB:\s*no climbing image found\s*$", re.I)


def _evidence(path: Path) -> dict:
    """Preserve the ionic index to avoid promoting the last frame based on previous convergence
    messages.
    """
    result = {
        "step": 0,
        "normal": False,
        "converged_step": None,
        "residuals": {},
        "no_climber_steps": set(),
    }
    if not path.is_file():
        return result
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = _STEP.search(line)
            if match:
                result["step"] = max(result["step"], int(match.group(1)))
            lower = line.lower()
            if "general timing and accounting informations for this job" in lower:
                result["normal"] = True
            if "reached required accuracy" in lower:
                result["converged_step"] = result["step"]
            match = _RESIDUAL.search(line)
            if match:
                values = tuple(
                    float(v.lower().replace("d", "e")) for v in match.groups()
                )
                if not np.isfinite(values).all() or min(values) < 0:
                    raise ValueError("non-finite/negative native NEB force summary")
                result["residuals"][result["step"]] = values
            if _CLIMBER.match(line):
                result["no_climber_steps"].add(result["step"])
    return result


def read_band(
    directory: str | Path,
    *,
    n_images_total: int,
    expected_natoms: int,
    endpoint_frames: Sequence[IonicFrame],
    endpoint_refs: Sequence[str],
    force_source: str = "unknown",
    max_steps: int | None = None,
    stage: str = "ordinary",
) -> StageResult:
    """Return both the completed common frame and the actual stage termination fact.

    Inputs and behavior
    -------------------
    Endpoint evaluation and commit references are provided separately in a distinct task. Only
    iterations common to all moving images constitute band frames, and progress includes up to
    the incomplete final output. If the stage is climbing, the endpoint is inferred from the
    highest point in the last common frame's moving image according to the VTST 6.5.1 neb.F
    maximum TOTEN rule (lines 330–350). If the values are identical, the first image is
    considered. ARCAS's band INCAR does not use EFIRST/ELAST, so the endpoint is not included in
    this inference.
    Returns
    -------
    StageResult containing frames from a step-wise trajectory and the final frame.
    Errors and notes
    ----------------
    The frame is not available yet and cannot be read; the controller will retry in the next
    poll. In FORMAT 4693 (`FORCES: max atom, RMS`) of VTST 6.5.1 chain.F, both values are
    recorded at the same step, but the residual uses only the maximum atomic force magnitude
    (first value) after NEB projection. RMS and ML-forces, as well as raw forces before
    projection, are not used as band convergence residuals. VTST does not output climber
    numbers. Inference is not performed if "NEB: no climbing image found" (line 352 of neb.F)
    exists at the same step. Endpoint-inclusive maximum point checks are handled separately.
    """
    if stage not in {"ordinary", "climbing"}:
        raise ValueError("stage must be ordinary or climbing")
    if (
        isinstance(n_images_total, bool)
        or not isinstance(n_images_total, int)
        or n_images_total < 3
    ):
        raise ValueError("n_images_total must be integer >= 3")
    if (
        len(endpoint_frames) != 2
        or len(endpoint_refs) != 2
        or any(not str(v) for v in endpoint_refs)
    ):
        raise ValueError("two immutable endpoint frames/references are required")
    if not all(frame.electronic_converged for frame in endpoint_frames):
        raise ValueError("endpoint SCF convergence is required")
    root = Path(directory).expanduser().resolve()
    per_image = []
    facts = []
    hashes = []
    for index in range(1, n_images_total - 1):
        sub = root / f"{index:02d}"
        values = read_frames(
            sub, expected_natoms=expected_natoms, force_source=force_source
        )
        per_image.append({frame.step: frame for frame in values})
        facts.append(_evidence(sub / "OUTCAR"))
        hashes.append(
            (str((sub / "OUTCAR").relative_to(root)), file_sha256(sub / "OUTCAR"))
        )
    common = sorted(set.intersection(*(set(values) for values in per_image)))
    if not common:
        raise ValueError("no complete common ionic frame across moving images")
    frames = tuple(
        BandFrame(
            step,
            (
                endpoint_frames[0],
                *(values[step] for values in per_image),
                endpoint_frames[1],
            ),
            (str(endpoint_refs[0]), str(endpoint_refs[1])),
        )
        for step in common
    )
    final = frames[-1]
    extra = []
    for name in ("OUTCAR", "vasp.stdout"):
        path = root / name
        if path.is_file():
            extra.append(_evidence(path))
            hashes.append((name, file_sha256(path)))
    consumed = max([fact["step"] for fact in facts + extra] + [final.step])
    normal = all(fact["normal"] for fact in facts)
    converged = (
        normal
        and consumed == final.step
        and any(fact["converged_step"] == final.step for fact in facts + extra)
    )
    residuals = [
        fact["residuals"][final.step][0]
        for fact in facts
        if final.step in fact["residuals"]
    ]
    residual = max(residuals) if len(residuals) == len(facts) else None
    no_climber = stage == "climbing" and any(
        final.step in fact["no_climber_steps"] for fact in facts + extra
    )
    climber = (
        max(
            range(1, n_images_total - 1),
            key=lambda index: final.images[index].free_energy_eV,
        )
        if stage == "climbing" and not no_climber
        else None
    )
    evidence = tuple(
        label
        for label, ok in (
            ("normal_termination", normal),
            ("native_required_accuracy", converged),
            ("common_ionic_frame", True),
            ("inferred_energy_rule", climber is not None),
            ("no_climbing_image_found", no_climber),
        )
        if ok
    )
    history = tuple(
        (step, max(fact["residuals"][step][0] for fact in facts))
        for step in common
        if all(step in fact["residuals"] for fact in facts)
    )
    return StageResult(
        final,
        converged,
        normal,
        max_steps is not None and consumed >= max_steps and not converged,
        consumed,
        residual,
        climber,
        evidence,
        tuple(hashes),
        frames,
        history,
    )


def read_progress(directory: str | Path, *, n_images_total: int) -> dict:
    """Return a native progress index including partial SCF iterations to prevent recovery from
    exceeding the budget.
    """
    root = Path(directory)
    paths = [root / f"{index:02d}" / "OUTCAR" for index in range(1, n_images_total - 1)]
    if not paths or any(not path.is_file() for path in paths):
        raise ValueError("all moving OUTCAR files are needed to resolve progress")
    values = [_evidence(path) for path in paths]
    if any(row["step"] < 1 for row in values):
        raise ValueError("native progress is unknown")
    return {
        "consumed_steps": max(row["step"] for row in values),
        "source_hashes": {
            str(path.relative_to(root)): file_sha256(path) for path in paths
        },
    }
