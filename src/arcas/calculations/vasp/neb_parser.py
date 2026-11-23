"""VASP 이미지 출력의 공통 ionic iteration을 읽는다. 장벽 공식은 없다."""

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
# VTST 6.5.1 chain.F FORMAT 4693. 줄 시작을 고정해 ML-Forces(4696)를 제외한다.
_RESIDUAL = re.compile(
    r"^\s*FORCES:\s*max\s+atom,\s*RMS\s+([-+0-9.EeDd]+)\s+([-+0-9.EeDd]+)\s*$",
    re.I,
)
_CLIMBER = re.compile(r"^\s*NEB:\s*no climbing image found\s*$", re.I)


def _evidence(path: Path) -> dict:
    """증거의 ionic index를 보존해 이전 수렴 메시지로 마지막 frame을 승격하지 않는다."""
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
    """완결 공통 frame과 실제 stage 종료 사실을 분리해서 반환한다.

    입력값/기능
    -----------
    endpoint 평가와 commit 참조는 별도 task에서 전달합니다. moving image들에 모두
    존재하는 iteration만 band frame이며, 진행량은 불완전 마지막 출력까지 포함합니다.
    stage가 climbing이면 VTST 6.5.1 neb.F의 최대 TOTEN 규칙(330–350행)에 따라
    마지막 공통 frame의 moving image 중 최고점을 추론합니다. 같은 값이면 첫 이미지입니다.
    ARCAS의 band INCAR는 EFIRST/ELAST를 쓰지 않아 endpoint는 이 추론에 넣지 않습니다.
    반환값
    ------
    매-step trajectory용 frames와 최종 frame을 가진 StageResult.
    오류/주의
    ---------
    공통 frame이 없으면 아직 읽을 수 없는 상태입니다. 컨트롤러가 다음 poll에서 재시도합니다.
    VTST 6.5.1 chain.F의 FORMAT 4693(``FORCES: max atom, RMS``)에서 두 값을
    같은 step에 기록하되, 잔차는 NEB 투영 뒤의 원자별 힘 크기 최대값(첫 값)만 씁니다.
    RMS와 ML-Forces, 투영 전 raw force는 밴드 수렴 잔차로 쓰지 않습니다.
    VTST는 climber 번호를 출력하지 않습니다. 같은 step의 "NEB: no climbing image found"
    (neb.F 352행)가 있으면 추론하지 않습니다. endpoint를 포함한 최고점 검사는 별도입니다.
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
    """부분 SCF도 포함한 native 진행 인덱스를 반환하여 복구가 예산을 늘리지 못하게 한다."""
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
