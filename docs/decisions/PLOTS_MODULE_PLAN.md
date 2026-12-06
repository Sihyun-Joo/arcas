# ARCAS `plots` 서브패키지 신설 — 구현 계획서

- 작성일: 2026-11-21
- 대상: `/home/sihyun/RESEARCH/01_GEN_projects/04_ARCAS`
- 조사 기준 Git commit: `cb22bc8` (+ 미커밋 SlabUnit WIP. 겹치는 파일은 `tests/unit/structures/test_layering.py` 하나다 → §13)
- 상태: 2026-11-21 사용자 승인. **단계 1–7 구현 완료, 미커밋**(§14). 사용자 결정에 따라 plots 전체를 한 번에 커밋한다.
- 새 이름(모듈·함수·YAML key)은 모두 **초안**이며 §12의 승인 대상이다.

## 0. 요약

ARCAS의 시각화 코드를 `src/arcas/plots/` 한 곳으로 모은다.

- 지금 그림 코드는 `workflows`에 흩어져 있고, 그림 스타일 설정이 `properties`의 물리 설정
  클래스 안에 섞여 있다. 이 둘을 떼어 낸다.
- `plots`는 **계산된 결과를 받아 그리기만** 한다. 물리식은 `properties`에만, 파일 읽기는
  `calculations`에만, 실행 순서와 저장 위치 결정은 `workflows`에만 둔다.
- 원자구조 렌더링은 `render.py` 한 파일에서 `mode="light" | "webgl"`로 바꾼다.
- DOS·pDOS·band structure는 VASP 출력 → `calculations` → `properties` → `plots` 순서로
  기존 계층을 그대로 따라 추가한다. 새 패키지 간 의존 방향은 생기지 않는다.

### 적용 원칙

| 원칙 | 이 계획에서의 적용 |
|---|---|
| 대원칙 [0] 패키지 수정 사전 승인 | 이 문서 승인 후 단계별로 구현한다. 단계마다 범위를 다시 확인한다 |
| [1] 패키지 함수 직접 호출 | 옛 workflow 그림 함수는 `plots` 함수로 위임하는 wrapper로 남긴다. 같은 그림을 두 곳에서 구현하지 않는다 |
| [2] 한국어 주석·docstring | 입력·기능·반환값·오류·주의사항을 기존 ARCAS 형식으로 적는다 |
| [3] 하드코딩 금지 | 글꼴·크기·색·축 여백 등 모든 스타일 값은 `configs/plots/*.yaml`에 둔다 |
| [4] 중복 금지·계층 준수 | §3의 import 규칙을 `test_layering.py`에 기계적으로 추가한다 |
| [5] 용어 일관성 | `SlabUnit`, `OrientedBulk` 등 2026-10-17 용어를 따른다. ΔE와 ΔG를 같은 축 이름으로 쓰지 않는다 |
| [6] 이름 사전 상의 | §12에서 일괄 승인받는다 |
| [7] 커밋 전 검사 | `ruff check`와 `pytest`(`multi` 환경)를 통과한 단계만 커밋한다 |
| [8] 출처 기록 | 그림마다 적용 스타일, 입력 hash, Git commit, 패키지 버전을 공용 함수로 남긴다(§7) |
| MANUAL Plot 원칙 | 기본 스타일 = Arial 6–7 pt, 89/180 mm, 닫힌 축, ○ marker, 패널 기호 **a b c**, PDF + 600 dpi PNG, 재현용 CSV |

## 1. 목적과 범위

### 1.1 우선 구현할 그림

| 분야 | 그림 | 현재 상태 |
|---|---|---|
| 원자구조 | SCALAR 방식 WebGL 렌더링(무거움) | ARCAS 밖 `scalar-rendering-kit`에만 있음 |
| 원자구조 | 같은 시점·색 규칙의 가벼운 2D 렌더링 | 없음 |
| Electrochemistry | Free energy diagram (HER/OER/ORR) | `workflows/electrocatalysis_run.py`에 있음 → 이전 |
| Electrochemistry | Volcano plot | 없음 |
| Electrochemistry | NEB path, 수렴, reaction energy diagram | `workflows/reaction_path_report.py`에 있음 → 이전 |
| Bader | 원자별 Bader 전하를 원자구조에 색으로 표시 | 없음 |
| Bader | 전하밀도 차이의 z 방향 그래프(§6.5, 정의 확인 필요) | 없음 |
| 전자구조 | DOS, pDOS, band structure | 없음 |

### 1.2 범위 밖

- VASP 입력 생성 변경(LORBIT, band 계산용 KPOINTS 등). 필요 조건만 §6.6에 적는다.
- 기존 결과 파일의 재생성. 옛 그림은 덮어쓰지 않는다.
- `workflows/tower_vasp/energy_force/validation_results.py::_plot_axis_variants`의 이전.
  Tower VASP 검증 경로라 별도 승인 후 마지막에 다룬다(§11 단계 7).

## 2. 현재 코드 조사

| 역할 | 현재 위치 | 문제 |
|---|---|---|
| FED 선 그리기 | `workflows/electrocatalysis_run.py::_draw_flat_free_energy_path` (l.46) | 그림 코드가 workflow 안에 있음 |
| FED 3×2 grid | 같은 파일 `_plot_free_energy_grid` (l.112), `run_electrocatalysis` (l.296)이 호출 | 같음 |
| FED 스타일 설정 | `properties/property_config.py::ElectrocatalysisConfig` (l.43)의 diagram 필드 / `configs/properties/electrocatalysis.yaml`의 `diagram:` | **물리 설정 클래스가 그림 스타일을 앎** |
| NEB 그림 | `workflows/reaction_path_report.py::check_plot`, `plot_path`, `plot_convergence`, `plot_diagram`, `export_report` | 그림 코드가 workflow 안에 있음 |
| NEB 스타일 설정 | `properties/property_config.py::ReactionPathConfig` (l.481)의 `plot_*` 필드 / `configs/properties/reaction_path.yaml`의 `plot:` | 같음 |
| NEB wrapper 선례 | `workflows/neb_run.py:736 plot_reaction_energy_diagram` → `plot_diagram` 위임 | 이번 이전에서 재사용할 호환 패턴 |
| 검증 parity 그림 | `workflows/tower_vasp/energy_force/validation_results.py::_plot_axis_variants` | 범위 밖(§1.2) |
| VASP 출력 읽기 | `calculations/vasp/vasp_parser.py`, 결과 dataclass는 `vasp_results.py` | 전자구조 parser를 붙일 자리 |
| 출처 기록 | `workflows/neb_run.py::_environment` (private), `config/checksums.py::file_sha256` | 공용 함수가 workflow 안에 private으로 있음 |

추가 사실:

- `matplotlib`은 기본 의존성이 아니고 `validation` extra(`matplotlib>=3.8`)에만 있다. 현재 그림
  함수들은 함수 안에서 지연 import한다.
- `tower_vasp/neb.py:862`가 campaign snapshot의 `configs/properties/reaction_path.yaml`을
  읽는다. 이미 배포된 snapshot에는 `plot:` 절이 들어 있다 → 옛 YAML을 계속 읽을 수 있어야 한다(§9).
- SCALAR kit(`01_GEN_resources/Material_rendering/scalar-rendering-kit`)은 Python 3.11
  `scalar_rendering` 환경(crystal-toolkit 2026.7.20, numpy 2.4.6, playwright 1.62.0)과 Chromium을
  고정 버전으로 요구한다. `multi` 환경에 넣을 수 없다.

## 3. 계층 설계

### 3.1 패키지 의존 방향

```
config (leaf)
  ↑
structures ──────────────┐
  ↑                      │
calculations   properties ←── adsorption
  ↑               ↑
  │             plots  (config, structures, adsorption, properties만 import)
  │               ↑
storage           │
  ↑               │
workflows ────────┘  (읽기 → 계산 → 그림 → 저장 순서를 정함)
```

| 규칙 | 내용 | 이유 |
|---|---|---|
| P1 | `plots`는 `config`, `structures`, `adsorption`, `properties`만 import한다 | 그림은 계산된 결과 객체만 받는다 |
| P2 | `plots`는 `calculations`, `storage`, `workflows`를 import하지 않는다 | 파일 형식·DB·실행 정책을 모른다 |
| P3 | `properties`, `calculations`, `structures`, `adsorption`, `storage`는 `plots`를 import하지 않는다 | 물리·저장 계층이 그림 라이브러리에 의존하지 않는다 |
| P4 | `plots/plot_config.py`는 `plots` 안의 leaf다. `plots`의 모든 `*Config`는 여기에만 둔다 | `structure_config.py`와 같은 규칙 |
| P5 | `matplotlib`, `pyvista` 등 그림 라이브러리는 `plots` 안에서만 import한다 | 다른 계층의 import 비용과 의존성을 막는다 |
| P6 | `plots`에 물리식(과전압, Fermi level 정렬, 적분, gap 등)을 쓰지 않는다 | 식은 `properties` 한 곳에만 있어야 결과와 그림이 어긋나지 않는다 |

"양방향 무지" 원칙의 확장: `workflows`는 물리식을 모르고, `properties`는 GPU·batch를 모르며,
이제 `properties`는 **그림 스타일도 모른다.**

### 3.2 `test_layering.py` 추가 검사(초안)

1. `test_plots_imports_only_allowed_packages` — P1·P2
2. `test_lower_layers_do_not_import_plots` — P3
3. `test_plot_config_is_a_leaf_module`, `test_all_plot_config_classes_live_in_plot_config` — P4
4. `test_plotting_libraries_are_imported_only_in_plots` — P5. AST로 `matplotlib`/`pyvista` import
   위치를 검사한다. 단계 2·7 이전까지는 옮기기 전 파일을 허용 목록에 두고, 이전이 끝나면 목록에서 지운다.

P6은 기계 검사가 어려우므로 리뷰 항목으로 둔다.

## 4. 모듈 구성

```
src/arcas/plots/
├── __init__.py               공개 API 조립만 (지연 import, matplotlib 미설치여도 import 가능)
├── plot_config.py            모든 plots *Config (leaf)
├── sheet.py                  공통 sheet: mm 크기, 글꼴, 닫힌 축, 패널 기호, 저장(PDF/SVG + PNG), CSV, metadata
├── render.py                 원자구조 렌더링 한 API: mode="light" | "webgl"
├── webgl_kit/                webgl mode 전용 실행 스크립트 (import하지 않는 package resource)
├── electrocatalysis.py       free energy diagram, volcano
├── reaction_path.py          NEB path, 수렴, reaction energy diagram
├── charge.py                 Bader 원자 색칠, Δρ(z) 그래프, (CDD isosurface: §6.5)
└── electronic_structure.py   DOS, pDOS, band structure (+ 옆 DOS 패널)

configs/plots/
├── sheet.yaml                공통 스타일 (MANUAL Plot 원칙 기본값)
├── render.yaml               기본 mode, 시점, 원소 색, 표시 반지름, webgl 환경 경로
├── electrocatalysis.yaml     FED·volcano 전용 값
├── reaction_path.yaml        NEB 그림 전용 값
├── charge.yaml               색 지도, 전하 범위, Δρ(z) 축
└── electronic_structure.yaml 에너지 창, 궤도 색, spin 표시
```

### 4.1 모듈 사이 의존(plots 내부)

```
plot_config ← sheet ← electrocatalysis, reaction_path, electronic_structure
plot_config ← render ← charge
              sheet  ← charge
```

`render`와 `sheet`는 서로 import하지 않는다. 원자구조 그림을 sheet 패널에 넣을 때는
`render`가 이미지 배열을 반환하고 호출하는 쪽이 `sheet`의 축에 붙인다.

### 4.2 함수 계약 공통 규칙

- 입력은 `properties`의 결과 객체(예: `ElectrocatalysisResult`, `ReactionPathSummary`)나
  `structures`의 구조 객체다. 파일 경로를 받지 않는다(파일 읽기는 `calculations` 몫).
- 반환은 `PlotSheet`(초안 이름): matplotlib `Figure`와 그림을 다시 그릴 수 있는 표 데이터
  (`pyarrow.Table` 또는 열 dict)를 함께 담는다.
- 파일 저장은 `sheet.save_sheet(sheet, directory, ...)` 한 함수만 한다. 저장 위치는 workflow가 정한다.
- 모든 함수는 `config=None`이면 `configs/plots/` 기본값을, 주어지면 그 설정을 쓴다.

## 5. 설정 설계

### 5.1 물리 설정과 그림 설정의 분리

| 현재 | 이후 |
|---|---|
| `ElectrocatalysisConfig`가 diagram 크기·dpi·글꼴·legend 위치·화살표 색까지 가짐 | `ElectrocatalysisConfig`는 보정값·평형전위·허용오차만. 그림 값은 `plots.plot_config.FreeEnergyDiagramConfig`(초안) |
| `ReactionPathConfig`가 `plot_formats`, 색, 선 굵기를 가짐 | `ReactionPathConfig`는 `peak_energy_tolerance_eV`와 workflow가 쓰는 `plot_enabled`만. 그림 값은 `plots.plot_config.ReactionPathPlotConfig`(초안) |

옛 YAML 호환은 §9.2에 적는다.

### 5.2 `configs/plots/sheet.yaml` 기본값(초안)

| key | 기본값 | 근거 |
|---|---|---|
| `font_family` | Arial | MANUAL Plot [5] |
| `font` | 기본·눈금·범례 6 pt, 축 이름 6.5 pt, 패널 기호 8 pt bold | plot-sheet skill `style.yaml`과 같은 값(사용자의 다른 그림과 통일) |
| `width_mm` | `single: 89`, `double: 180` | MANUAL Plot [5] |
| `axes_closed` | true | 네 변 모두 |
| `marker` | `o` | MANUAL Plot [7] |
| `line_style` | `-` | 계열은 색으로 구분 |
| `palette` | Okabe–Ito 8색, 단일 계열 `#4A557D` | MANUAL Plot [7]. 대상별 고정 색은 각 YAML에 둠 |
| `formats` | png, pdf, svg | 벡터는 `pdf.fonttype: 42`로 글꼴 포함 |
| `raster_dpi` | 600 | MANUAL Plot [11] |

이 기본값을 쓰면 **기존 FED 그림(12×13 inch, 13 pt, 300 dpi)의 모양이 바뀐다.** §12에서 결정한다.

### 5.3 설정 로딩

기존 `arcas.config.loader.default_config_path`, `load_yaml_mapping`을 재사용한다. 새
`configs/plots/*.yaml`은 `pyproject.toml`의 `[tool.setuptools.data-files]`에
`share/arcas/configs/plots`로 등록한다. 각 YAML은 `schema_version: 1`로 시작한다.

## 6. 기능별 설계

### 6.1 `sheet.py`

| 함수(초안) | 역할 |
|---|---|
| `new_sheet(width, height_mm, panels, config)` | mm 크기 figure와 축 배열 생성, 글꼴·닫힌 축 적용 |
| `style_context(config)` | 글꼴 등록·글씨 크기·글꼴 포함 설정 범위. Arial이 없으면 대체 글꼴로 바꾸지 않고 오류 |
| `panel_labels(sheet)` | 왼쪽 위 **a b c** (plot-sheet skill과 같은 이름) |
| `add_legend(ax, config, loc, anchor)` | 테두리 없는 범례 |
| `save_sheet(sheet, directory, stem, provenance)` | `<stem>.png/.pdf/.svg`, `<stem>.csv`(전체 정밀도), `<stem>_description.md`, `<stem>_provenance.json`. 하나라도 있으면 아무것도 쓰지 않고 오류 |

`PlotSheet`는 `table`(pyarrow)과 `description`(Markdown)이 모두 있어야 저장된다(MANUAL Plot [3]).
각 그림 함수가 패널·축·선의 뜻을 담은 설명을 넣고, 데이터 경로·통계 처리는 workflow가
`provenance`로 넘긴다. 파일 이름에 stem을 붙여 한 디렉터리에 여러 sheet가 있어도 겹치지 않게 했다.

### 6.2 `render.py` — 원자구조

```python
render_structure(structure, *, mode=None, view=None, colors=None, config=None) -> RenderedImage
```

| 항목 | `mode="light"` | `mode="webgl"` |
|---|---|---|
| 방식 | matplotlib 2D 투영(원 + 결합선, 깊이 순 정렬) | pymatgen → CrystalNN → Crystal Toolkit scene → Playwright Chromium → 투명 PNG |
| 실행 환경 | 현재 Python | `render.yaml`의 `webgl.python`(예: `scalar_rendering` 환경)을 subprocess로 실행 |
| 의존성 | matplotlib | 별도 환경 + Chromium. ARCAS 의존성에 추가하지 않음 |
| 속도 | 구조당 1 s 미만 목표 | 구조당 수 초 이상 |
| 용도 | 빠른 확인, 많은 구조의 contact sheet | 논문 그림 |

두 mode가 **함께 쓰는 정의**는 `render.py` 안의 공통 부분에 한 번만 둔다.

- 구조 정렬: a축 → x, a×b → z (slab 표면이 위를 향함)
- 시점: SCALAR 기본값(orthographic, elevation 16°, b-edge, yaw 5°)을 `render.yaml`에 둠
- 원소 색: VESTA 색표, 표시 반지름 0.80 Å, 결합 반지름 0.10 Å, cell 선 색 `#102332`
- 원자별 색 덮어쓰기(`colors`): `charge.py`의 Bader 색칠이 이 입력으로 들어온다

`webgl_kit/`은 `crystal_toolkit`을 import하므로 `multi` 환경에서 import되면 안 된다.
`render.py`는 이 스크립트를 **경로로만** 찾아 subprocess로 실행하고, 구조는 임시 JSON
(pymatgen `Structure.as_dict()`)과 설정 JSON으로 넘긴다. `test_layering.py`의 AST 검사는
이 폴더를 package 그래프에서 제외한다(`__init__.py`를 두지 않음).

SCALAR kit을 `webgl_kit/`으로 **가져올지(vendor)**, 외부 경로와 hash만 `render.yaml`에
기록할지는 §12에서 결정한다. 권장은 vendor다(ARCAS commit 하나로 렌더링 코드가 고정됨).

#### 결합 끄기와 a·b 경계 원자 (2026-11-30)

slab unit 스키매틱(slab unit → tile → stack → slab)을 ARCAS API만으로 그리려고 표시 옵션 두 개를 넣었다.
기본값(`show_bonds: true`, `show_boundary_atoms: false`)에서는 그림이 바뀌지 않는다.

| 옵션 | 동작 |
|---|---|
| `show_bonds` (기존) | 이제 webgl도 따른다. false면 kit이 빈 결합 graph(`StructureGraph.from_empty_graph`)를 쓰므로 결합과 셀 밖 결합 원자가 모두 사라진다 |
| `show_boundary_atoms`, `boundary_atom_tolerance` | 표면 역할에서 a·b 분율이 0 쪽(≤ tol)이면 +1, 1 쪽(≥ 1 − tol)이면 −1 칸 복제한다. 셀 모서리 원자는 a, b, a+b 세 개. c 방향은 만들지 않는다. (2026-12-05부터 bulk 역할은 a·b·c, 아래 절) |

- **규칙은 한 곳:** `render.boundary_images(view, config)`가 (원자 번호, 표시 좌표, 격자 이동)을 만든다. light는
  이 목록을 원래 원자와 같은 깊이 정렬에 넣고, webgl은 같은 목록을 request(`boundary_images`)로 kit에 넘긴다.
  kit(`export_structure.py --boundary-images`)은 판정하지 않고 graph 인스턴스의 `_get_sites_to_draw`를
  감싸 Crystal Toolkit 기본 결과(셀 안 원자 + 셀 밖 결합 원자)에 이 목록만 더한다.
- **Crystal Toolkit 고정값 0.05를 쓰지 않는 이유:** `_get_sites_to_draw`는 셀 면에서 분율 0.05 안의 원자를
  c 방향까지 복제한다. 진공 slab의 바닥층이 0.05 안에 들면 c 방향 이미지가 생겨 kit의 `image[2] == 0` 검사에서
  멈추고, 0.05보다 큰 판정 폭은 고를 수 없었다.
- **표:** 원자구조를 그리는 sheet(`render_structure`, Bader)는 `render.atom_table`을 쓴다. 경계 이미지도 한
  행씩 넣고 `image_a`, `image_b`(격자 이동, 원래 원자는 0)를 둔다. 등치면 그림의 깊이 틈 계산도 경계 이미지를 넣는다.
- **두 mode의 남은 차이:** 결합을 켜고 경계 원자도 켜면 light는 원래 원자끼리만 결합을 그리고, webgl은
  그려진 두 원자를 잇는 결합(경계 이미지 포함)을 그린다. (2026-12-05: bulk의 Crystal Toolkit 0.05 복제 차이는
  아래 절에서 없앴다.)
- kit의 원자별 재색칠은 원자 번호 기준이므로 경계 이미지는 원래 원자와 같은 색이다. 원래 원자와 이미지를
  다른 색으로 칠하는 그림(예: 강조 칸)은 프로젝트 스크립트에서 처리한다.

#### bulk 경계 원자와 cell 밖 원자 스위치 (2026-12-05)

CeO₂ fluorite 단위 cell(원자 12개)을 일곱 가지로 렌더해 비교한 뒤 정했다(사용자 선택 "A + cell 밖 원자 스위치").

| 경우 | 그려진 구 |
|---|---:|
| 이전 webgl bulk 기본(Crystal Toolkit 0.05 복제 + 그 복제의 결합 이웃) | 78 |
| 지금 webgl bulk 기본(복제 없음, cell 밖 결합 원자는 그림) | 38 |
| light, 경계 원자 켬 | 22 (Ce 14 + O 8, VESTA식 대칭 입방체) |
| webgl, 경계 원자 켬 + `show_outside_atoms: false` | 22 |

- **bulk도 같은 규칙:** `boundary_images`가 bulk 역할에서는 a·b·c를 모두 본다. 판정은 면까지의 거리
  (`|f| ≤ tol`이면 +1, `|f − 1| ≤ tol`이면 −1)다. bulk는 좌표를 감싸지 않으므로 cell 밖 원자를 면 위로 보지
  않게 하려는 것이다. 감싼 표면 좌표에서는 이전 규칙(`f ≤ tol`, `f ≥ 1 − tol`)과 결과가 같다. 꼭짓점 원자는 7개 복제.
- **A: 끄면 두 mode 모두 복제 없음.** `arcas_webgl.py`가 경계 이미지 목록을 비어 있어도 항상 넘기고, kit은
  목록이 오면 Crystal Toolkit의 자체 복제를 쓰지 않는다. 그래서 webgl bulk 기본 그림이 바뀌었다(위 표 78 → 38).
  표면 역할의 기본 그림은 이전과 같다.
- **`show_outside_atoms`(기본 true):** webgl은 결합을 따라 cell 밖 이웃 원자를 그린다. 결합을 켠 bulk에서는
  이 원자들이 복제될 원자를 이미 포함해서, 경계 원자를 켜도 그림이 그대로였다(38). false면 그려진 원자끼리의
  결합만 남아(Crystal Toolkit `hide_incomplete_edges`) light와 같은 방식이 된다. kit 인자는 `--no-outside-atoms`.
- 표에 `image_c` 열을 더했다(표면 역할은 항상 0).

#### webgl이 render.yaml 스타일을 따르게 함 (2026-12-01)

kit 원본은 a·b 감싸기 1e-10, VESTA 색표, 결합 반지름 0.1, cell 선 색 `#102332`를 고정해 두어 `render.yaml`을
바꿔도 webgl 그림은 그대로였다. 이제 light와 같은 값을 따른다. 기본값에서는 그림이 바뀌지 않는다(구·결합·cell
primitive가 이전과 같음을 순서와 무관하게 비교해 확인).

| `render.yaml` | webgl 처리 |
|---|---|
| `color_scheme`, 원자별 `colors` | `render_webgl_png`가 원자별 색(`StructureView.colors`)을 항상 넘긴다. `arcas_webgl.py`가 구는 tooltip `index:N`으로, 결합 반쪽은 시작점과 같은 자리의 구 색으로 칠한다(light의 결합 반쪽과 같은 규칙). Crystal Toolkit과 pymatgen의 VESTA·Jmol 색표는 109개 원소 모두 같다 |
| `bond_radius_A` | `arcas_webgl.py`가 결합 원기둥 반지름을 바꾼다 |
| `wrap_tolerance` | `export_structure.py --wrap-tolerance`. 경계 이미지 (원자 번호, 이동) 목록이 kit에서도 같은 원자를 가리킨다 |
| `show_cell` | cell 선을 첫 원자 중심의 길이 0 선 하나로 바꾼다. 선을 지우면 캡처의 화면 맞춤이 무한대 bounding box로, 그룹을 지우면 캡처의 cell 검사로 멈추기 때문이다 |
| `cell_color` | `capture_family_review.py --cell-color`. native app이 URL 값으로 cell 선 색을 칠한다 |
| `cell_radius_A` (webgl 전용, 기본 `null`) | 숫자를 주면 `arcas_webgl.py`가 cell 선 12개를 그 반지름(Å)의 `cell_color` 원기둥으로 바꾼다. WebGL 선은 브라우저가 1 px로 고정하므로 굵기는 원기둥으로만 줄 수 있다. `null`이면 1 px 선 그대로다 |
| `cell_line_width`, `atom_edge_*`, `bond_cutoff_scale` | light 전용. `cell_line_width`는 그림 위 선 굵기(pt)라 3차원 장면의 Å 반지름과 바꿀 수 없어 webgl은 `cell_radius_A`를 따로 둔다. webgl 결합은 CrystalNN이며 구 테두리가 없다 |

- 결합을 켠 webgl 그림에 원자별 색을 주면(예: Bader) 이제 결합 반쪽도 원자 색을 따른다. 이전에는 결합만
  VESTA 원소 색으로 남아 light 그림과 달랐다.
- 결합 반쪽의 시작점은 Crystal Toolkit이 구 중심과 같은 site 좌표로 쓰므로 float가 정확히 같다(slab 276개,
  bulk 480개 반쪽 모두 확인). 맞는 구가 없으면 추정하지 않고 멈춘다.

### 6.3 `electrocatalysis.py`

| 함수(초안) | 입력 | 내용 |
|---|---|---|
| `plot_free_energy_diagram(result, config)` | `ElectrocatalysisResult` | 기존 HER/OER/ORR × solv/nonsolv grid를 그대로 옮김. 평형전위·U=0 경로, PDS 화살표, η 표시 |
| `plot_volcano(points, config)` | descriptor 값·η 목록(각 점의 이름 포함) | 점은 ○, 이론 한계선은 `properties`가 계산한 선 데이터를 그대로 그림 |

Volcano의 한계선(예: ΔG_O − ΔG_OH를 descriptor로 한 OER 한계 전위)은 물리식이므로
`properties/electrocatalysis.py`에 `volcano_limit_lines(...)`(초안) 함수로 추가한다.
어떤 descriptor와 scaling relation을 기본으로 할지는 구현 전에 사용자와 정한다.

### 6.4 `reaction_path.py`

`workflows/reaction_path_report.py`의 `plot_path`, `plot_convergence`, `plot_diagram`의
그림 부분을 옮긴다. `check_plot`(설정 검증)은 `plot_config` 검증으로, `export_report`(파일 저장
조합)는 workflow에 남긴다. TS 연결 곡선은 시각화용이며 추가 NEB 에너지 표본이 아니라는
기존 주석을 유지한다.

### 6.5 `charge.py` — Bader와 전하밀도 차이

| 그림 | 필요한 계산(`properties`) | 그림(`plots`) |
|---|---|---|
| 원자별 Bader 전하 색칠 | 원자별 전하 q_i = Z_val − N_Bader, 기준 구조 대비 Δq_i | `render_structure(colors=...)`에 색 지도 적용 + colorbar 패널 |
| Δρ(z) 그래프(초안 해석) | 전하밀도 차이 Δρ = ρ(AB) − ρ(A) − ρ(B)를 xy 평면 평균한 Δρ(z), 그 누적 적분 Δq(z) | z에 따른 선 그래프, 원자층 위치 표시 |
| CDD isosurface(첨부 그림 유형) | 3D Δρ 격자 | 원자구조 위에 노랑(전자 증가)·청록(감소) 등치면 |

- 새 parser가 필요하다: Bader `ACF.dat` 읽기, CHGCAR 계열 3D 격자 읽기. 둘 다
  `calculations/vasp/`에 둔다(pymatgen `Chgcar`, `bader_analysis` 유틸 재사용 검토).
- 물리식(Δρ 계산, 평면 평균, 누적 적분, Bader 전하 차이)은 `properties/charge.py`(초안)에 둔다.
- **CDD isosurface는 방식이 미정이다.** Crystal Toolkit의 isosurface 지원은 확인하지 않았다.
  후보: (a) webgl mode에 isosurface mesh 추가, (b) light mode에서 scikit-image marching
  cubes + matplotlib 3D, (c) pyvista/VTK, (d) VESTA 파일 출력만 지원. 단계 6에서 시험 후 결정한다.
- CHGCAR는 크기가 커서 결과 디렉터리나 Wiki에 커밋하지 않는다. 그림용 CSV에는 Δρ(z)만 저장한다.

### 6.6 `electronic_structure.py` — DOS, pDOS, band structure

#### 계층 배치

| 계층 | 모듈(초안) | 역할 |
|---|---|---|
| `calculations/vasp/` | `electronic_parser.py`, 결과 dataclass는 `vasp_results.py`에 추가 | VASP 파일을 숫자 배열로 읽기. 물리 해석 없음. pymatgen `Vasprun`, `Outcar`, `Procar`를 감쌈 |
| `properties/` | `electronic_structure.py` | E − E_F 정렬, 원소·궤도별 pDOS 합산, spin 처리, band gap, d-band center |
| `plots/` | `electronic_structure.py` | DOS/pDOS 패널, band structure + 옆 DOS |
| `workflows/` | `electronic_structure_run.py` | 읽기 → 계산 → 그림 → CSV·YAML 저장 |

#### 입력 파일

| 그림 | 필요한 정보 | OUTCAR만으로 | 기본 입력 | 대체 입력 |
|---|---|---|---|---|
| Total DOS | 에너지별 상태 수 | 불가 | `vasprun.xml` | DOSCAR |
| pDOS | 원자·궤도(s/p/d/f)별 상태 수 | 불가 | `vasprun.xml` (`LORBIT = 11` 필요) | DOSCAR(LORBIT ≥ 10), PROCAR |
| Band structure | k점별 고유값 + 경로 이름 | 고유값만 있음 | `vasprun.xml` + line-mode `KPOINTS` | EIGENVAL + KPOINTS |
| Fermi level | E_F | 가능 | SCF 계산의 OUTCAR 또는 `vasprun.xml` | — |

주의사항:

- **Band structure의 0 eV 기준.** band 계산은 SCF로 전하밀도를 만든 뒤 그 밀도를 고정하고
  k 경로에서 고유값만 다시 구한다(non-SCF, `ICHARG = 11`). non-SCF 계산의 E_F는 k점이 경로
  위에만 있어 부정확하므로, **SCF 계산의 E_F를 별도 입력으로 받아** 정렬한다. 입력이 없으면 오류를 낸다.
- **Spin.** `ISPIN = 2`면 up/down을 따로 그린다(down은 음수 방향). 합산 여부는 설정으로 정한다.
- **Ce 4f (Janus, AI 추정).** Ce의 f 궤도 성분을 합산해 spin별로 그리면 Ce³⁺ 4f 점유 상태를
  볼 수 있다. 기존 Janus PDOS 결과가 `vasprun.xml`로 남아 있는지는 확인하지 않았다.
- **d-band center**는 pDOS의 1차 모멘트 ε_d = ∫E·ρ_d(E)dE / ∫ρ_d(E)dE이다(E는 E_F 기준,
  ρ_d는 d 궤도 pDOS). 적분 창은 YAML에 둔다.
- 현재 ARCAS VASP protocol YAML에는 `LORBIT`이 없다. pDOS를 쓰려면 protocol 변경이 별도로
  필요하다(이 계획 범위 밖).

## 7. 출처 기록

- 공용 출처 함수가 지금 `workflows/neb_run.py::_environment`에 private으로 있다. `plots`가
  `workflows`를 import할 수 없으므로, 이 함수를 하위 계층의 공개 함수로 옮기는 것을 제안한다.
  위치: `arcas/config/provenance.py::describe_environment(packages)`(단계 1에서 이전). `neb_run._environment`는
  기존 테스트의 monkeypatch 지점이라 얇은 wrapper로 남겼다.
- `save_sheet`가 `<stem>_provenance.json`에 쓰는 항목: 실제 적용한 스타일 설정 전체, CSV의
  sha256(`file_sha256` 재사용), 호출자가 넘긴 입력 경로와 hash, Git commit과 dirty 여부,
  ARCAS·matplotlib 버전, webgl mode면 렌더링 환경의 python 경로와 crystal-toolkit·playwright 버전.

## 8. 의존성

| 의존성 | 처리 |
|---|---|
| matplotlib | 새 extra `plots = ["matplotlib>=3.8"]`(초안). 기존 `validation` extra는 유지 |
| pymatgen | 이미 기본 의존성. 전자구조·CHGCAR parser에 재사용 |
| crystal-toolkit, playwright, Chromium | ARCAS 의존성에 넣지 않음. webgl mode에서 별도 환경으로만 사용 |
| pyvista, scikit-image | CDD 방식 결정 후에만 추가 검토 |

## 9. 호환성

### 9.1 함수

| 옛 함수 | 이후 |
|---|---|
| `workflows/electrocatalysis_run.py::_plot_free_energy_grid` | `plots.electrocatalysis.plot_free_energy_diagram` 호출로 교체 (private이므로 wrapper 불필요) |
| `workflows/reaction_path_report.py::plot_path`, `plot_convergence`, `plot_diagram` | 이름 유지, 내부는 `plots.reaction_path` 위임 |
| `workflows/neb_run.py::plot_reaction_energy_diagram` | 그대로(이미 위임 wrapper) |

### 9.2 YAML

- `configs/properties/electrocatalysis.yaml`의 `diagram:`과 `reaction_path.yaml`의 `plot:` 절은
  배포된 campaign snapshot에 들어 있다. `properties` 설정 loader는 이 절을 **읽고 보존만** 하며
  (물리 설정에는 반영하지 않음), 새 기본 YAML에서는 지운다. 옛 snapshot으로 재현할 때 workflow가
  이 절을 `plots` 설정으로 변환할지는 단계 2에서 테스트로 고정한다.
- `ElectrocatalysisConfig`의 YAML key 집합 검사(`expected_diagram_keys`)를 바꾸므로
  `schema_version`을 3 → 4로 올리고, 3은 읽기 호환으로 둔다.

### 9.3 출력

- `run_electrocatalysis`의 출력 이름 `free_energy_diagram.png`는 유지한다. PDF와 CSV가 추가된다.
- 기본 스타일을 MANUAL 원칙으로 바꾸면 같은 입력에서도 그림 모양이 달라진다. 옛 모양이
  필요하면 옛 값으로 만든 `configs/plots/` override YAML을 제공한다.

## 10. 테스트 계획

| 종류 | 내용 |
|---|---|
| 계층 | §3.2의 4개 검사 |
| 설정 | 각 `*Config`의 잘못된 값 거부, 옛 schema 읽기 호환 |
| 그림 | Agg backend로 생성, 축 개수·패널 기호·축 이름·marker 모양 확인. 픽셀 비교는 하지 않음 |
| CSV 재현 | 저장한 CSV만으로 같은 선 데이터가 나오는지 확인 |
| 저장 | 같은 이름 덮어쓰기 거부, PDF 글꼴 포함(`fonttype 42`), PNG dpi |
| 위임 | 옛 workflow 함수가 `plots` 함수를 호출하는지, 기존 workflow 테스트 통과 |
| 전자구조 | 작은 합성 `vasprun.xml`/DOSCAR fixture로 정렬·합산·gap·d-band center 수치 검증 |
| webgl | `scalar_rendering` 환경이 없으면 skip. 있으면 작은 slab 1개 렌더링 smoke test |

기존 34개 SevenNet checkpoint 환경 실패는 이 작업과 무관하며 그대로 둔다.

## 11. 단계

각 단계는 독립 커밋으로 끝내고, ruff·pytest 통과와 사용자 확인 후 다음 단계로 간다.

| 단계 | 내용 | 끝났다고 보는 조건 |
|---|---|---|
| 1 | `plots/__init__.py`, `plot_config.py`, `sheet.py`, `configs/plots/sheet.yaml`, `test_layering.py` 규칙, 출처 함수 이전(§7) | 빈 sheet를 MANUAL 규격으로 저장, 계층 테스트 통과 |
| 2 | FED·NEB 그림 이전, 설정 분리(§5.1, §9.2), volcano | 기존 electrocatalysis·NEB workflow 테스트 통과, 새 그림 PNG 직접 확인 |
| 3 | `render.py` light mode | slab·흡착 구조 contact sheet 확인 |
| 4 | `render.py` webgl mode + `webgl_kit/` | SCALAR 그림과 같은 시점·색으로 재현 |
| 5 | 전자구조: parser → properties → plots → workflow | 합성 fixture 테스트 + 실제 VASP 결과 1건으로 그림 확인 |
| 6 | Bader·Δρ(z)·CDD | Bader 색칠과 Δρ(z) 완료, CDD 방식 결정 |
| 7 | (선택) `validation_results.py::_plot_axis_variants` 이전 | Tower VASP 검증 테스트 통과 |

Janus PDOS가 급하면 단계 5를 단계 3 앞으로 옮긴다. 단계 5는 단계 1에만 의존한다.

## 12. 승인·결정이 필요한 사항

| # | 항목 | 권장안 |
|---|---|---|
| 1 | §3 계층 규칙 P1–P6과 `test_layering.py` 추가 | 승인 |
| 2 | 새 이름: `plots`, `plot_config`, `sheet`, `render`, `webgl_kit`, `charge`, `electronic_structure`(properties·plots 공통), `electronic_parser`, `electronic_structure_run`, `PlotSheet`, `RenderedImage`, `FreeEnergyDiagramConfig`, `ReactionPathPlotConfig`, `save_sheet`, `render_structure`, `plot_free_energy_diagram`, `plot_volcano`, `volcano_limit_lines`, extra `plots`, `config/provenance.py` | 개별 확인 |
| 3 | 기본 스타일을 MANUAL Plot 원칙으로 바꾸고 옛 FED 모양은 override YAML로 제공 | 승인 |
| 4 | SCALAR kit을 `webgl_kit/`으로 vendor | vendor |
| 5 | 전자구조 기본 입력 `vasprun.xml`, 대체 DOSCAR·PROCAR·EIGENVAL·OUTCAR | 승인 |
| 6 | "charge to density 그래프"가 Δρ(z)·누적 Δq(z)인지 | 사용자 확인 |
| 7 | Volcano 기본 descriptor·scaling relation | 사용자 지정 |
| 8 | 단계 순서(전자구조를 앞당길지) | Janus 일정에 따름 |
| 9 | `_environment`를 `config/provenance.py`로 옮기는 것 | 승인 |

## 13. 미확인 사항과 위험

| 항목 | 상태 |
|---|---|
| Crystal Toolkit isosurface 지원 | 확인 안 함 |
| Janus 기존 PDOS·Bader 결과의 파일 형식(`vasprun.xml`/DOSCAR/ACF.dat) | 확인 안 함 |
| `scalar_rendering` 환경이 이 PC 외 서버(HANGANG 등)에도 있는지 | 확인 안 함. 없으면 webgl mode는 로컬 전용 |
| 미커밋 SlabUnit WIP와의 충돌 | 2026-11-21 확인: 겹치는 파일은 `test_layering.py` 하나(WIP가 facade 쌍을 `slab_unit`으로 수정함). WIP 커밋 후 단계 1 시작 권장 |
| 옛 campaign snapshot의 `plot:` 절 | §9.2로 호환. 단계 2 테스트로 고정 |

## 14. 진행 기록

### 단계 1 — 2026-11-21 구현, 미커밋

| 변경 | 파일 |
|---|---|
| 공통 출처 함수 이전 | `src/arcas/config/provenance.py`(신규), `config/__init__.py` 재수출, `workflows/neb_run.py`의 `_environment`를 wrapper로 축소 |
| 스타일 설정 | `src/arcas/plots/plot_config.py::SheetConfig`, `configs/plots/sheet.yaml` |
| sheet | `src/arcas/plots/sheet.py`: `PlotSheet`, `style_context`, `new_sheet`, `add_legend`, `panel_labels`, `save_sheet` |
| 패키지 | `src/arcas/plots/__init__.py`(아무것도 미리 import하지 않음) |
| 배포 | `pyproject.toml`: extra `plots`, data-files `share/arcas/configs/plots` |
| 테스트 | `test_layering.py` 규칙 6–8(검사 5개), `tests/unit/plots/test_sheet.py`, `tests/unit/config/test_provenance.py`, `test_packaged_data_files.py`에 `configs/plots` 추가 |

- 계층 테스트 중 Nurion 제출 전 검사(`for_nurion/submission.py`)가 matplotlib 설치 여부만 확인하려고
  import하는 것을 발견했다. 그림 코드가 아니므로 `PLOTTING_AVAILABILITY_CHECKS`에 이유와 함께 등록했다.
- 검증: 새·변경 파일 ruff check 통과, 새 파일 ruff format 통과(`test_layering.py`의 format 부채
  15줄은 HEAD와 같음). 전체 pytest 41 failed / 786 passed / 2 skipped. 실패 41건은 기존 원인
  (SevenNet checkpoint 환경 35건, WIP의 `primitive_plane.py` 삭제로 `git ls-files` 경로가 깨지는 6건)이며
  단계 1로 새로 생긴 실패는 없다.
- 확인한 그림: 180 mm 2패널 demo PNG가 179.6 mm × 64.7 mm, 600 dpi. Arial, 닫힌 축, a/b, "−" 정상.
  matplotlib custom mathtext에서 위첨자(cm⁻², H⁺)가 조금 높게 놓이는 것을 확인했다. plot-sheet skill과
  같은 동작이며 읽기에는 문제없다.
- 2026-11-21 사용자 결정: 단계 1 이름(`describe_environment`, `SheetConfig`, `style_context`, `add_legend`,
  `panel_labels` 등) 허용. plots는 모든 단계를 마친 뒤 한 번에 커밋한다.
- 선행 커밋: SlabUnit 용어 변경 `7ac6e89`, 흡착종·기체 분자 기준 데이터 `5003234`. 이후 전체 pytest는
  33 failed / 796 passed / 2 skipped이며 실패는 모두 SevenNet checkpoint 환경 문제다(clean main과 같은 목록).
- `CLAUDE.md` §3 계층 그림·규칙 목록과 `configs/README.md`에 `plots`를 추가했다.
- 남은 일: `uv.lock`은 extra 추가를 아직 반영하지 않았다.

### 단계 2–7 — 2026-11-21 구현, 미커밋

| 단계 | 변경 |
|---|---|
| 2 | `plots/electrocatalysis.py`(FED·volcano), `plots/reaction_path.py`(경로·수렴·도식). `ElectrocatalysisConfig` schema 4(그림 필드 제거, `ooh_oh_scaling_eV` 추가, schema 3 읽기 호환), `ReactionPathConfig` schema 2(`peak_energy_tolerance_eV`, `plot_enabled`, `plot_formats`만, schema 1·과거 manifest는 `from_dict`로 호환). `properties/electrocatalysis.py`에 `volcano_descriptor`, `volcano_overpotential`, `volcano_apex`. workflow 함수 이름·반환값 유지(위임) |
| 3·4 | `plots/render.py` 한 파일, `mode="light" | "webgl"`. `webgl_kit/`에 SCALAR kit 원본 5개 + requirements를 hash와 함께 복사(`SOURCE_SHA256.txt`), 진입점 `arcas_webgl.py`가 scene tooltip `index:N`으로 원자별 색을 바꾼다 |
| 5 | `calculations/vasp/electronic_parser.py`(vasprun.xml 기본, DOSCAR·EIGENVAL 대체, OUTCAR E_F), `properties/electronic_structure.py`(정렬·합산·band center·gap·k 경로), `plots/electronic_structure.py`, `workflows/electronic_structure_run.py`(`run_dos`, `run_band_structure`, SCF E_F 필수) |
| 6 | `calculations/vasp/charge_parser.py`(ACF.dat, ZVAL, CHGCAR), `properties/charge.py`(q = ZVAL − N, Δρ, λ(z)·Δq(z), 법선 높이), `plots/charge.py`(Bader 색칠, Δρ(z), light 등치면), `workflows/charge_run.py` |
| 7 | `plots/parity.py`. Tower VASP `validation_results`는 위임만 하고, report 파일 목록 계약 때문에 `save_sheet(figure_only=True)`로 PNG만 쓴다 |
| 공통 | `PlotSheet.metadata`, `save_sheet(archive_existing=..., figure_only=...)`, `new_sheet(width_ratios=...)`, `format_description`. 계층 테스트의 임시 허용 목록 제거(그림 라이브러리 import는 plots와 Nurion 설치 확인 1곳뿐) |

결정한 기본값(이후 변경 가능):

- volcano: OER descriptor ΔG_O − ΔG_OH, ORR descriptor ΔG_OH, scaling c = 3.2 eV(Man et al. 2011). 세로축 −η.
- "charge to density 그래프" = 평면 적분 Δρ λ(z)와 누적 Δq(z) 두 패널.
- CDD 등치면: light mode에서 scikit-image marching cubes. webgl 등치면은 미지원(Crystal Toolkit 지원 미확인).
- SCALAR kit은 vendor. webgl Python은 `render.yaml` 또는 `ARCAS_WEBGL_PYTHON`.

검증:

- 새·변경 Python 38개 ruff check·format 통과(`validation_results.py` 51줄, `test_layering.py` 15줄 format 부채는 HEAD와 같음).
  vendored kit 파일은 `force-exclude`로 검사에서 빼고 원본 hash 일치를 확인했다.
- 전체 pytest 33 failed / 815 passed / 2 skipped(`ARCAS_WEBGL_PYTHON` 지정). 실패 33건은 clean main과 같은
  SevenNet checkpoint 환경 문제다.
- 실측 확인: Au static(vasprun.xml ↔ DOSCAR·EIGENVAL 값 일치), Janus BARE_V_MID Bader(Ce₃₉O₇₇, q 합 ≈ 0),
  webgl 렌더 약 10 s(원자별 색 바꾸기 포함). pDOS(LORBIT 11, ISPIN 2)와 line-mode band는 합성 파일로 검증했다.

남은 일·한계:

- light mode 결합은 같은 cell 안의 쌍만 그린다(webgl은 CrystalNN과 cell 밖 결합 이웃까지).
- `uv.lock`은 extra 변경(`plots`: matplotlib, scikit-image)을 반영하지 않았다.
- 실제 LORBIT 11 계산과 실제 CHGCAR 차이로는 아직 그려 보지 않았다.
- Arial이 없는 서버에서는 그림 단계가 오류로 멈춘다(MANUAL 방침). NEB의 `check_plot`은 계산 전에 이를 알린다.

### 추가: 위아래로 쌓은 pDOS — 2026-11-24 승인·구현

| 계층 | 변경 |
|---|---|
| `properties/electronic_structure.py` | `DosSelection.orbital`에 여러 궤도(한 곡선으로 합산), `DosSelection.per_atom`(원자 수로 나눔), `element_channel_groups`(원소×채널 자동 선택, DOS가 0인 채널 제외). DOS가 0인 묶음의 band center는 `None` |
| `plots/plot_config.py` | `DosPanelSpec(title, curves, colors)`, `DosStackPlotConfig`(YAML `dos_stack`), 예약 곡선 이름 `TOTAL_DOS_CURVE = "total"` |
| `plots/sheet.py` | `new_sheet(height_ratios=...)`, `add_legend(ncols=...)` |
| `plots/electronic_structure.py` | `plot_dos_stack(dos, panels)` |
| `workflows/electronic_structure_run.py` | `run_dos(layout="single" | "stack", panels=...)`. panels를 생략하면 groups가 없을 때 Total + 원소별 패널, 있을 때 Total + 그룹별 패널 |

검증: 새 테스트 3개(합산·원자당 정규화·자동 원소 패널·사용자 패널·오류). 전체 pytest 34 failed / 922 passed로
HEAD 기준(35 failed)과 비교해 새 실패 없음(실패는 로컬 ASE 3.26 고정 문제의 NEB 테스트).

### 추가: Wulff 입자 그림 — 2026-11-24 승인·구현

| 계층 | 변경 |
|---|---|
| `properties/wulff.py` | `WulffFacet`, `WulffGeometry`(`direction([uvw])`), `wulff_geometry(spacegroup, conventional_cell, facets, config)`. `facets`는 `FacetEnergy` 목록 또는 `{(h,k,l): γ}`. 대표 γ 선택과 R-trigonal 변환은 `build_wulff_result`와 같은 helper(`_representatives`, `_wulff_basis`)를 쓰도록 분리했다. pymatgen `facet.miller`는 family 대표이므로 등가면 지수는 법선에서 구한다 |
| `plots/plot_config.py` | `WulffPlotConfig`(YAML `configs/plots/wulff.yaml`) |
| `plots/wulff.py` | `plot_wulff(geometry)`, `camera_frame`, `miller_label`. 뒷면 제거 + 깊이 정렬 벡터 렌더링, Blinn–Phong 음영, 빛 방향 바닥 그림자(여러 겹으로 가장자리 번짐), orthographic/perspective |
| `workflows/wulff_run.py` | `run_wulff_figure(bulk, property_repository, output_directory)`. `run_wulff`와 같은 공간군·격자 helper(`_wulff_lattice`). 그림 import는 함수 안(matplotlib 없는 환경에서도 Wulff 계산 가능) |

조절 가능: 시점([uvw] 또는 각도, 위쪽, roll), 원근과 카메라 거리, 빛 방향·ambient·diffuse·specular·shininess,
그림자 켜기·색·진하기·번짐·겹 수·바닥 간격, 면 색(family별 지정 또는 γ 색 지도), 모서리, 범례 위치, 면 이름과 그 최소 화면 넓이.

검증: Wulff 기하·그림 테스트 6개, workflow end-to-end 1개(넓이 비율이 `run_wulff` 결과와 같음). 기존 Wulff 테스트 18개 그대로 통과.

