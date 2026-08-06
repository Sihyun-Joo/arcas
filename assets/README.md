# ARCAS assets

반복해서 사용하는 대용량 입력 데이터와 모델 checkpoint를 이 디렉터리에 둡니다.

```text
assets/
├── databases/
│   ├── bulk/                       # Bulk 구조 DB
│   └── adsorbates/                 # Adsorbate 구조 DB
├── models/
│   └── sevennet/                   # SevenNet checkpoint
└── lookups/                        # 사람이 읽을 수 있는 작은 기준값·실행 표
```

현재 포함된 자산은 `resources/artifacts.yaml`에 원본 경로, 파일 크기와 SHA-256 checksum을
기록했습니다. 원본 파일을 갱신할 때는 파일만 덮어쓰지 말고 manifest의 checksum과 provenance도
함께 갱신해야 합니다.

## 중요한 구분

- `assets/`: 큰 DB, 모델, 반복 사용 데이터
- `resources/`: schema, template, artifact manifest처럼 작고 사람이 검토할 수 있는 자료
- `configs/`: 사용자가 계산마다 선택하거나 수정하는 YAML 설정

`adsorbates.pkl`은 기존 adslab 계보에서 가져온 86종의 구조·SMILES·binding index·기준 반응식을
보존합니다. 각 값은 `(Atoms, smiles, binding_indices, reaction_string)` 4-tuple이며 숫자 reference
energy는 포함하지 않습니다. Reference energy는 반드시 `CalculationMethod`에 연결된
`assets/lookups/adsorbate_reference_energies.yaml`의 reference set에서만 가져와야 합니다.

`execution_batch_profiles.yaml`은 원자 수에 따른 batch 크기 또는 GPU당 ASE worker 수를
저장합니다. 현재 표의 기준 장비는 **NVIDIA RTX 6000 Ada Generation 48 GB**이며,
기존 calibration 파일이 보고한 총 VRAM `50,962 MB`도 YAML에 함께 기록했습니다. GPU,
model, modal, method, task가 일치하지 않는 표를 자동으로 대신 사용하지 않습니다.

Pickle은 로드할 때 Python 객체를 실행할 수 있으므로 출처를 신뢰할 수 있는 이 파일만 읽어야
합니다. 새 ARCAS의 장기 저장 포맷은 이후 명시적 schema를 가진 형식으로 변환할 예정입니다.

현재 대용량 binary는 일반 Git에 올리지 않도록 `.gitignore`에 포함되어 있습니다. 로컬 ARCAS
디렉터리에는 실제 파일이 존재하지만, 원격 저장소에 함께 배포하려면 Git LFS 또는 별도 artifact
배포 방식을 사용해야 합니다.
