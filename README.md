# Heuristic

*Discover executable solvers through iterative experimentation.*

**해결하고 싶은 문제를 한두 문장으로 설명하세요.** Codex가 여러 방법을 만들어 실제로 시험하고, 무엇이 왜 실패했는지 살펴본 뒤 더 나은 방법을 찾습니다. 검증에 성공하면 LLM 없이 다시 실행할 수 있는 프로그램이 남습니다.

## Codex에 이렇게 요청하세요

저장소를 Codex에서 열고 `$heuristic`으로 시작하세요. **직접 코드를 작성할 필요가 없습니다.** 데이터나 시뮬레이터가 이미 있다면 위치를 함께 알려 주세요.

**손글씨를 읽는 프로그램은 얼마나 작아질 수 있을까요?**

> $heuristic MNIST 손글씨를 95% 이상 맞히는 프로그램을 최대한 작게 만들어줘. 가중치도 크기에 포함하고, 글씨를 한 픽셀 옮겼을 때 얼마나 틀리는지도 알려줘.

**펜을 처음 한 번만 보고도 1분 동안 돌릴 수 있을까요?**

> $heuristic 시뮬레이터 속 로봇 손이 떨어지는 펜을 잡고 60초 동안 떨어뜨리지 않으면서 10바퀴 이상 돌리게 해줘. 처음 한 번만 펜을 볼 수 있어. 더 굵은 펜으로도 시험해 줘.

두 요청 모두 **실제 탐색을 실행합니다.** Codex가 필요한 패키지를 준비하고, 실행기가 공개 데이터를 받아 후보를 비교합니다. MNIST는 특징과 분류 가중치를 학습합니다. 로봇 손은 물리 모델만 내려받고 무작위로 생성한 22개 관절의 동작을 CPU MuJoCo에서 진화시킵니다. 공개 자세나 제어 규칙을 불러오지 않습니다. 펜을 60초 동안 놓치지 않고 10바퀴 돌리는 목표는 아직 달성하지 못했습니다. 검증을 통과하면 실험 폴더에 `export/solver.py`가 생깁니다. 실패하면 `report.json`에서 조건별 성공률과 원인을 확인할 수 있습니다.

[실행 조건과 결과 읽기](.agents/skills/heuristic/references/recipes.md) · [공개 연구와 접근 방식 살펴보기](.agents/skills/heuristic/references/protocol.md)

**이 저장소의 예제로 바로 시작하려면**

> $heuristic 저장소의 수식 예제로 시작해 줘. 간단한 직선이 어떤 입력에서 가장 크게 틀리는지 보고, 오차를 줄이는 식을 찾아줘. 처음 보는 범위에서도 잘 맞는지 확인하고 최종 식을 보여줘.

[스킬](.agents/skills/heuristic/SKILL.md)이 보이지 않으면 Codex에서 저장소를 다시 열어 주세요. 아래는 실행 환경을 준비하거나 실험 과정을 직접 확인할 때 참고할 내용입니다.

## 실행 환경

Linux의 Debian/Ubuntu 계열 환경에서 Python 3.11 이상과 Bubblewrap, util-linux가 필요합니다. 사용자 네임스페이스와 `bwrap --disable-userns`를 지원해야 합니다. 기본 실행기는 Python 표준 라이브러리만 사용합니다. MNIST와 로봇 손에는 선택 의존성이 필요합니다. 두 실험 모두 API 키나 GPU가 필요하지 않습니다. 아래 명령은 저장소 루트에서 실행합니다.

```bash
git clone https://github.com/hyophyop/heuristic.git
cd heuristic
sudo apt-get install python3 bubblewrap util-linux
python3 -m unittest -v
```

호스트의 `python3`와 격리 실행용 `/usr/bin/python3`를 모두 확인하세요. 일부 컨테이너나 사내 장비는 사용자 네임스페이스를 차단합니다. 이 경우 격리를 지원하는 별도의 Linux 환경을 사용하세요. 실행기는 격리를 우회하지 않습니다.

다른 프로젝트에서도 사용하려면 가상환경에 `python3 -m pip install .`로 CLI를 설치하고, `.agents/skills/heuristic/`를 대상 저장소의 `.agents/skills/` 아래로 복사하세요. CLI 명령은 `heuristic --help`입니다.

### 같은 탐색을 터미널에서 재현하기

Codex로 요청하면 아래 절차도 에이전트가 처리합니다. 직접 실행할 때는 Python 3.12 환경을 권장합니다. 기존 결과를 덮어쓰지 않도록 매번 새 폴더를 지정하세요.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[mnist,pen]'
OPENBLAS_NUM_THREADS=1 .venv/bin/heuristic discover mnist runs/mnist
.venv/bin/heuristic discover pen runs/hand --generations 24 --seed 134 --drops 12
```

### 터미널에서 자동 수식 탐색하기

아래 예제는 선형 기준선에서 출발해 보정항 3개를 비교하고, 가장 좋은 구조의 계수 6개를 시험합니다. 개발 평가 10회 후 멈춥니다. 이 탐색기는 별도의 LLM을 사용하지 않습니다.

```bash
python3 -m examples.formula.search runs/search
python3 -m heuristic list runs/search
```

제공된 예제와 기본 시드에서는 후보 6이 선택됩니다. 실제로 출력된 ID와 코드를 확인한 뒤 진행하세요. 검증은 실험당 한 번만 가능합니다.

```bash
cat runs/search/candidates/6.py
python3 -m heuristic freeze runs/search 6
python3 -m heuristic validate runs/search
python3 -m heuristic export runs/search exports/formula
```

검토한 예제 해결기는 별도 프로그램에서 다음처럼 호출할 수 있습니다.

```python
from exports.formula.solver import solve

print(solve(-2))  # -6.0
```

### 직접 만든 후보 비교하기

```bash
python3 -m heuristic init examples/scheduling runs/jobs --budget 8 --timeout 5 --memory-mb 128
python3 -m heuristic try runs/jobs examples/scheduling/shortest.py --parent 0 --hypothesis "짧은 작업 우선으로 대기 시간을 줄인다"
python3 -m heuristic list runs/jobs
python3 -m heuristic freeze runs/jobs 1
python3 -m heuristic validate runs/jobs
python3 -m heuristic export runs/jobs exports/jobs
```

실험 폴더와 내보내기 폴더는 새 경로를 사용합니다. 실패한 후보도 예산에 포함합니다. CLI 종료 코드 0은 명령 성공, 1은 후보 오류 또는 검증 실패, 2는 잘못된 설정이나 허용되지 않는 상태 전환입니다.

## Codex가 새 문제를 실험하는 방식

사용자가 목표를 설명하면 Codex가 [실행기 명세](.agents/skills/heuristic/references/runner.md)에 맞춰 다음 파일을 준비합니다.

| 파일 | 역할 |
|---|---|
| `task.py` | 신뢰할 수 있는 평가기. `cases(split, seed)`가 조건 이름·입력·정답을 생성하고 `loss(x, target, prediction)`이 유한한 비음수 손실을 반환합니다. 제약 위반 시 `ValueError`를 발생시킵니다. |
| `baseline.py` | 기준선 0번. 모든 후보는 표준 라이브러리만 쓰는 단일 파일이며 `solve(x)`로 JSON 호환 값을 반환합니다. |

`task.py`에 허용 평균 손실 `MAX_MEAN`, 허용 최악 조건군 평균 손실 `MAX_GROUP`, 적용 범위와 재검증 조건 `SCOPE`를 미리 작성합니다. 개발 입력은 고정 시드로 재생성합니다. 검증은 동결 후 `holdout` 조건을 사용합니다. 로봇 손은 새 낙하 시드를 생성하고 MNIST는 고정된 검증 이미지를 사용합니다.

| 예제 | 비교 대상 | 개발 → 검증에서 바뀌는 조건 |
|---|---|---|
| [수식 회귀](examples/formula/) | 선형 기준선과 부호를 고려한 보정항 | 큰 입력 구간의 절댓값 1~3 → 3~10 |
| [단일 기계 스케줄링](examples/scheduling/) | 입력 순서와 최단 작업 우선 규칙 | 작업 수 4·12 → 16·48 |
| [제어기 이득 선택](examples/control/) | 고정 이득 0.2와 1.0 | 구동기 이득 0.85~1.15 → 0.6~0.85 또는 1.15~1.4 |

세 예제는 공개된 합성 문제입니다. 수식 예제는 제한된 탐색 공간에서 후보를 생성합니다. 나머지 두 예제는 직접 작성한 후보를 비교합니다. 실제 환경에서의 일반화나 새로운 알고리즘 발견을 입증하지 않습니다.

## 결과 읽기

- `trials.jsonl`과 `candidates/`에 부모 ID, 가설, 코드, 해시, 입력별 손실, 최악 사례 인덱스와 실행 오류를 기록합니다. `list`는 평균 손실·최악 조건군 손실·소스 바이트·배치 시간에서 다른 후보가 모든 면에서 같거나 더 좋고 최소 한 면에서 더 나은 경우를 제외한 Pareto 후보를 표시합니다.
- `batch_ms`는 격리 환경 시작과 통신이 포함된 단일 배치 경과 시간입니다. 배포 시의 호출당 지연시간은 별도로 측정하세요. `bytes`에는 Python과 라이브러리가 포함되지 않습니다.
- `freeze`는 원장과 선택한 코드, 평가 설정을 고정합니다. `validate`는 실행 전에 `attempt.json`을 생성합니다. 중단되거나 실패해도 기회가 소진됩니다. 재탐색할 때는 새 실험과 독립적인 검증 조건을 사용하세요.
- `validation.json`의 `paired_delta`는 동일 입력에서 계산한 후보 손실과 기준선 손실의 차이 평균입니다. 음수면 개선입니다. 두 손실 한도를 모두 충족하고 기준선 평균보다 나쁘지 않아야 통과합니다.
- `export`는 검증된 `solver.py`와 `manifest.json`을 저장합니다. 적용 범위와 의존성을 검토하고 재현용으로 원래 실험 폴더를 보존하세요. 실험 및 출력 폴더는 기본적으로 Git에서 제외합니다.

## 신뢰 경계와 한계

- **평가기와 탐색 스크립트는 호스트에서 실행합니다.** 직접 검토한 코드만 사용하세요. 후보는 별도 네임스페이스에서 프로젝트 파일, 호스트 환경 변수, 외부 네트워크 없이 실행합니다. 읽기 전용 시스템 라이브러리, Python과 입력 배치를 제공하며 시간·주소 공간·출력 크기(스트림당 1 MiB)를 제한합니다. 적대적 코드에 대한 완전한 격리는 보장하지 않습니다.
- 후보는 한 프로세스에서 여러 입력을 처리할 수 있습니다. 로봇 손은 검증 시 입력 순서를 뒤집고 배치 크기를 바꿔 결과가 일치하는지도 확인합니다. 내보낸 코드를 직접 호출하면 격리되지 않습니다.
- 로컬 원장과 해시는 실수로 인한 변경을 감지합니다. 파일 소유자의 조작이나 다른 실험에서의 검증 데이터 재사용까지 방지하지 않습니다. 실제 데이터의 누출, 그룹 중복, 시계열 경계와 시뮬레이터 타당성은 과제 설계자가 확인해야 합니다.
- v0.1은 후보 수와 배치별 자원을 관리합니다. LLM 비용, 전체 연구 시간, 다중 프로세스 분산 탐색, 범용 온라인 제어 루프와 중앙 레지스트리는 포함하지 않습니다.
