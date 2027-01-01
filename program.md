# autoresearch · Windows + NVIDIA Ada Lovelace

LLM이 단일 GPU에서 학습 실험을 진행합니다. Windows PowerShell에서 실행하세요. 처음에는 `uv sync --locked`와 `uv run --locked train.py --smoke-test`로 환경을 확인하세요. GPU 메모리가 부족하면 `--batch-size 4` 또는 `--batch-size 2`를 선택하고 비교하는 실험에 동일한 옵션을 사용하세요.

## 설정(Setup)

새 실험을 설정하려면 사용자와 함께 다음을 진행하세요:

1. **실행 태그 합의** — 새 연구를 시작할 때는 오늘 날짜를 바탕으로 사용하지 않은 태그를 제안하세요. 기존 실험을 이어갈 때는 해당 태그와 기록을 유지하세요.
2. **브랜치 확인** — 작업 트리와 원격 상태를 확인하세요. `dec31-ada` 연구는 E001까지의 결과를 `main`에 병합했으므로 E002부터 `main`에서 이어갑니다. 새 연구를 별도로 진행할 때는 깨끗한 `main`에서 `git switch -c autoresearch/<tag>`를 실행하세요.
3. **작업 범위 내(in-scope) 파일 읽기**: 이 레포지토리는 작습니다. 전체 맥락을 파악할 수 있도록 다음 파일들을 읽으세요:
   - `README.md` — 레포지토리의 배경 정보.
   - `prepare.py` — 고정 상수, 데이터 준비, 토크나이저, 데이터로더, 평가. 수정하지 마세요.
   - `train.py` — 당신이 수정하는 파일. 모델 아키텍처, 옵티마이저, 학습 루프.
4. **데이터 존재 확인**: `~/.cache/autoresearch/`에 데이터 샤드(shard)와 토크나이저가 있는지 확인하세요. 없으면 `uv run --locked prepare.py --download-workers 3`로 준비하세요. 처음에는 약 1GB를 내려받습니다.
5. `results.tsv`가 없으면 아래 헤더로 만드세요. 기존 결과를 보존하고 첫 실행 후 기준 점수를 기록합니다.
6. **확인 후 시작**: 설정에 문제가 없는지 확인받으세요.

확인을 받으면 실험을 시작하세요.

## 실험 진행

E203부터 Python 3.14와 PyTorch 2.16.0+cu135를 사용합니다. 재현할 때는 `uv sync --locked`와 `uv pip check`로 설치를 확인합니다. E202 이전 환경과 비교할 때는 Python과 의존성도 함께 바뀌었다고 밝힙니다.

폭과 깊이는 `--width`와 `--depth`로 독립적으로 조절합니다. 예를 들어 `uv run --locked train.py --depth 6 --width 768 --batch-size 4 --sdpa flash --seed 42 --max-vram-mib 12288`을 사용합니다. GPU에서 처음 실행하는 큰 구성은 같은 옵션에 `--smoke-test`를 추가해 확인합니다. 사전 검사와 짧은 연산 진단에는 정식 BPB 점수를 부여하지 않습니다.

동일한 코드로 여러 설정을 비교할 때는 옵션을 포함한 실행 명령과 커밋을 함께 보존하세요. 깊이와 폭을 비교하는 그룹 안에서는 시드, SDPA, GPU 배치, 갱신당 토큰 수를 고정합니다. GPU 배치를 조정한 실험은 다른 조건의 실험과 구분합니다. 메모리 수치는 최대 할당량과 최대 예약량을 구분하며, `results.tsv`에는 기존처럼 최대 할당량을 사용합니다.

각 실험은 단일 GPU에서 실행됩니다. 학습 스크립트는 **고정된 5분의 시간 예산(time budget)** 동안 실행됩니다. 이는 실제 경과 시간(wall clock) 기준의 학습 시간이며 앞의 11개 준비 스텝과 최종 평가 시간은 별도입니다. `uv run --locked train.py`로 실행합니다.

**해도 되는 것:**
- `train.py` 수정 — 당신이 편집하는 유일한 파일입니다. 모델 아키텍처, 옵티마이저, 하이퍼파라미터, 학습 루프, 배치 크기, 모델 크기 등 무엇이든 바꿀 수 있습니다.

**하면 안 되는 것:**
- `prepare.py` 수정. 이 파일은 읽기 전용입니다. 고정된 평가, 데이터 로딩, 토크나이저, 학습 상수(시간 예산, 시퀀스 길이 등)가 들어 있습니다.
- 새 패키지 설치나 의존성 추가. 이미 `pyproject.toml`에 있는 것만 사용할 수 있습니다.
- 평가 하네스(evaluation harness) 수정. `prepare.py`의 `evaluate_bpb` 함수가 정답 기준(ground truth)이 되는 지표입니다.

**목표는 단순합니다. 가장 낮은 val_bpb를 얻는 것입니다.** 시간 예산이 고정되어 있으므로 측정 구간은 300초를 채운 첫 스텝에서 끝납니다. 아키텍처, 옵티마이저, 하이퍼파라미터, 배치 크기, 모델 크기 등 무엇이든 바꿀 수 있습니다. 유일한 제약은 코드가 크래시(crash) 없이 실행되고 시간 예산 안에 끝나야 한다는 것입니다.

**VRAM**은 GPU의 물리 메모리 한도 내에서 관리하세요. 의미 있는 val_bpb 개선을 위해 어느 정도 늘어나는 것은 괜찮지만, 급격하게 불어나서는 안 됩니다.

**단순성 기준**: 다른 조건이 모두 같다면 단순할수록 좋습니다. 지저분한 복잡성을 더하는 작은 개선은 그만한 가치가 없습니다. 반대로 무언가를 제거했는데 결과가 같거나 더 좋다면 훌륭한 성과입니다. 단순화로 얻은 승리입니다. 변경을 유지(keep)할지 평가할 때는 복잡성 비용과 개선 폭을 저울질하세요. val_bpb가 0.001 개선되지만 땜질식(hacky) 코드 20줄이 추가된다면? 아마 그만한 가치가 없습니다. 코드를 삭제해서 val_bpb가 0.001 개선된다면? 무조건 유지하세요. 개선은 거의 0이지만 코드가 훨씬 단순해진다면? 유지하세요.

첫 실행에서는 학습 스크립트를 그대로 실행해 기준 점수를 얻으세요.

## 출력 형식

RTX 4060 Ti 16GB에서 기본 설정으로 실행한 [첫 학습](https://github.com/cheonan-agent/autoresearch-windows-ada/commit/d05e6a3a413039992456128057f26671fa77f7e2)의 출력입니다.

```text
---
val_bpb:          1.765440
training_seconds: 307.1
total_seconds:    543.4
peak_vram_mb:     6316.7
tokens_per_sec:   56345
total_tokens_M:   23.1
num_steps:        44
num_params_M:     50.3
depth:            8
```

출력에서 `training_seconds`는 측정 구간만 나타냅니다. `total_seconds`에는 준비와 평가도 포함됩니다. PowerShell에서 요약을 확인하세요.

```powershell
Select-String -LiteralPath run.log -Pattern '^(val_bpb|peak_vram_mb|tokens_per_sec):'
```

## 결과 기록

`results.tsv`는 탭으로 구분한 다섯 열을 사용합니다. 열 이름과 첫 실행 결과는 다음과 같습니다.

```tsv
commit	val_bpb	memory_gb	status	description
d05e6a3	1.765440	6.2	keep	Windows Ada baseline, cuDNN SDPA, batch 8
```

1. `commit`에는 실험한 코드의 7자리 Git 커밋 해시를 적습니다.
2. `val_bpb`는 소수점 여섯 자리까지 기록합니다. 실행이 실패하면 `0.000000`을 사용합니다.
3. `memory_gb`는 `peak_vram_mb`를 1,024로 나눈 GiB 값입니다. 소수점 첫째 자리까지 기록하고, 실패하면 `0.0`을 사용합니다.
4. `status`는 `keep`, `discard`, `crash` 중 하나입니다.
5. `description`에 실험 내용을 짧은 영어 문구로 적습니다. 문구에 탭이나 줄바꿈을 넣지 마세요.

## 에이전트 커밋과 GitHub 푸시

Codex가 작성한 각 커밋은 본문 아래에 빈 줄을 두고 공동 작성자 한 줄로 끝냅니다. **현재 세션의 실제 모델명과 추론 강도(effort)**를 함께 적으세요. 다음 줄은 한 세션의 예시입니다.

```text
Co-Authored-By: Codex GPT-6.3-Astra (persistent) <codex@openai.com>
```

모델이나 강도가 바뀌면 해당 값을 반영하세요. GitHub에 푸시하기 전에 `git log --format="%h %s%n%(trailers:key=Co-Authored-By)" origin/main..HEAD`로 이번 작업의 커밋을 확인하세요. 원본에서 가져온 기록과 다른 기여자의 커밋은 유지합니다.

## 실험 루프

`dec31-ada`의 실험 후보는 실행 전에 로컬 커밋으로 보존합니다. `main`에는 채택한 학습 코드와 [연구 일지](RESEARCH.md)를 푸시합니다. 기각하거나 실패한 실험은 일지에 가설, 변경값, 결과, 판단 근거를 남깁니다.

합의한 범위에서 다음 과정을 반복합니다.

1. `git status --short --branch`와 `git log -1 --oneline`으로 현재 브랜치와 커밋을 확인하세요.
2. 실험 아이디어에 따라 코드를 직접 고쳐 `train.py`를 조정하세요.
3. 실험 변경만 커밋하세요. 앞서 설명한 공동 작성자 표기를 포함합니다.
4. `uv run --locked train.py *> run.log`로 실험하고 `$LASTEXITCODE`를 확인하세요. 로그는 로컬에서만 사용합니다.
5. `Select-String -LiteralPath run.log -Pattern '^(val_bpb|peak_vram_mb):'`로 결과를 읽으세요.
6. 종료 코드가 0이 아니거나 평가 결과가 없으면 `Get-Content -LiteralPath run.log -Tail 50`으로 Python 스택 트레이스를 읽고 수정을 시도하세요. 몇 차례 시도한 뒤에도 제대로 작동하지 않으면 포기하세요.
7. `results.tsv`에 한 행을 추가하세요. `results.tsv`와 `run.log`는 커밋에서 제외하세요.
8. `val_bpb`가 낮아졌다면 이 커밋을 다음 실험의 기준으로 삼으세요.
9. `val_bpb`가 같거나 나빠지면 해당 실험에서 직접 바꾼 `train.py`만 직전 기준으로 복구하세요.

요컨대 당신은 이것저것 시도해 보는 완전히 자율적인 연구자입니다. 효과가 있으면 유지(keep)하고, 없으면 폐기(discard)하세요. 이렇게 브랜치를 전진시키면서 반복해 나가는 것입니다. 어떤 식으로든 막혔다는 느낌이 들면 이전 지점으로 되감을(rewind) 수 있지만, 하더라도 아주아주 드물게만 해야 합니다.

준비 단계와 검증에는 GPU에 따라 수 분이 더 걸립니다. `Get-Content -LiteralPath run.log -Tail 5`와 `nvidia-smi`로 진행 상태를 확인하세요. 평가 중에는 요약이 나올 때까지 로그가 잠시 멈춥니다.

**크래시**: 실행 중 크래시가 나면(OOM, 버그 등) 스스로 판단하세요. 사소하고 고치기 쉬운 문제라면(예: 오타, import 누락) 고쳐서 다시 실행하세요. 아이디어 자체가 근본적으로 잘못된 것이라면 그냥 건너뛰고, tsv에 상태를 "crash"로 기록한 뒤 다음으로 넘어가세요.

사용자가 지정한 실험 횟수와 시간 한도를 지키세요. 연속 실험을 요청하면 그 범위 안에서 매번 다시 묻지 않고 진행하며, 중단을 요청하면 멈추세요. 아이디어가 떨어지면 코드에서 언급된 논문이나 이전 실험 기록을 살펴보세요.

실험 주기는 같은 GPU에서 측정한 `total_seconds`를 기준으로 예상하세요.
