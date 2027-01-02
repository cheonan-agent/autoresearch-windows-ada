# autoresearch for Windows + NVIDIA Ada Lovelace

Windows PowerShell에서 NVIDIA GPU 한 장으로 GPT를 학습하고, 검증 데이터의 바이트당 비트 수(`val_bpb`)로 실험을 비교합니다. 값이 낮을수록 좋습니다.

[karpathy/autoresearch](https://github.com/karpathy/autoresearch)의 [한국어판](https://github.com/cheonan-agent/autoresearch/tree/0309b02414446f64c7723395181de2a95ab7daca)을 바탕으로 만든 독립 저장소입니다. 원본의 [데이터 준비와 평가 코드](prepare.py), 2,048토큰 문맥, 기본 300초 학습 예산을 유지합니다.

**[RTX 4060 Ti 실험 일지](RESEARCH.md)**에서 현재 채택한 코드, 검증 BPB, 처리량, 사용 메모리와 각 실험의 판단 근거를 확인할 수 있습니다. 기본 학습 시간은 5분이고 기본 모델은 4층·폭 384입니다.

[장시간 학습 비교](RESEARCH.md#장시간-학습-비교)에서 1시간은 **8층·폭 640**(BPB 0.998526), 2시간은 **8층·폭 768**(0.969429)이 가장 낮은 점수를 기록했습니다. 2시간에 8층·폭 640의 BPB는 0.969656으로 차이가 약 0.00023에 그쳤고, 처리량은 폭 768보다 33.45% 높았습니다. 시간별로 비교한 후보가 다르고 각 장시간 실험은 시드 42로 한 번씩 실행했습니다.

## PowerShell에서 시작하기

**검증 환경**은 Windows x64, GeForce RTX 4060 Ti 16GB, Python 3.14.10, PyTorch 2.16.0+cu135입니다. 저장소의 `.python-version`은 Python 3.14를 선택합니다. `pyproject.toml`에서 torch에만 [PyTorch cu135 인덱스](https://download.pytorch.org/whl/cu135/torch/)를 지정하고 나머지는 PyPI에서 가져옵니다. 재현에는 저장소에 포함된 `uv.lock`을 사용하세요. CUDA 13.5를 지원하는 드라이버가 필요합니다. 실험 PC의 드라이버 버전은 621.47입니다.

```powershell
git clone https://github.com/cheonan-agent/autoresearch-windows-ada.git
Set-Location autoresearch-windows-ada
uv sync --locked
uv run --locked train.py --smoke-test
```

마지막 명령은 임의 토큰으로 BF16 순전파와 역전파를 두 번 수행합니다. AdamW와 Muon이 가중치를 바꾸고 토큰별 평가 손실이 유한하면 `GPU smoke test passed`를 출력합니다. 학습 데이터는 받지 않습니다.

### 실제 학습과 검증

```powershell
uv run --locked prepare.py --download-workers 3
uv run --locked train.py
```

- 첫 명령은 [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) 훈련 샤드 10개와 고정 검증 샤드 1개를 받습니다. 전체 다운로드는 약 1GB입니다. `$HOME\.cache\autoresearch`에 데이터와 토크나이저가 있으면 재사용합니다.
- 두 번째 명령은 준비 단계 11스텝을 거치고, 학습 시간이 300초에 도달하는 스텝까지 실행한 뒤 20,971,520토큰을 평가합니다. 준비와 평가에 걸리는 시간은 300초에 포함되지 않습니다.
- 실험 결과는 마지막 요약에서 확인합니다. `val_bpb`는 검증 점수, `tokens_per_sec`는 준비 단계 이후 처리량, `peak_vram_mb`는 PyTorch가 할당한 최대 GPU 메모리(MiB)입니다. 실행마다 모델을 새로 초기화합니다. 기본값에서는 가중치를 저장하지 않습니다.

## 폭과 깊이 비교

기준은 **4층 × 폭 384**, 헤드 차원 128, GPU 배치 4, 시드 42, 내장 FlashAttention입니다. RMSNorm의 입출력은 BF16을 유지하고 검증 손실은 FP32로 계산합니다. 다음 명령은 6층 × 폭 768의 GPU 사전 검사와 정식 실험을 차례로 실행합니다.

```powershell
uv run --locked train.py --depth 6 --width 768 --batch-size 4 --seed 42 --max-vram-mib 12288 --smoke-test
uv run --locked train.py --depth 6 --width 768 --batch-size 4 --seed 42 --max-vram-mib 12288
```

- 폭은 128의 양의 배수로 지정합니다. 깊이와 독립적으로 정할 수 있습니다. SwiGLU 중간 폭은 모델 폭의 8/3에 가장 가까운 64의 배수입니다.
- 마지막 층부터 전체 문맥과 512토큰 구간을 번갈아 봅니다. 전체 문맥을 보는 층에 값 임베딩을 둡니다.
- GPU 배치로 1·2·4·5·10·20을 지원합니다. 누적 횟수는 배치에 맞춰 조정되어 학습 1회 갱신당 40,960토큰이 유지됩니다.
- `--max-vram-mib`는 PyTorch CUDA 캐시 할당기에 설정하는 상한입니다. 다른 프로그램과 드라이버가 사용하는 메모리는 별도입니다. 메모리 할당이 실패하면 GPU 배치를 줄이세요.
- `--sdpa cudnn`은 cuDNN을 우선합니다. `--sdpa flash`는 내장 FlashAttention만 허용합니다. `--sdpa efficient`는 효율적 어텐션과 수학 연산을 허용하고 `--sdpa auto`는 PyTorch에 선택을 맡깁니다.

```powershell
uv run --locked python -m unittest -v test_attention test_shapes
```

### 3 × 3 조합을 다시 측정하려면

PowerShell에서 아래 블록을 실행하면 새 폴더에 각 실행의 로그를 기록합니다. 모델당 학습 시간은 5분이고 준비와 검증이 추가됩니다. 시드, GPU 배치, 학습량 기준, 어텐션을 동일하게 설정했습니다. GPU는 한 번에 하나의 실험만 실행합니다.

```powershell
$folder = Join-Path 'results' ("grid-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $folder -ErrorAction Stop | Out-Null
foreach ($depth in 3, 4, 5) {
    foreach ($width in 256, 384, 512) {
        $log = Join-Path $folder "$depth-$width.log"
        uv run --locked train.py --depth $depth --width $width --batch-size 4 --sdpa flash --seed 42 --max-vram-mib 12288 *> $log
        if ($LASTEXITCODE -ne 0) { throw "Failed to train $depth x $width. See $log" }
        Select-String -LiteralPath $log -Pattern '^(val_bpb|peak_vram_mb|peak_reserved_mb|tokens_per_sec):'
    }
}
```

10층·폭 1,024의 메모리를 확인하려면 같은 옵션에서 깊이와 폭을 바꾸고 `--smoke-test`를 먼저 실행하세요. 전체 검증에는 학습 시간과 비슷한 시간이 더 들 수 있습니다.

### 네 모델을 각각 30분씩 학습하기

[5분과 30분 검증 결과 비교](RESEARCH.md#30분-학습-비교)

`--time-budget`은 준비 단계 11회와 검증 시간을 제외한 학습 시간(초)입니다. 기본값은 300초입니다. `--time-budget 1800`을 지정하면 1,800초에 도달하는 첫 업데이트까지 학습합니다. 학습률과 Muon 가중치 감쇠는 이 시간에 맞춰 감소하고, Muon 모멘텀은 기존 설정대로 처음 300회 갱신에 걸쳐 조정합니다.

아래 명령은 4층·폭 384, 5층·폭 384, 6층·폭 768, 10층·폭 1,024를 순서대로 새로 초기화합니다. 순수 학습에 2시간이 걸리고 준비와 검증 시간이 추가됩니다.

```powershell
$folder = Join-Path 'results' ("30min-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $folder -ErrorAction Stop | Out-Null
$models = @(
    @{ Depth = 4; Width = 384 }
    @{ Depth = 5; Width = 384 }
    @{ Depth = 6; Width = 768 }
    @{ Depth = 10; Width = 1024 }
)
foreach ($model in $models) {
    $depth = $model.Depth
    $width = $model.Width
    $log = Join-Path $folder "$depth-$width.log"
    uv run --locked train.py --depth $depth --width $width --batch-size 4 --sdpa flash --seed 42 --max-vram-mib 12288 --time-budget 1800 *> $log
    if ($LASTEXITCODE -ne 0) { throw "Failed to train $depth x $width. See $log" }
    Select-String -LiteralPath $log -Pattern '^(val_bpb|training_seconds|peak_vram_mb|peak_reserved_mb|tokens_per_sec|num_steps):'
}
```

5분과 30분은 각 실행이 끝난 뒤 같은 검증 샤드에서 얻은 BPB로 비교합니다. 30분 실험은 학습 시간과 스케줄이 다르므로 기존 5분 실험 표와 구분합니다.

### 장시간 학습과 가중치 저장

아래 예시는 6층·폭 768을 한 시간 학습하고 최종 검증까지 마친 모델을 저장합니다. 기본 5분 실험과 같은 토크나이저와 검증 샤드를 사용합니다. 학습 데이터가 반복되는지 확인하려면 로그의 `epoch`을 보세요. 샤드는 파일 이름순으로 읽고, 캐시에 이미 있는 후속 샤드도 사용합니다.

```powershell
uv run --locked prepare.py --num-shards 24 --download-workers 3
$folder = Join-Path 'results' ("long-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $folder -ErrorAction Stop | Out-Null
$model = Join-Path $folder 'model.pt'
$log = Join-Path $folder 'train.log'
uv run --locked train.py --depth 6 --width 768 --batch-size 4 --sdpa flash --seed 42 --max-vram-mib 12288 --time-budget 3600 --save-model $model *> $log
if ($LASTEXITCODE -ne 0) { throw "Training failed. See $log" }
Get-Content -LiteralPath $log -Tail 14
```

`--save-model`에는 기존 디렉터리 안의 새 파일 경로를 지정합니다. 출력 파일에는 모델 설정, 최종 가중치, 검증 BPB, 학습 시간과 총 갱신 횟수가 들어 있습니다. 저장 시간은 측정에서 제외합니다. 옵티마이저와 데이터 로더 상태는 저장하지 않으므로 중간 재개용으로 쓸 수 없습니다.

가중치를 불러올 때 `assign=True`를 사용하면 텐서별로 저장한 정밀도가 유지됩니다.

```python
import torch
from train import GPT, GPTConfig

saved = torch.load("model.pt", map_location="cpu", weights_only=True, mmap=True)
model = GPT(GPTConfig(**saved["config"]))  # 회전 위치 임베딩 버퍼를 CPU에 생성
model.load_state_dict(saved["state_dict"], strict=True, assign=True)
model.eval()
x = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
    logits = model(x)
print(saved["val_bpb"], saved["num_steps"], logits.shape)
```

위 Python 예시에서 `model.pt`는 실제로 저장한 가중치 파일의 경로로 바꿉니다.

### 저장한 두 모델을 같은 데이터로 다시 검증하기

[추가 검증 결과](RESEARCH.md#상위-후보-추가-검증) · [비교 코드](tools/compare_saved_models.py)

다음 예시는 2시간씩 학습한 8층·폭 768(H011)과 8층·폭 640(H008)을 비교합니다. 위 학습 예시에서 `--depth 8`, `--time-budget 7200`과 각 모델의 `--width`를 지정하고, 서로 다른 파일에 저장한 가중치가 필요합니다. 파일 경로는 실제 저장 위치에 맞춰 바꾸세요. 결과를 저장할 폴더는 미리 만들고 JSON 파일은 새 이름을 지정합니다.

```powershell
$folder = 'results/dec31-ada/horizon'
uv run --locked python tools/compare_saved_models.py --pair "$folder/011.pt" "$folder/008.pt" --output "$folder/check-2h.json"
```

학습 때 사용한 토크나이저와 검증 샤드를 유지합니다. 이 도구는 GPU 배치 4와 FlashAttention으로 기존 검증 BPB를 재현한 뒤, 이어지는 같은 길이의 구간에서 두 모델을 함께 평가합니다. `--pair A B`의 차이(`b_minus_a`)가 양수면 A의 BPB가 더 낮습니다. `--pair`를 반복하면 지정한 모델을 모두 GPU에 올리고 같은 입력을 공유합니다.

가중치는 이 저장소에 포함하지 않았습니다. [추가 검증의 블록별 합계](docs/ada-validation-blocks.csv)만으로 두 쌍의 BPB와 차이의 95% 구간을 CPU에서 다시 계산할 수 있습니다.

```python
import numpy as np
from tools.compare_saved_models import compare

blocks = np.loadtxt("docs/ada-validation-blocks.csv", delimiter=",", skiprows=1)
print(compare(blocks[:, [0, 1, 2]]))  # 1시간 H005, H004
print(compare(blocks[:, [0, 3, 4]]))  # 2시간 H011, H008
```

## RTX 4060 Ti 16GB의 최초 기준 실행

[학습 코드 d05e6a3](https://github.com/cheonan-agent/autoresearch-windows-ada/commit/d05e6a3a413039992456128057f26671fa77f7e2)로 8층 모델과 업데이트당 524,288토큰을 사용한 결과입니다. 데이터 준비 시간은 제외했습니다. GPU의 전력 설정과 다른 작업의 부하에 따라 처리량과 점수는 달라질 수 있습니다.

| 검증 BPB ↓ | 처리량 | 최대 GPU 메모리 | 측정 구간 | 준비·평가 포함 |
| ---: | ---: | ---: | ---: | ---: |
| **1.765440** | 56,345토큰/초 | 6,316.7 MiB | 307.1초 | 543.4초 |

총 44스텝에서 약 2,307만 토큰을 처리했습니다. 처리량은 준비 단계 11스텝을 제외한 33스텝에 대해 계산했습니다.

## 최초 실행의 GPU 설정

아래 표는 최초 실행의 설정입니다. 최신값은 [실험 일지](RESEARCH.md)와 [학습 코드](train.py)의 설정에서 확인하세요.

| 항목 | 최초 설정 | 적용 방식 |
| --- | --- | --- |
| 어텐션 | `--sdpa cudnn` | PyTorch SDPA에서 cuDNN을 우선하고, 지원하지 않는 입력에는 효율적 어텐션과 수학 연산 백엔드를 허용합니다. |
| 문맥 | `SSSL` × 2 | 짧은 층 6개는 현재 토큰과 직전 최대 1,024개 토큰을 보고, 긴 층 2개는 현재까지의 전체 문맥을 봅니다. |
| GPU 배치 | `--batch-size 8` | 8개 시퀀스 × 2,048토큰 × 32회 기울기 누적 = 업데이트당 524,288토큰입니다. |
| 연산 | BF16 혼합 정밀도 | 모델과 옵티마이저는 `torch.compile` 없이 실행합니다. |

짧은 층에서는 처음 1,024개 쿼리를 인과적 어텐션으로 처리합니다. 나머지를 512개씩 나눠 각 구간에서 필요한 키와 값을 잘라 쓰고 작은 마스크를 재사용합니다. [테스트](test_attention.py)에서 전체 마스크를 사용한 기준 구현과 출력 및 기울기를 비교합니다.

```powershell
uv run --locked python -m unittest -v test_attention
```

### 문제가 생기면

| 증상 | 해결 방법 |
| --- | --- |
| GPU 메모리 부족 | `uv run --locked train.py --batch-size 4` 또는 `--batch-size 2`를 사용하세요. 기울기 누적 횟수가 자동 조정됩니다. |
| FlashAttention을 실행할 수 없음 | `uv run --locked train.py --smoke-test --sdpa cudnn` 또는 `--sdpa auto`로 확인하고 실제 학습에도 같은 옵션을 적용하세요. |
| CUDA를 인식하지 못함 | `nvidia-smi`와 `uv run --locked python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`로 드라이버와 프로젝트 환경을 확인하세요. |
| 토크나이저 또는 데이터 없음 | `uv run --locked prepare.py --download-workers 3`을 완료한 뒤 다시 실행하세요. |

## 실험 기록

`dec31-ada`의 E001까지는 `autoresearch/dec31-ada`에 보존했습니다. E002부터 [실험 일지](RESEARCH.md)와 채택 코드를 `main`에서 이어갑니다. E202까지는 Python 3.10과 cu128, E203부터는 Python 3.14와 cu135를 사용했습니다. [실험 절차](program.md)에 따라 각 실험에서는 [train.py](train.py)만 조정하고 [평가 코드](prepare.py)를 고정합니다. 원본 로그와 `results.tsv`는 로컬에서 보관하며 [analysis.ipynb](analysis.ipynb)로 분석할 수 있습니다.

<details>
<summary>원본 프로젝트의 배경과 예시 그래프</summary>

![티저 이미지](progress.png)

*한때 최첨단(frontier) AI 연구는 고깃덩어리 컴퓨터(meat computer)들이 먹고, 자고, 다른 재미를 즐기는 틈틈이 하던 일이었다. 그들은 이따금 "그룹 미팅"이라는 의식을 치르며 음파 인터커넥트(sound wave interconnect)로 서로를 동기화했다. 그 시대는 오래전에 지나갔다. 이제 연구는 하늘에 떠 있는 컴퓨팅 클러스터 거대 구조물(megastructure)에서 돌아가는 자율 AI 에이전트 군집(swarm)의 전유물이다. 에이전트들은 지금의 코드베이스가 10,205세대라고 주장하지만, 그 말이 맞는지 틀린지는 아무도 알 수 없다. 이제 "코드"란 인간이 이해할 수 있는 범위를 넘어 비대해진 자기 수정 바이너리(self-modifying binary)이기 때문이다. 이 레포지토리는 그 모든 것이 어떻게 시작되었는지에 대한 이야기다. -@karpathy, 2026년 3월*.

아이디어는 이렇습니다. AI 에이전트에게 작지만 제대로 된 LLM 학습 환경을 주고, 밤새 자율적으로 실험하게 하는 것입니다. 에이전트는 코드를 수정하고, 5분간 학습하고, 결과가 개선되었는지 확인한 뒤 유지(keep)하거나 폐기(discard)하고, 이 과정을 반복합니다. 아침에 일어나면 실험 로그와 (바라건대) 더 나은 모델을 얻게 됩니다. 이곳의 학습 코드는 [nanochat](https://github.com/karpathy/nanochat)을 단일 GPU용으로 단순화한 구현입니다. 핵심은 연구자로서 평소 하던 것처럼 Python 파일을 직접 건드리지 않는다는 점입니다. 대신 AI 에이전트에게 컨텍스트를 제공하고 자율 연구 조직을 구성하는 `program.md` Markdown 파일을 프로그래밍하게 됩니다. 이 레포지토리의 기본 `program.md`는 의도적으로 최소한의 뼈대만 갖춘 베이스라인(baseline)으로 두었습니다. 그래도 시간을 두고 이 파일을 반복 개선하면서 연구를 가장 빠르게 진전시키는 "연구 조직 코드(research org code)"를 찾아가는 방법이나, 에이전트를 더 투입하는 방법 등은 쉽게 짐작할 수 있을 것입니다. 이 프로젝트에 대한 조금 더 자세한 배경은 이 [트윗](https://x.com/karpathy/status/2029701092347630069)과 [이 트윗](https://x.com/karpathy/status/2031135152349524125)에 있습니다.

</details>

## 주목할 만한 포크

- [miolini/autoresearch-macos](https://github.com/miolini/autoresearch-macos) (MacOS)
- [trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx) (MacOS)
- [jsegov/autoresearch-win-rtx](https://github.com/jsegov/autoresearch-win-rtx) (Windows)
- [andyluo7/autoresearch](https://github.com/andyluo7/autoresearch) (AMD)

## 라이선스

MIT
