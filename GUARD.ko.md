# Muse Glimmer 1.5에서 DFlash-2 점수로 이상 토큰 교정하기

이 포크는 단일 DGX Spark에서 **이미 계산한 초안 점수로 본 모델의 드문 오류를 줄일 수 있는지** 실험한다. 기본값은 `off`다. `apply`는 본 모델의 출력 분포를 바꾸며 정확도 개선을 보장하지 않는다. 원본 README의 처리량은 MiaAI의 원본 측정값이다.

## 한 번에 비교하기

DGX Spark에서 Docker, NVIDIA Container Toolkit, Python 3, git이 필요하다. 호스트에 충분한 여유 메모리를 확보한다. 기존 서버가 실행 중이면 스크립트가 이를 종료해 주지 않는다. 기본 설정은 원본과 동일하게 누락된 모델 두 개를 다운로드한다. 기존 체크포인트가 있으면 `MODEL_DIR`와 `DRAFTER_DIR`로 지정할 수 있다.

```bash
git clone https://github.com/miter37/Muse-Glimmer-1.5-DGX-Spark.git
cd Muse-Glimmer-1.5-DGX-Spark
./scripts/guard-ab.sh --repeats 2
```

이 명령은 별도 컨테이너와 루프백 주소, 18987 포트로 순차 실행한다. 첫 빌드에서는 TensorFold의 여러 CUDA 커널을 컴파일한다. 호스트의 기존 모델 서버와 포트가 겹치면 `GUARD_PORT`를 바꾼다.

1. 원본 동작인 `off`에서 실제 비교 커널의 32개 합성 입력 검사를 먼저 실행한다. 드래프트 신뢰도가 낮은 경우, top-k 밖에 있는 경우, 비정상 수치, 본 모델의 결정이 강한 경우를 포함한다.
2. `off`, `shadow`, `apply` 각각에서 워밍업 후 같은 12개 입력과 같은 시드를 사용한다. 기본 두 번 반복하므로 모드별 24회다. Thinking을 켜고 동시 요청 1개, 8K 컨텍스트, 최대 출력 768개, temperature 1, top-k 20, top-p 1을 쓴다.
3. `runs/ab-*/summary.json`에서 `shadow_parity`와 `guard.windows`를 먼저 확인한다. 원본과 관찰 모드의 토큰 해시가 다르면 재현성 경고와 함께 종료한다. 검사 블록이 하나도 없어도 실패한다. 비교 도구는 답변과 Thinking의 원문을 저장하지 않는다.
4. `fixes`와 `regressions`는 각각 실패에서 성공으로, 성공에서 실패로 바뀐 쌍이다. `guard.hits`는 교정 제안이고 `guard.kept`는 실제 보존한 KV 경로에 대체 자식이 들어간 수다. `thinking_hits`는 검증 시점의 엔진 Thinking 상태를 기준으로 센다. 모드별로 Thinking 토큰 수, 답변 변경 수, DFlash 채택 수, 디코드 속도 중앙값, 첫 출력 지연, 전체 처리량을 비교한다.

한국어 생성은 한글이 있고 한자와 대체 문자가 없는지를 본다. 복사는 줄 끝을 제외한 문자열 일치, 코드는 Python AST 일치를 본다. 모델이 만든 코드를 실행하지 않는다. 원문에 한자, 공백, �가 필요한 대조군도 포함한다. 점수는 제한적인 자동 판정이며 문장 의미나 프로그램의 일반적 정확성을 판정하지 않는다.

교정이 드물면 시험 횟수를 늘린다. 예를 들어 `./scripts/guard-ab.sh --repeats 20 --tokens 1536`으로 모드별 240번 비교한다. 반복 시드는 독립적인 문제 수와 다르다. `kept=0`이면 교정 효과를 판단할 표본이 없다. `truncated`가 많으면 최대 출력 수를 늘린다. 양자화가 원인인지 확인하려면 같은 입력에 대한 고정밀 모델 결과를 별도로 비교해야 한다.

## 개별 실행

```bash
HOST=127.0.0.1 TF_MG_GUARD=shadow TF_MG_GUARD_FLAGS=3 ./start.sh
HOST=127.0.0.1 TF_MG_GUARD=apply TF_MG_GUARD_FLAGS=3 ./start.sh restart
HOST=127.0.0.1 TF_MG_GUARD=off ./start.sh restart
```

| 설정 | 기본값 | 의미 |
|---|---|---|
| `TF_MG_GUARD` | `off` | `off`는 비활성, `shadow`는 제안만 기록, `apply`는 검증 결과에 반영 |
| `TF_MG_GUARD_FLAGS` | 0 | 숫자를 더해 선택한다. 1은 한글 문맥의 한자, 2는 한글 뒤 단일 공백, 4는 실험용 일반 불일치 교정이다. A/B 스크립트는 `GUARD_AB_FLAGS=3`이 기본이다. |
| `TF_MG_GUARD_P` | 0.85 | DFlash 후보 집합 안에서 대체 토큰이 가져야 하는 최소 확률 |
| `TF_MG_GUARD_ODDS` | 5 | 두 토큰이 모두 있을 때 초안의 최소 자연로그 확률비. 5는 약 148배다. |
| `TF_MG_GUARD_GAP` | 0.5 | 대체 토큰과 본 모델이 뽑은 토큰의 절대 logit 차이 및 본 모델 최댓값과 대체 토큰의 차이 상한 |
| `TF_MG_GUARD_TRACE` | 0 | 1이면 후보의 토큰 ID, 위치, 신뢰도, 점수 차이를 로그에 남긴다. 민감한 요청에서는 끈다. |

활성화 시 항상 완성된 대체 문자 U+FFFD와 코드 식별자 오타를 검사한다. 코드 주변 기호나 밑줄이 있고, 한 글자 편집으로 바꿀 수 있고, 권장 철자만 최근 문맥에서 나온 단일 토큰을 대상으로 한다. 옵션 1은 최근 16토큰에 한글이 둘 이상 있고 한자가 없을 때만 적용한다. 옵션 2는 바로 앞과 대체 토큰이 모두 한글일 때만 적용한다. 공백만 있는 줄, 들여쓰기, 탭, 개행을 일괄 삭제하지 않는다. 옵션 4는 정상적인 표현도 바꿀 수 있어 먼저 관찰 모드로 시험한다.

OpenAI 호환 응답의 `tensorfold.mg_guard`에 요청 단위 통계가 들어간다. 스트리밍 시 종료 청크에서 읽는다. `apply`로 검증한 요청은 `exact_mode`와 `tensorfold.sampling`이 `guarded`로 표시된다. 실제로 교정된 횟수는 `kept`로 본다.

## 구현 지점과 한계

- [후속 패치](zig/patches-upstream/0002-dflash-crosscheck.patch)는 TensorFold `7436b454`에 MiaAI의 기존 0001 패치가 적용된 상태를 대상으로 한다. GPU의 DFlash 선택기가 부모별 unary 및 edge 합을 temperature, Gumbel 노이즈, 경로 누적 전에 보관한다. 이 값으로 계산한 softmax는 **최대 64개 후보에 대한 조건부 점수**다. 전체 어휘 확률로 해석하면 안 된다. 본 모델의 토큰이 후보 밖이면 그 확률을 0으로 두지 않는다. 이 경우 특정 이상 징후와 최소 0.95의 신뢰도가 모두 필요하다.
- `tf_mg_crosscheck`는 본 모델의 검증 logits와 실제 샘플을 읽는다. 샘플링 중 유력한 교정이 있을 때만 해당 행의 어휘를 추가로 훑어 최대 점수와 top-k, top-p, min-p 조건을 보수적으로 검사한다. 불필요한 재추론은 없다. 비교용 장치 메모리는 최대 128슬롯에서 약 4.1 MiB다. 활성화 시 검증 블록 호출과 행당 32바이트의 결과 복사가 추가된다.
- [Rust 정책](zig/guard.rs)은 절대 위치를 확인한 Zig 호스트에서 입력 행, 부모, 본 모델 선택의 일치를 다시 검사한다. 첫 번째로 도달 가능한 교정 한 건만 허용한다. 대체 ID가 같은 부모 아래 이미 검증된 자식인 경우 그 경로로 바꾸고 기존 TensorFold의 acceptPath와 KV 압축을 사용한다. 트리가 잘리거나 재정렬되어 대응을 입증할 수 없으면 교정하지 않는다. Greedy에서는 단일 초안 사슬의 자식으로만 바꿀 수 있다.
- 검증 블록이 없는 첫 토큰, DFlash가 꺼진 구간, 문법 제약 또는 logprobs 요청, 특수 토큰, 미완성 UTF-8 조각은 건너뛴다. 디코더가 여러 조각을 잘못 조합해 화면에 �가 생긴 경우에는 별도의 디코딩 수정이 필요하다. 한 토큰이 여러 문자일 수 있다. 합법적인 언어 전환과 새 변수명도 잘못 교정될 수 있다.
- 일반 서버는 `TF_MG_GUARD=off`가 기본이다. Docker 빌드는 rustc를 포함하며 네이티브 빌드는 Rust 2021 지원 rustc와 Zig 0.17.0, CUDA 13이 필요하다. 가중치와 CUDA 바이너리는 이 저장소에 포함하지 않는다.

## 검증 명령

```bash
./scripts/test-guard.sh
python3 tests/test_bench.py
# 네이티브 빌드 후에는 실제 토크나이저와 TensorFold 경로 선택 함수도 검사한다.
TF_MG_GUARD_TOKENIZER="$HOME/models/hf/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json" ./scripts/test-guard.sh TensorFold
# GPU가 있는 호스트에서 가중치 없이 비교 커널만 검사한다.
nvcc -std=c++17 -O3 -arch=sm_121a -ITensorFold/zig/kernels/cuda tests/guard_cuda.cu -o /tmp/mg-guard-check
/tmp/mg-guard-check
```

실제 모델에서 양자화 오류와 생성 속도 개선이 확인되기 전까지는 실험용으로 사용한다.

## 이 포크에서 수행한 검사

- 깨끗한 TensorFold 소스에 0001과 0002를 순서대로 적용한 뒤 개발 트리와 일치하는지 확인했다.
- Rust 정책 테스트 11건, Zig와 Rust 연동 테스트 2건, 모의 스트리밍 응답으로 실행한 Python 테스트 2건, 실행 스크립트 확인 8건을 통과했다. 어휘 로딩 테스트는 Muse Glimmer GGUF의 실제 토큰 목록을 ByteLevel JSON 어휘 형태로 변환해 사용했다. 경로 테스트의 GPU 결과는 합성 입력이다.
- Zig 0.17.0의 `check-native-cuda-host` 검사와 CUDA 13.2의 `sm_121a`용 Muse Glimmer 커널 컴파일을 통과했다. 32건의 합성 검사용 CUDA 실행 파일도 컴파일했다.
- 빌드 호스트는 x86_64, 9.7 GiB 메모리, NVIDIA GPU가 없는 환경이었다. 전체 모델군을 포함하는 릴리스 빌드는 메모리 압박으로 중단했다. Spark에서의 서버 기동, CUDA 검사 실행, 실제 KV 압축 및 모델별 A/B 수치는 아직 확인하지 않았다.
