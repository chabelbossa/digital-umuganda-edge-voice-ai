# Offline Kinyarwanda Voice AI

**2.79–3.04 seconds from WAV upload to answer in two offline browser tests.** Mbaza transcribes speech on the CPU. Gemma 4-bit generates the answer on Metal. Both models ran on one Apple M3 Pro laptop with 18 GiB of unified memory.

[Watch the demo](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/output/video/Digital-Umuganda-offline-voice-demo.mp4) · [English captions](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/output/video/demo-en.vtt) · [Read the technical report](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/output/pdf/Digital-Umuganda-technical-assessment-report.pdf) · [Inspect the raw measurements](runs/) · [Reproduce the setup](#set-up-the-runtimes-and-checkpoints)

[![Watch the offline demonstration](output/video/demo-cover.png)](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/output/video/Digital-Umuganda-offline-voice-demo.mp4)

| Measured result | Reference | Optimized |
| --- | ---: | ---: |
| End-to-end, the same two WAV clips | 1,564.95 s / 1,578.03 s | **3.04 s / 2.79 s** |
| Median Gemma generation, five fixed prompts | 496.31 s | **1.15 s** |
| Gemma weights | 23.92 GB | **6.70 GB** |
| Standalone Gemma rubric scores | 2.0 relevance / 1.8 instructions / 1.8 comprehensibility | **Same scores** |

The comparison combines local 4-bit quantization with a move from disk-backed BF16 inference to Metal. Mbaza stayed unchanged and recorded **22.89% word error rate** across 20 Kinyarwanda clips. The report documents output truncation, the measurement scope, and how one transcription error changed a downstream answer. [Assessment brief](https://docs.google.com/document/d/12wluHlRFPlUc48LgBeIe7jVz2Jgr2wiI/edit) · [Evidence status](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/docs/status.md).

## Set up the runtimes and checkpoints

The tested laptop has an Apple M3 Pro, 18 GiB of unified memory and macOS 27.2.1. Install Python 3.11, `uv` and FFmpeg 9.0.1, then create an isolated environment for each runtime.

```sh
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python tools/requirements-macos-py311.txt
uv venv --python 3.11 .gemma-venv
uv pip install --python .gemma-venv/bin/python 'torch==2.11.0' 'transformers==5.10.1' 'accelerate==1.16.0'
uv venv --python 3.11 .gemma-mlx-venv
uv pip sync --python .gemma-mlx-venv/bin/python tools/requirements-mlx-macos.txt
mkdir -p models runs
.venv/bin/python -m tools.stage_models llm models/gemma-source
```

Allow 23.92 GB for the source weights, another 6.70 GB for the transformed weights and additional room for both runtimes, working files and macOS swap. The source revisions, file sizes and digests are in [models.json](models.json). Keep the source and converted weights locally.

Request access and download the pinned archive in an authenticated browser. The import command verifies the local file by SHA-256. [Mbaza model page](https://huggingface.co/DigitalUmuganda/Mbaza-ASR-Afrivoice-660h).

```sh
.venv/bin/python -m tools.stage_models asr models/mbaza --from-file ~/Downloads/Mbaza-ASR-Afrivoice-660h.nemo
```

With an authorized Hugging Face CLI session, run the same command without `--from-file`. After downloading the assets, use the macOS profile to keep loopback available and deny outbound network connections.

For the measured run, the publisher's Hugging Face endpoint returned HTTP 401 without account authorization. I downloaded a separate public copy of the Digital Umuganda CC BY 4.0 weights, verified its 486,707,200 bytes and SHA-256 against the publisher's pinned revision, and imported it unchanged. The acquisition record documents both revisions. [Acquisition record](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/runs/verification/mbaza-acquisition.json) · [Publisher weight metadata](https://huggingface.co/api/models/DigitalUmuganda/Mbaza-ASR-Afrivoice-660h/revision/b0f6082dd0cbeea46e8b99ad01baf0712e41691b?blobs=true) · [Public copy](https://huggingface.co/nextgencodex1/kinyarwanda-ASR/commit/6112e2eb488dd693a85f65ed424977994b289dbc) · [License](https://creativecommons.org/licenses/by/4.0/).

```sh
download=$(mktemp -d)
curl --fail --location --max-time 1800 \
  'https://huggingface.co/nextgencodex1/kinyarwanda-ASR/resolve/6112e2eb488dd693a85f65ed424977994b289dbc/Mbaza-ASR-Afrivoice-660h/Mbaza-ASR-Afrivoice-660h.nemo' \
  --output "$download/Mbaza-ASR-Afrivoice-660h.nemo"
.venv/bin/python -m tools.stage_models asr models/mbaza --from-file "$download/Mbaza-ASR-Afrivoice-660h.nemo"
```

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m tools.offline_probe
sandbox-exec -f tools/offline-macos.sb .gemma-mlx-venv/bin/mlx_lm convert \
  --hf-path models/gemma-source --mlx-path models/gemma-mlx-q4 --quantize \
  --q-mode affine --q-bits 4 --q-group-size 64 --dtype bfloat16
```

MLX preserves Gemma's text path and omits audio and vision parameters during conversion. The app sends text from Mbaza to Gemma in both configurations. Quantized layers use affine 4-bit weights in groups of 64. Other parameters remain BF16 where supported. The actual converter log and SHA-256 of the two output shards are recorded in the local transformation evidence.

Mbaza uses FP32 on CPU with NeMo 2.6.0 and PyTorch 2.10.0. A separate offline inference checked the parameter dtypes, preprocessor and encoder outputs, and decoder logits. [Precision probe](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/runs/verification/mbaza-precision.json).

## Reproduce the evaluation inputs

The ASR subset comes from the Kinyarwanda test split of Mozilla Common Voice 22.0, distributed under CC0. Each selected audio–transcript pair has at least two positive human validation votes and zero negative votes. The public metadata identifies the community validation process and vote counts. Individual validator names are unavailable. The sampling procedure selects distinct speaker IDs by duration and votes, converts the clips to 16 kHz mono PCM, and stores no speaker IDs in the review sheet. [Pinned data release](https://huggingface.co/datasets/fsicoli/common_voice_22_0/tree/ae911de250fe9375d08e2daa2105b671d659d446) · [Common Voice validation method](https://arxiv.org/abs/1912.06670).

The repository includes the [frozen manifest](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/evaluation/frozen.json) and the [published transcript and validation records](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/evaluation/audio/common-voice/review.csv). Download the source clips directly from the pinned Common Voice revision during setup. Stage them in a temporary directory, then copy only the selected WAVs to the manifest's expected location. The manifest verifies every audio SHA-256 before evaluation.

```sh
audio_stage=$(mktemp -d)
.venv/bin/python -m tools.stage_common_voice "$audio_stage/common-voice"
cmp "$audio_stage/common-voice/review.csv" evaluation/audio/common-voice/review.csv
mkdir -p evaluation/audio/common-voice
cp "$audio_stage"/common-voice/*.wav evaluation/audio/common-voice/
.venv/bin/python -c 'from pathlib import Path; from voice_assessment.inputs import load_frozen; print(len(load_frozen(Path("evaluation/frozen.json"))["clips"]), "verified clips")'
```

The [LLM manifest](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/evaluation/llm-frozen.json) was frozen independently before benchmarking. It contains five prompts across factual question answering, summarization and instruction following. For another ASR set, put the WAVs and review CSV under `evaluation/` and record the source, permission and manual verifier for each clip before freezing.

## Measure and score the models

To recompute the provided comparison without downloading weights, run these commands from the repository with Python 3.11. The `cmp` check verifies the new result against the included JSON.

```sh
check=$(mktemp -d)
python3.11 -m tools.compare runs/llm-baseline-combined runs/llm-optimized "$check/llm-comparison.json" \
  --allow-runtime-change
cmp "$check/llm-comparison.json" runs/llm-comparison.json
```

Use new output directories for each standalone benchmark. The Gemma commands hold the system prompt, input template, output cap and greedy decoding constant.

```sh
asr=models/mbaza/Mbaza-ASR-Afrivoice-660h.nemo
trial=$(mktemp -d runs/reproduction.XXXXXX)
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment benchmark asr \
  baseline evaluation/frozen.json "$asr" "$trial/asr-baseline"
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment benchmark llm \
  baseline evaluation/llm-frozen.json models/gemma-source "$trial/llm-baseline" \
  --native-python .gemma-venv/bin/python --max-tokens 32
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment benchmark llm \
  optimized evaluation/llm-frozen.json models/gemma-mlx-q4 "$trial/llm-optimized" \
  --mlx-python .gemma-mlx-venv/bin/python --max-tokens 32
```

Fill the two new `quality.csv` files before comparing quality. Use the frozen criteria and record a reason and any fact-check for every measured response. The comparison also reports timing and size.

```sh
.venv/bin/python -m tools.compare "$trial/llm-baseline" "$trial/llm-optimized" "$trial/llm-comparison.json" \
  --allow-runtime-change
```

Each input has one warm-up and three measured repetitions. For ASR, corpus WER sums substitutions, deletions, insertions and reference words across the first measured transcript per clip. The raw journal lets the reviewer check for transcript changes. RTF uses the sum of clip-median transcription times divided by the total clip duration. The reference and hypothesis use the same NFC, casefolding and punctuation rules. Apostrophe variants are removed without splitting the word. Diacritics remain and digits are preserved.

LLM time covers the local generation request. Tokens are generated IDs after the input prefix, including an emitted stop token. Relevance, instruction following and comprehensibility are scored from 0 to 2. If a run is interrupted, `--continue-from` carries over complete prompt groups when the model digest, frozen inputs, runtime, settings and environment fingerprint match. Load time is recorded for each process.

The baseline uses BF16 CPU and disk placement, and the optimized model runs on Metal. The comparison measures these configurations together. Process-tree RSS is sampled every 25 ms and may omit Metal-only allocations, count shared pages twice or miss short peaks. The optimized logs also record MLX allocator peaks as a separate measurement. Loading uses a fresh process with the OS cache uncontrolled.

## Demonstrate the offline app

Launch one configuration at a time and use the same clips and output cap for both recordings. The models remain loaded between requests. [Local interface](http://127.0.0.1:8765/).

```sh
demo=$(mktemp -d runs/demo.XXXXXX)
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment serve \
  baseline "$asr" models/gemma-source "$demo/baseline" \
  --native-python .gemma-venv/bin/python --max-tokens 32
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment serve \
  optimized "$asr" models/gemma-mlx-q4 "$demo/optimized" \
  --mlx-python .gemma-mlx-venv/bin/python --max-tokens 32
```

Upload a WAV, wait for the transcript and answer, clear the interaction and submit another WAV. Try a silent WAV and an invalid file. Capture the browser's total response time and the server's sampled process-tree RSS. Record the actual timing if the demonstration video is edited.

The two matched voice requests used `common_voice_rw_18650403.wav` and `common_voice_rw_18689827.wav` from the included Common Voice set. The interface reported 1,564.95 s and 1,578.03 s for BF16 and 3.04 s and 2.79 s for 4-bit MLX. Both used the same ASR checkpoint and a 32-token output cap. The app and model processes ran inside the outbound-denying macOS sandbox. Chrome was separately limited to the local app origin and its external probe was blocked.

For error propagation, generate an answer from the reference transcript and another from the ASR prediction.

```sh
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m tools.propagation \
  "$trial/asr-baseline/observations.jsonl" models/gemma-mlx-q4 "$trial/error-propagation" \
  --input-id common_voice_rw_18690051 \
  --question "Ni irihe jambo rikurikira ijambo 'ibyo' muri iyi nyandiko? Andika gusa iryo jambo uko ryanditse." \
  --mlx-python .gemma-mlx-venv/bin/python --max-tokens 24
```

If ASR produces zero errors, supply a documented `--perturbation` so the illustration stays separate from the measured WER.

## Package the evidence

The repository includes the frozen manifests, raw observations, quality sheets, model transformation, technical report, browser traces and [effort log](https://raw.githubusercontent.com/chabelbossa/digital-umuganda-edge-voice-ai/assessment-submission/docs/effort.md). The demo includes English captions. It shows the updated interface replaying archived inference results and displays the original benchmark timings. Assessment audio stays at its authorised source. Run the automated checks with `.venv/bin/python -m unittest discover -s tests -v`. Use the included model digests and browser traces to verify the standalone and end-to-end results independently.
