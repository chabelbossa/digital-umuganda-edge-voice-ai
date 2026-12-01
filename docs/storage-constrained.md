# Assessment on a laptop with limited disk space

This configuration uses the same two organizer-supplied checkpoints. It runs Gemma directly from the supplied BF16 Safetensors and reduces the size of the **ASR** checkpoint. It preserves the source checkpoints and avoids a second full-size Gemma file. Use this configuration only after the real source-backed Gemma and original Mbaza have passed local inference on the laptop.

## Runtime setup

Set up the normal NeMo environment first. Gemma needs a separate Python environment because its Transformers version differs from NeMo's. CPU/disk offload reads the existing Safetensors file. The memory budget controls placement of model weights, and the inference process can use additional memory for working buffers and its KV cache.

```sh
uv venv --python 3.11 .gemma-venv
uv pip install --python .gemma-venv/bin/python 'transformers==5.10.1' 'torch==2.11.0' 'accelerate==1.16.0'
```

Keep the model files at `models/mbaza/Mbaza-ASR-Afrivoice-660h.nemo` and `models/gemma-source/model.safetensors`. Stage the Gemma tokenizer and configuration from the same pinned revision. Use the assessment's normal offline profile after staging. The examples below use `8192` MiB for CPU weight placement. Record the actual device map in the LLM benchmark's load evidence.

## Transform and measure the ASR

The conversion stores FP16 parameters in a second NeMo archive. NeMo may restore those rounded values into FP32 parameters for CPU inference. The transformation JSON records both precisions and measured sizes. Report the latency and quality trade-offs from the actual runs. The tool rejects an output whose file is as large as or larger than the source.

Use the verified Kinyarwanda audio and prompts from the [main procedure](../README.md). Run the individual baseline inferences before the application demo.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
gemma_python=.gemma-venv/bin/python
asr=models/mbaza/Mbaza-ASR-Afrivoice-660h.nemo
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m tools.offline_probe
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m tools.transform_asr "$asr" models/mbaza-optimized
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment benchmark asr baseline evaluation/frozen.json "$asr" runs/asr-baseline
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment benchmark asr optimized evaluation/frozen.json models/mbaza-optimized/mbaza-fp16.nemo runs/asr-optimized
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment benchmark llm baseline evaluation/frozen.json models/gemma-source runs/llm-baseline --native-python "$gemma_python"
.venv/bin/python -m tools.compare runs/asr-baseline runs/asr-optimized runs/asr-comparison.json
```

The independent LLM evaluator can also consume an LLM-only manifest. This lets a team measure the shared Gemma checkpoint while the manually verified ASR inputs are being prepared.

```sh
.venv/bin/python -m voice_assessment freeze-llm evaluation/llm-prompts.json evaluation/llm-frozen.json
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment benchmark llm baseline evaluation/llm-frozen.json models/gemma-source runs/llm-baseline --native-python "$gemma_python" --max-tokens 32
```

For the compact prompt set, record 32 as the fixed output cap. Score truncated answers against their original expectations. The LLM weights and settings are shared across both app configurations. Score the five Kinyarwanda prompts using the raw Gemma responses. Record both variants' offline app interactions. The app startup and full-response speed include the consequences of CPU/disk offload, and should be discussed in the report.

```sh
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment serve baseline "$asr" models/gemma-source runs/demo-baseline --native-python "$gemma_python"
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m voice_assessment serve optimized models/mbaza-optimized/mbaza-fp16.nemo models/gemma-source runs/demo-optimized --native-python "$gemma_python"
sandbox-exec -f tools/offline-macos.sb .venv/bin/python -m tools.propagation runs/asr-optimized/observations.jsonl models/gemma-source runs/error-propagation --native-python "$gemma_python"
```

Stop the first server before starting the second. For a continuous interaction, leave each server running while processing multiple WAVs. Compare the ASR model sizes, load times, scoped peak memory, WER, and RTF on the same reviewed set. Include the shared LLM metrics and representative outputs, and show the downstream effect of at least one ASR difference.
