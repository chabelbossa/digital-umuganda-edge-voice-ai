# Offline Kinyarwanda voice AI assessment

Digital Umuganda · December 1, 2026

I converted the supplied Gemma checkpoint to 4-bit MLX and deployed it with the supplied Mbaza ASR on the same 18 GiB MacBook. Gemma's weights decreased from **23.92 GB to 6.70 GB**. On five fixed prompts, standalone generation took **1.15 s** median with the same rubric scores as the BF16 reference. The optimized app completed two offline WAV-to-answer interactions in **2.79 s and 3.04 s**, including transcription.

## Device, models and protocol

The laptop was an Apple M3 Pro with 18 GiB unified memory, running macOS 27.2.1 on arm64. I kept the original BF16 Gemma Safetensors. Transformers 5.10.1, PyTorch 2.11.0 and Accelerate 1.16.0 placed 13 of the 48 text layers on CPU under an 8 GiB budget. The other 35 used source-file-backed storage. I converted the text path locally with MLX-LM 0.32.2 and MLX 0.32.5, using affine 4-bit groups of 64 and BF16 for eligible unquantized parameters. MLX omits about 105 MB of audio and vision weights. Mbaza supplies text to both Gemma runtimes.

Both configurations use the same 486,707,200-byte Mbaza archive with NeMo 2.6.0 and PyTorch 2.10.0 on CPU. A separate probe confirmed FP32 weights, features and logits. The publisher's endpoint returned 401 before authentication. The public CC BY 4.0 copy was verified byte-for-byte by matching its SHA-256 to the publisher's pinned revision. [Model revisions](../models.json) · [Mbaza provenance](../runs/verification/mbaza-acquisition.json) · [Precision probe](../runs/verification/mbaza-precision.json).

I froze five Kinyarwanda prompts across question answering, summarization and instruction following. Both runtimes used the same input token IDs, greedy decoding and a 32-token cap. Separate model tasks used one warm-up and three measured requests per input. Generation time includes the local request and counts generated IDs, including an emitted stop token. Load is measured separately in fresh processes with uncontrolled OS disk cache. Process-tree RSS is sampled every 25 ms and can omit GPU allocations and cache. Codex helped implement, run and score the evaluation.

## Standalone Gemma results

| Metric | BF16 reference | MLX 4-bit | Change |
| --- | ---: | ---: | ---: |
| Weights on disk | 23,919,549,408 B | 6,699,161,758 B | −72.0% |
| Load to readiness for final processes | 5.93 s | 3.47 s | −41.5% |
| Meeting-day request, median | 496.31 s | 1.22 s | −99.75% |
| Pen-count request, median | 577.33 s | 1.15 s | −99.80% |
| Library summary, median | 1,616.72 s | 2.27 s | −99.86% |
| Repeat exact words, median | 298.00 s | 0.76 s | −99.74% |
| List two ordered names, median | 289.96 s | 0.83 s | −99.71% |
| Median request across all five prompts | **496.31 s** | **1.15 s** | **−99.77%** |
| Median generated tokens per second | 0.0201 | 9.20 | 456× |
| Maximum sampled process RSS | 8.13 GB | 1.63 GB | −79.9% |

## Quality and standalone Mbaza

Across 15 measured responses per Gemma configuration, mean scores were **2.0/2 relevance, 1.8/2 instruction following and 1.8/2 comprehensibility** in both. Each model correctly answered Tuesday and two pens, repeated the required phrase and printed the two names in order. Both truncated the library summary at the same word. With a separate 64-token limit, MLX produced the complete one-sentence summary in **2.41 s** median. Both key facts were present.

I paused the first BF16 process to run the conversion and optimized benchmark. Its load took 6.61 s. The resumed benchmark retained the two completed prompt groups and used the same prompts and settings. [BF16 journal](../runs/llm-baseline-combined/observations.jsonl) · [MLX journal](../runs/llm-optimized/observations.jsonl) · [Comparison](../runs/llm-comparison.json) · [Conversion](../runs/gemma-mlx-transformation/transformation.json).

I froze 20 Common Voice 22.0 clips under CC0, totaling 150.576 s. The Kinyarwanda Common Voice community validated every selected pair with at least two positive votes and zero negative votes. Individual reviewer names are unavailable in the published metadata. The checkpoint's saved test configuration references Common Voice 9.0. I did not verify overlap with these clips. WER used NFC, casefolding and consistent punctuation rules. Apostrophe variants were removed within words, with digits and accents preserved.

| Mbaza CPU baseline | Result |
| --- | ---: |
| Checkpoint on disk | 486,707,200 B |
| Load after importing NeMo | 2.01 s |
| Median transcription request | 0.31 s |
| Real-time factor | 0.0412 |
| Peak sampled process-tree RSS | 2.00 GB |
| Corpus WER | 22.89% (31 substitutions, 5 deletions, 2 insertions / 166 words) |

WER uses the first timed result per clip. All three transcriptions matched for each clip. RTF divides summed clip-median transcription times by total audio duration. [ASR observations](../runs/asr-baseline/observations.jsonl) · [Dataset revision](https://huggingface.co/datasets/fsicoli/common_voice_22_0/tree/ae911de250fe9375d08e2daa2105b671d659d446) · [Validation protocol](https://arxiv.org/abs/1912.06670).

## Offline voice interaction

Both models stay loaded while the app serves consecutive requests. The macOS sandbox denied external network connections from the app and models. The browser accepted only the app's loopback origin. Browser time includes upload, audio preparation, ASR, Gemma and receiving the answer. Memory is the sampled server-and-model process-tree RSS during processing.

| Shared inputs, 32-token cap | BF16 browser time | MLX browser time | BF16 / MLX sampled RSS |
| --- | ---: | ---: | ---: |
| Driving-test clip (6.984 s) | 1564.95 s | 3.04 s | 8.52 GB / 5.31 GB |
| Conversation clip (8.976 s) | 1578.03 s | 2.79 s | 8.26 GB / 5.44 GB |

The browser exposed the transcript, answer and full timer, cleared the first interaction, accepted a second request on the same server and rejected invalid or silent WAV files. Both optimized voice responses reached the 32-token limit. The separate 64-token optimized voice run took 4.75 s and 4.44 s. Those two replies still reached the higher cap. [BF16 voice evidence](../runs/demo-baseline/browser-observations.json) · [MLX voice evidence](../runs/demo-optimized/browser-observations.json) · [Updated interface replay](../output/video/Digital-Umuganda-offline-voice-demo.mp4).

In a measured clip, Mbaza recognized *ntavuze* as *navuze*, removing negation. After WER normalization, the two texts differ only in that word. Asked to copy the word after *ibyo*, Gemma output “ntavuze” from the reference and “navuze” from the ASR text. A broader yes/no question returned “Oya.” in both cases, showing that the effect depends on the prompt. [Word extraction trace](../runs/error-propagation-literal/comparison.json) · [Yes/no trace](../runs/error-propagation-controlled/comparison.json).

## Recommendation and limits

I recommend Mbaza CPU plus Gemma 4-bit Metal on this Mac. The measured speedup covers both quantization and the runtime change from CPU/disk to Metal. MLX allocator peak reached 7.01 GB in the standalone benchmark and is reported separately from process RSS. The 32-token cap can truncate meaningful responses. The five prompts and 20 clips provide preliminary evidence on this device.

Edge deployment can keep microphone data local during outages. Cloud inference can support larger models when connectivity and privacy requirements permit it. A hybrid can transcribe on-device and send only consented transcripts for selected tasks. Before a phone deployment, verify runtime support, storage, memory, response time, battery drain and throttling on the target handset.
