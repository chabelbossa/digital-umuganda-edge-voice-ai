# Evidence status

Standalone assessment started December 1, 2026. The [technical report](report-draft.md) summarizes the measured results and limits.

| Requirement | Evidence |
| --- | --- |
| Approved Gemma baseline | The pinned 23,919,549,408-byte BF16 source passed SHA-256 verification. The baseline completed all five prompts offline on the M3 Pro. |
| Local model transformation | MLX-LM converted the exact Gemma source to two locally generated 4-bit shards totaling 6,699,161,758 bytes. The original checkpoint is preserved. The conversion and raw benchmark records include the command, runtimes and digests. |
| Standalone LLM evaluation | Five frozen prompts, three tasks, five warm-ups and 15 measured responses per configuration. Median request time moved from 496.31 s to 1.15 s. Both configurations have the same quality scores and truncate the library summary at 32 tokens. The optimized model completes it in 2.41 s median in a separate 64-token diagnostic. |
| ASR evaluation inputs | The frozen ASR set has 20 Kinyarwanda Common Voice test clips from distinct speaker IDs, 150.576 seconds in total. The public CC0 release publishes affirmative human vote counts for each audio–transcript pair and omits validator names. |
| Approved Mbaza baseline | The downloaded CC BY 4.0 copy matches the publisher's pinned SHA-256. The unchanged FP32 checkpoint completed 60 measured transcriptions on CPU offline. Corpus WER was 22.9% and median transcription time was 0.31 s. [Precision probe](../runs/verification/mbaza-precision.json). |
| Offline app and error propagation | Real models handled both matched clips twice as separate configurations. The optimized browser measured 3.04 s and 2.79 s. BF16 measured 1,564.95 s and 1,578.03 s. Each session handled silent and invalid files, cleared the first interaction and reused its loaded models for the second. A measured one-word ASR error changed the extracted answer from `ntavuze` to `navuze`. [Browser evidence](../runs/demo-optimized/browser-observations.json) · [Error trace](../runs/error-propagation-literal/comparison.json). |
| Demonstration | The repository includes a narrated edit of real Chrome footage and baseline captures. The long BF16 waits are removed in the edit. The interface timers and preserved raw logs show full request times. |
| Automated checks | Twelve checks cover corpus metrics, audio validation, pipeline errors, model timeout, manifest freezing, run continuation, pinned-checkpoint import and real error selection for propagation. |

The matched Gemma comparison uses Transformers CPU/disk placement for BF16 and MLX Metal for 4-bit. The measured speedup describes the complete configuration change. Process-tree RSS and MLX allocator peaks use different scopes. See the [reproduction commands](../README.md) and [effort log](effort.md).
