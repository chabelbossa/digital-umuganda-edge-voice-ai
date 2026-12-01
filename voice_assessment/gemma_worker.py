"""Serve a local Gemma Safetensors checkpoint over the subprocess pipes."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from .runtime import CONTEXT_SIZE, MAX_TOKENS, SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cpu-memory-mib", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoTokenizer

        torch.set_num_threads(args.threads)
        torch.manual_seed(17)
        tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
        model = AutoModelForMultimodalLM.from_pretrained(
            args.source,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory={"cpu": args.cpu_memory_mib * 1024**2},
        ).eval()
    placement = getattr(model, "hf_device_map", {"": str(model.device)})
    print(json.dumps({"status": "ready", "device_map": placement}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr), torch.inference_mode():
                prompt = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": request["prompt"]},
                ]
                inputs = tokenizer.apply_chat_template(
                    prompt, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=True, return_tensors="pt",
                )
                if inputs["input_ids"].shape[-1] + args.max_tokens > CONTEXT_SIZE:
                    raise ValueError("Prompt exceeds this configuration's context limit.")
                output = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False)
                tokens = output[0, inputs["input_ids"].shape[-1]:]
                response = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            result = {"response": response, "generated_tokens": len(tokens)}
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
