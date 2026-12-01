"""Run the locally quantized Gemma checkpoint on Apple Silicon."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from .runtime import CONTEXT_SIZE, MAX_TOKENS, SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = parser.parse_args()

    with redirect_stdout(sys.stderr):
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        mx.set_default_device(mx.gpu)
        mx.random.seed(17)
        generation = json.loads((args.source / "generation_config.json").read_text(encoding="utf-8"))
        model, tokenizer = load(args.source)
        tokenizer.eos_token_ids = generation["eos_token_id"]
        logits_processors = make_logits_processors(
            logit_bias={token: float("-inf") for token in generation.get("suppress_tokens", [])}
        )
        sampler = make_sampler(temp=0)

    print(json.dumps({"status": "ready", "device_map": {"": "mlx:metal"}}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                prompt = tokenizer.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": request["prompt"]}],
                    add_generation_prompt=True, enable_thinking=False,
                )
                if len(prompt) + args.max_tokens > CONTEXT_SIZE:
                    raise ValueError("Prompt exceeds this configuration's context limit.")
                mx.reset_peak_memory()
                tokens = [step.token for step in stream_generate(
                    model, tokenizer, prompt, max_tokens=args.max_tokens,
                    sampler=sampler, logits_processors=logits_processors,
                )]
                response = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                result = {"response": response, "generated_tokens": len(tokens),
                          "mlx_peak_allocator_bytes": mx.get_peak_memory()}
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
