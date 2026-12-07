#!/usr/bin/env python3
"""Torch-native Kenchi 2 app: load the packed checkpoint and generate.

Reads the packed checkpoint through ``kenchi2.model_torch.load_packed`` and the
tokenizer/renderer through the shared codec (``codec.py``).  Generation is a
greedy argmax over the model logits; the parsed output goes through
``Codec.parse``, so the messages returned here are the same raw messages the
server returns for the same prompt.

    python torch_app.py --prompt "Who wrote Frankenstein?"
    python torch_app.py --weights MODEL_DIR/model.safetensors --config MODEL_DIR/config.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch  # noqa: E402  (torch-native app; imported at module load)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kenchi2.model_torch import load_packed  # noqa: E402


def _codec():
    """The pilot Codec: the pilot dir under the package, generated if missing."""
    from kenchi2.codec import Codec, generate_pilot_tokenizer
    pilot = Path(__file__).resolve().parent / "kenchi2" / "pilot"
    if not (pilot / "tokenizer.model").is_file():
        generate_pilot_tokenizer(pilot / "tokenizer.model")
    return Codec(pilot)


@torch.inference_mode()
def suppress_enabled(suppress=None):
    """Decode-time ban of config `kenchi_suppress_token_ids` (placeholder/extra control
    pieces); on by default, off with suppress=False or KENCHI_SUPPRESS=0 (evaluation)."""
    import os
    return (os.environ.get("KENCHI_SUPPRESS", "1") != "0") if suppress is None else bool(suppress)


@torch.inference_mode()
def generate(model, prompt_ids, max_new_tokens, eos_id=None, suppress=None, on_token=None, sampling=None,
             codec=None):
    """Greedy argmax continuation with the model's KV cache.

    Banned ids (model.suppress_ids) are masked before the argmax, which equals
    renormalizing the full generator-plus-pointer mixture over the allowed ids.

    Returns the new ids only (the prompt is not repeated).  Each step feeds the
    single uncached id and reads ``logits.argmax(-1)`` of the last position.
    """
    ids = prompt_ids if isinstance(prompt_ids, torch.Tensor) else torch.tensor([prompt_ids], dtype=torch.long)
    ids = ids.to(torch.long)
    context = int(model.cfg["context"])
    cache = model.new_cache()
    from kenchi2.prose_sampling import decide, sample, stop_loop, stop_trace_at_newline
    out: list[int] = []
    total = int(ids.shape[1])
    banned = list(getattr(model, 'suppress_ids', None) or []) if suppress_enabled(suppress) else []
    while len(out) < int(max_new_tokens) and total < context:
        # GQA needs only the last prompt distribution, not [B,32768,V].
        logits = model.prefill(ids, cache) if not out and hasattr(model, 'prefill') else model(ids, cache=cache)
        row = logits[0, -1]
        if banned:
            row = row.clone()
            row[banned] = float('-inf')
        ban, sampled = decide(sampling[0], out, sampling) if sampling else (set(), False)
        if eos_id is not None:
            ban.discard(eos_id)
        if sampled:
            nxt = sample(row.float().detach().cpu().numpy(), out, sampling[1], sampling[2], ban)
        else:
            if ban:
                row = row.clone()
                row[list(ban)] = float('-inf')
            nxt = int(row.argmax().item())
        guard_codec = codec if codec is not None else (sampling[0] if sampling else None)
        if guard_codec is not None:       # traces follow tool results, where `sampling` is None: needs the codec itself
            nxt = stop_trace_at_newline(guard_codec, out, stop_loop(guard_codec, out, nxt))
        if nxt == eos_id:
            break
        out.append(nxt)
        if on_token is not None:
            on_token(nxt)
        total += 1
        ids = torch.tensor([[nxt]], dtype=torch.long)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Torch-native Kenchi 2 app.")
    ap.add_argument("--weights", default=str(Path(__file__).resolve().parent / "kenchi2" / "pilot"),
                    help="packed checkpoint directory (model.safetensors + config.json)")
    ap.add_argument("--config", default=None, help="config JSON (for --weights directories it is read there)")
    ap.add_argument("--prompt", default="Hello.", help="the user message to generate from")
    ap.add_argument("--system", default=None, help="optional system message")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--verbose", action="store_true", help="print the generated token ids")
    args = ap.parse_args(argv)

    weights = Path(args.weights).expanduser()
    if not weights.is_dir():
        print(f"torch_app.py: {weights} not found. Export a packed checkpoint there "
              f"(kenchi2.model_torch.export_packed) or point --weights at another directory.",
              file=sys.stderr)
        return 1
    model = load_packed(weights)
    codec = _codec()
    messages = [{"role": "system", "content": args.system}] if args.system else []
    messages.append({"role": "user", "content": args.prompt})
    prompt_ids = codec.prompt(messages)
    if not prompt_ids or len(prompt_ids) + args.max_new_tokens > int(model.cfg["context"]):
        print(f"torch_app.py: prompt ({len(prompt_ids)} ids) plus max-new-tokens "
              f"({args.max_new_tokens}) does not fit the context of {int(model.cfg['context'])}.",
              file=sys.stderr)
        return 1
    gen = generate(model, codec.prompt(messages), args.max_new_tokens, codec.eos_id)
    message = codec.parse(gen)
    print(json.dumps(message, ensure_ascii=False))
    if args.verbose:
        print(f"[generated ids: {gen}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
