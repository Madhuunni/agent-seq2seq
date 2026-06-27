"""
chat.py
-------
Interactive chatbot that:
  1. Accepts a natural-language Selenium instruction
  2. Runs it through the trained Seq2Seq Transformer
  3. Returns a structured JSON test-step object

The model extracts dynamic values (URLs, IDs, field values, env vars)
directly from the input — no regex post-processing.

Run:  python chat.py [--model model.pth]
"""

import argparse
import json
import os
import sys

import torch

from model import Seq2SeqTransformer, encode, decode, VOCAB_SIZE


# ── load checkpoint ────────────────────────────────────────────────────────────
def load_model(path: str, device: torch.device) -> Seq2SeqTransformer:
    ckpt = torch.load(path, map_location=device)
    a    = ckpt["args"]
    model = Seq2SeqTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=a["d_model"],
        nhead=a["nhead"],
        num_encoder_layers=a["enc_layers"],
        num_decoder_layers=a["dec_layers"],
        dim_feedforward=a["d_ff"],
        dropout=0.0,         # no dropout at inference
        max_len=2048,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded model from '{path}'  (epoch {ckpt['epoch']}, loss {ckpt['loss']:.4f})")
    return model


# ── generate and parse ─────────────────────────────────────────────────────────
def generate_response(model, sentence: str, device, max_tokens=700) -> dict | None:
    src_ids = encode(sentence)
    gen_ids = model.generate(src_ids, max_new_tokens=max_tokens, device=device)
    raw     = decode(gen_ids)

    # Attempt to parse as JSON
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Model output might be slightly truncated; try to repair trailing bracket
        for suffix in ["}", "}]}", "}]}"] :
            try:
                return json.loads(raw + suffix)
            except json.JSONDecodeError:
                pass
        return {"raw_output": raw, "parse_error": "Could not decode model output as JSON"}


# ── pretty print response ──────────────────────────────────────────────────────
def display(response: dict):
    if "parse_error" in response:
        print(f"\n⚠  Parse error: {response['parse_error']}")
        print(f"   Raw output : {response.get('raw_output', '')[:200]}")
        return

    print(f"\n✅  Test: {response.get('test_name', 'Test')}")
    print(f"   Base URL: {response.get('base_url', '—')}")
    print(f"   Steps:")
    for step in response.get("steps", []):
        action   = step.get("action", "?")
        selector = step.get("selector") or "—"
        value    = step.get("value") or step.get("value_from_env") or "—"
        desc     = step.get("description", "")
        print(f"     [{step.get('step_no','?')}] {action:10s}  selector={selector}  value={value}")
        if desc:
            print(f"           ↳ {desc}")


# ── main loop ──────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.model):
        print(f"ERROR: model file '{args.model}' not found. Run train.py first.")
        sys.exit(1)

    model = load_model(args.model, device)

    print("\n── Agent Chat (seq2seq mode) ──────────────────────────────")
    print("Describe your Selenium test step in plain English.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            sentence = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not sentence:
            continue
        if sentence.lower() in ("quit", "exit"):
            print("Bye!")
            break

        response = generate_response(model, sentence, device)
        display(response)
        print()


if __name__ == "__main__":
    base = os.path.dirname(__file__)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.path.join(base, "model.pth"))
    args = parser.parse_args()
    main(args)
