"""
evaluate.py
-----------
Tests the trained model on:
  1. Seen training examples (memorisation check)
  2. UNSEEN URLs and element IDs (generalisation check — the key goal)

Run:  python evaluate.py [--model model.pth] [--intents intents_sample.json]
"""

import argparse
import json
import os

import torch

from model import Seq2SeqTransformer, encode, decode, VOCAB_SIZE
from prepare_data import build_pairs


UNSEEN_TESTS = [
    # Completely new URL + new ID — never in training data
    {
        "desc": "Unseen URL, unseen ID (navigate + type)",
        "input": "Navigate to http://newapp.company.io/portal. Enter username having the attribute id='loginUser'.",
        "expect_url": "http://newapp.company.io/portal",
        "expect_id": "loginUser",
    },
    {
        "desc": "Unseen URL + two new IDs + values",
        "input": "Go to https://internal.hr.acme.com/onboarding. Enter 'Jane Doe' in id='fullName'. Enter 'jane@acme.com' in id='workEmail'. Click submit.",
        "expect_url": "https://internal.hr.acme.com/onboarding",
        "expect_id": "fullName",
    },
    {
        "desc": "Unseen URL + env vars",
        "input": "Open https://beta.myapp.dev/login. Enter email from environment variable BETA_EMAIL having id='email'. Enter password from environment variable BETA_PASS having id='password'. Click login.",
        "expect_url": "https://beta.myapp.dev/login",
        "expect_env": "BETA_EMAIL",
    },
    {
        "desc": "Unseen localhost port + button id",
        "input": "Navigate to http://localhost:9090/admin. Click the button with id='deleteAllBtn'.",
        "expect_url": "http://localhost:9090/admin",
        "expect_id": "deleteAllBtn",
    },
    {
        "desc": "Navigate only, unusual URL",
        "input": "Visit https://staging.v2.platform.io/users?role=admin&active=true.",
        "expect_url": "https://staging.v2.platform.io/users?role=admin&active=true",
    },
]


def load_model(path, device):
    ckpt  = torch.load(path, map_location=device)
    a     = ckpt["args"]
    model = Seq2SeqTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=a["d_model"],
        nhead=a["nhead"],
        num_encoder_layers=a["enc_layers"],
        num_decoder_layers=a["dec_layers"],
        dim_feedforward=a["d_ff"],
        dropout=0.0,
        max_len=2048,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["epoch"], ckpt["loss"]


def generate(model, sentence, device, max_tokens=700):
    ids = encode(sentence)
    gen = model.generate(ids, max_new_tokens=max_tokens, device=device)
    raw = decode(gen)
    try:
        return json.loads(raw), raw
    except json.JSONDecodeError:
        for s in ["}", "}]}", "}]}"]:
            try:
                return json.loads(raw + s), raw
            except Exception:
                pass
        return None, raw


def check(response, test):
    """Return (pass, notes)."""
    if response is None:
        return False, "JSON parse failed"
    notes = []

    url = test.get("expect_url")
    if url:
        found = (
            response.get("base_url") == url or
            any(s.get("value") == url for s in response.get("steps", []))
        )
        notes.append(f"URL {'✓' if found else '✗'} ({url})")

    eid = test.get("expect_id")
    if eid:
        found = any(
            eid in (s.get("selector") or "") for s in response.get("steps", [])
        )
        notes.append(f"ID {'✓' if found else '✗'} ({eid})")

    env = test.get("expect_env")
    if env:
        found = any(
            s.get("value_from_env") == env for s in response.get("steps", [])
        )
        notes.append(f"ENV {'✓' if found else '✗'} ({env})")

    passed = all("✓" in n for n in notes)
    return passed, ", ".join(notes)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, epoch, loss = load_model(args.model, device)
    print(f"Model loaded (epoch {epoch}, best loss {loss:.4f})\n")

    # ── 1. Training examples ──────────────────────────────────────────────────
    pairs = build_pairs(args.intents)
    print("=" * 70)
    print("SEEN (training) examples")
    print("=" * 70)
    seen_pass = 0
    for p in pairs[:6]:
        resp, raw = generate(model, p["input"], device)
        ok, notes = check(resp, {
            "expect_url": (p["slots"]["urls"] or [None])[0],
            "expect_id":  (p["slots"]["ids"]  or [None])[0],
            "expect_env": (p["slots"]["envs"] or [None])[0],
        })
        status = "PASS" if ok else "FAIL"
        if ok:
            seen_pass += 1
        print(f"[{status}] {p['input'][:70]}")
        print(f"       {notes}")
        print(f"       Output: {raw[:90]}...")
        print()

    # ── 2. Unseen examples ────────────────────────────────────────────────────
    print("=" * 70)
    print("UNSEEN (generalisation) examples — new URLs and IDs")
    print("=" * 70)
    unseen_pass = 0
    for test in UNSEEN_TESTS:
        resp, raw = generate(model, test["input"], device)
        ok, notes = check(resp, test)
        status = "PASS" if ok else "FAIL"
        if ok:
            unseen_pass += 1
        print(f"[{status}] {test['desc']}")
        print(f"       Input : {test['input'][:70]}")
        print(f"       {notes}")
        print(f"       Output: {raw[:90]}...")
        print()

    print("=" * 70)
    print(f"Seen    : {seen_pass}/{min(6,len(pairs))} passed")
    print(f"Unseen  : {unseen_pass}/{len(UNSEEN_TESTS)} passed")
    print("=" * 70)


if __name__ == "__main__":
    base = os.path.dirname(__file__)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default=os.path.join(base, "model.pth"))
    parser.add_argument("--intents", default=os.path.join(base, "intents_sample.json"))
    args = parser.parse_args()
    main(args)
