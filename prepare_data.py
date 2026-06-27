"""
prepare_data.py
---------------
Converts intents.json into (input_sentence, target_json_string) pairs
for seq2seq training.

The model learns to:
  input : "Navigate to http://localhost:4200/. Enter email id='emailId' value 'test@x.com'. Click login."
  output: '{"steps": [{"action": "navigate", "value": "http://localhost:4200/"}, ...]}'

Dynamic values present in the input (URLs, IDs, field values, env vars) are
extracted by pattern-matching the INPUT at data-prep time to populate the
response template, producing a concrete target JSON the model must learn
to reproduce — entirely from the input tokens.
"""

import json
import re
import os

# ── slot extraction from raw pattern text ──────────────────────────────────────
URL_RE   = re.compile(r'https?://[^\s\'".,]+')
ID_RE    = re.compile(r"id=['\"]?([\w-]+)['\"]?")
VAL_RE   = re.compile(r"value\s+['\"]([^'\"]+)['\"]|['\"]([^'\"]+)['\"]")
ENV_RE   = re.compile(r"environment variable\s+(\w+)")


def extract_slots(sentence: str) -> dict:
    urls   = URL_RE.findall(sentence)
    ids    = ID_RE.findall(sentence)
    envs   = ENV_RE.findall(sentence)
    # quoted values that are NOT urls / env var names / ids
    raw_vals = VAL_RE.findall(sentence)
    values = []
    for g1, g2 in raw_vals:
        v = g1 or g2
        if v and not v.startswith("http") and v not in envs and v not in ids:
            values.append(v)

    return {"urls": urls, "ids": ids, "values": values, "envs": envs}


def fill_template(template: dict, slots: dict) -> dict:
    """
    Replace __URL_1__, __ID_1__, __VALUE_1__, __ENV_1__, __FIELD_1__ etc.
    inside a response template dict using extracted slots.
    """
    import copy
    result = copy.deepcopy(template)
    result_str = json.dumps(result)

    urls   = slots["urls"]
    ids    = slots["ids"]
    values = slots["values"]
    envs   = slots["envs"]

    # Replace positional placeholders
    for i, url in enumerate(urls, 1):
        result_str = result_str.replace(f"__URL_{i}__", url)

    for i, eid in enumerate(ids, 1):
        result_str = result_str.replace(f"__ID_{i}__", eid)
        # derive a human label from the id (camelCase → words)
        label = re.sub(r'([A-Z])', r' \1', eid).strip().lower()
        result_str = result_str.replace(f"__FIELD_{i}__", label)

    for i, val in enumerate(values, 1):
        result_str = result_str.replace(f"__VALUE_{i}__", val)

    for i, env in enumerate(envs, 1):
        result_str = result_str.replace(f"__ENV_{i}__", env)

    # Clear any unfilled placeholders
    result_str = re.sub(r'"__[A-Z_0-9]+__"', '"null"', result_str)
    result_str = re.sub(r'__[A-Z_0-9]+__', '', result_str)

    return json.loads(result_str)


def build_pairs(intents_path: str) -> list[dict]:
    with open(intents_path) as f:
        data = json.load(f)

    pairs = []
    for intent in data["intents"]:
        tag      = intent["tag"]
        template = intent["responses"][0]   # use first response as the template

        for pattern in intent["patterns"]:
            slots  = extract_slots(pattern)
            filled = fill_template(template, slots)

            # Compact JSON as target string (no indent — shorter sequence for the model)
            target = json.dumps(filled, separators=(",", ":"))

            pairs.append({
                "tag":    tag,
                "input":  pattern.strip(),
                "target": target,
                "slots":  slots,   # kept for inspection, not used during training
            })

    return pairs


if __name__ == "__main__":
    src = os.path.join(os.path.dirname(__file__), "intents_sample.json")
    pairs = build_pairs(src)

    out_path = os.path.join(os.path.dirname(__file__), "training_pairs.json")
    with open(out_path, "w") as f:
        json.dump(pairs, f, indent=2)

    print(f"Generated {len(pairs)} training pairs → {out_path}")
    print("\nExample pair:")
    p = pairs[0]
    print(f"  INPUT : {p['input']}")
    print(f"  TARGET: {p['target'][:120]}...")
    print(f"  SLOTS : {p['slots']}")
