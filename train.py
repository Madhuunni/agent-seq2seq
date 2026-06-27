"""
train.py
--------
Trains the character-level Seq2Seq Transformer on (input, target_json) pairs
generated from intents.json.

Run:  python train.py [--intents intents_sample.json] [--epochs 300]
"""

import argparse
import json
import os
import math
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from model import (
    Seq2SeqTransformer,
    encode, decode,
    PAD_IDX, BOS_IDX, EOS_IDX,
    VOCAB_SIZE,
)
from prepare_data import build_pairs


# ── dataset ────────────────────────────────────────────────────────────────────
class IntentDataset(Dataset):
    def __init__(self, pairs: list[dict]):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p   = self.pairs[idx]
        src = torch.tensor(encode(p["input"]),  dtype=torch.long)
        tgt = torch.tensor(
            [BOS_IDX] + encode(p["target"]) + [EOS_IDX],
            dtype=torch.long,
        )
        return src, tgt


def collate_fn(batch):
    srcs, tgts = zip(*batch)
    src_padded = pad_sequence(srcs, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgts, batch_first=True, padding_value=PAD_IDX)
    return src_padded, tgt_padded


# ── training loop ──────────────────────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── data ──
    pairs = build_pairs(args.intents)
    random.shuffle(pairs)
    print(f"Training pairs: {len(pairs)}")

    dataset    = IntentDataset(pairs)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    # ── model ──
    model = Seq2SeqTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.d_ff,
        dropout=args.dropout,
        max_len=2048,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    # ── optimiser + scheduler ──
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.05)

    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for src, tgt in dataloader:
            src = src.to(device)
            tgt = tgt.to(device)

            # teacher forcing: feed tgt[:-1], predict tgt[1:]
            tgt_in  = tgt[:, :-1]
            tgt_out = tgt[:, 1:]

            src_pad_mask = (src == PAD_IDX)
            tgt_pad_mask = (tgt_in == PAD_IDX)

            logits = model(src, tgt_in, src_pad_mask, tgt_pad_mask)

            # reshape for CrossEntropyLoss: (N, C, L)
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                tgt_out.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(dataloader)
        elapsed  = time.time() - t0

        if epoch % args.log_every == 0:
            print(
                f"Epoch {epoch:4d}/{args.epochs} | "
                f"loss={avg_loss:.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | "
                f"{elapsed:.1f}s"
            )

        # ── save best checkpoint ──
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "args":        vars(args),
                "loss":        best_loss,
            }, args.save_path)

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print(f"Checkpoint saved to: {args.save_path}")

    # ── quick sanity check ──
    print("\n── Sanity check (greedy decode on training examples) ──")
    ckpt  = torch.load(args.save_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    for p in random.sample(pairs, min(3, len(pairs))):
        src_ids  = encode(p["input"])
        gen_ids  = model.generate(src_ids, max_new_tokens=600, device=device)
        gen_text = decode(gen_ids)
        print(f"\n  INPUT : {p['input']}")
        print(f"  EXPECT: {p['target'][:80]}...")
        print(f"  GOT   : {gen_text[:80]}...")


# ── entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    base = os.path.dirname(__file__)

    parser = argparse.ArgumentParser()
    parser.add_argument("--intents",    default=os.path.join(base, "intents_sample.json"))
    parser.add_argument("--save_path",  default=os.path.join(base, "model.pth"))
    parser.add_argument("--epochs",     type=int,   default=1000)
    parser.add_argument("--batch_size", type=int,   default=4)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--d_model",    type=int,   default=256)
    parser.add_argument("--nhead",      type=int,   default=4)
    parser.add_argument("--enc_layers", type=int,   default=3)
    parser.add_argument("--dec_layers", type=int,   default=3)
    parser.add_argument("--d_ff",       type=int,   default=512)
    parser.add_argument("--dropout",    type=float, default=0.1)
    parser.add_argument("--log_every",  type=int,   default=50)
    args = parser.parse_args()

    train(args)
