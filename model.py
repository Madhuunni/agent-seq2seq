"""
model.py
--------
A lightweight character-level Encoder-Decoder Transformer trained from scratch.
No external LLM. No pretrained weights. Learns entirely from intents.json pairs.

Architecture:
  Encoder  – N transformer layers that encode the input sentence
  Decoder  – N transformer layers that auto-regressively generate the target JSON

Why character-level?
  URLs, element IDs and arbitrary values contain tokens that are OOV for any
  fixed word vocabulary.  Character-level encoding handles any new URL or ID
  the user might type without needing vocab updates or retraining.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── vocabulary (character-level) ───────────────────────────────────────────────
SPECIAL = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
CHARS   = (SPECIAL +
           list("abcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789"
                " .,!?;:'\"-_/\\@#$%^&*()+=[]{}|<>`~\n\t"))

char2idx = {c: i for i, c in enumerate(CHARS)}
idx2char = {i: c for c, i in char2idx.items()}

PAD_IDX = char2idx["<PAD>"]
BOS_IDX = char2idx["<BOS>"]
EOS_IDX = char2idx["<EOS>"]
UNK_IDX = char2idx["<UNK>"]
VOCAB_SIZE = len(CHARS)


def encode(text: str) -> list[int]:
    return [char2idx.get(c, UNK_IDX) for c in text]


def decode(ids: list[int]) -> str:
    out = []
    for i in ids:
        if i == EOS_IDX:
            break
        if i not in (PAD_IDX, BOS_IDX):
            out.append(idx2char.get(i, "?"))
    return "".join(out)


# ── positional encoding ────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ── encoder-decoder transformer ────────────────────────────────────────────────
class Seq2SeqTransformer(nn.Module):
    def __init__(
        self,
        vocab_size:  int   = VOCAB_SIZE,
        d_model:     int   = 256,
        nhead:       int   = 4,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout:     float = 0.1,
        max_len:     int   = 1024,
    ):
        super().__init__()
        self.d_model = d_model

        self.src_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.tgt_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.out_proj = nn.Linear(d_model, vocab_size)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode_src(self, src, src_key_padding_mask=None):
        x = self.pos_enc(self.src_emb(src) * math.sqrt(self.d_model))
        return self.transformer.encoder(x, src_key_padding_mask=src_key_padding_mask)

    def decode_tgt(self, tgt, memory, tgt_mask=None,
                   tgt_key_padding_mask=None, memory_key_padding_mask=None):
        x = self.pos_enc(self.tgt_emb(tgt) * math.sqrt(self.d_model))
        out = self.transformer.decoder(
            x, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.out_proj(out)

    def forward(self, src, tgt,
                src_key_padding_mask=None,
                tgt_key_padding_mask=None):
        tgt_len = tgt.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_len, device=src.device
        )
        memory = self.encode_src(src, src_key_padding_mask)
        logits = self.decode_tgt(
            tgt, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return logits   # (batch, tgt_len, vocab_size)

    @torch.no_grad()
    def generate(self, src_ids: list[int], max_new_tokens: int = 512,
                 temperature: float = 1.0, device="cpu") -> list[int]:
        """
        Greedy / temperature-sampled autoregressive generation.
        src_ids: list of int (no batch dim).
        Returns list of int (excludes BOS, stops at EOS).
        """
        self.eval()
        src = torch.tensor([src_ids], dtype=torch.long, device=device)
        src_pad_mask = (src == PAD_IDX)
        memory = self.encode_src(src, src_pad_mask)

        generated = [BOS_IDX]
        for _ in range(max_new_tokens):
            tgt = torch.tensor([generated], dtype=torch.long, device=device)
            tgt_len = tgt.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                tgt_len, device=device
            )
            logits = self.decode_tgt(
                tgt, memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_pad_mask,
            )
            next_logits = logits[0, -1] / temperature
            if temperature == 1.0:
                next_id = int(torch.argmax(next_logits))
            else:
                probs   = F.softmax(next_logits, dim=-1)
                next_id = int(torch.multinomial(probs, 1))
            generated.append(next_id)
            if next_id == EOS_IDX:
                break

        return generated[1:]   # strip BOS
