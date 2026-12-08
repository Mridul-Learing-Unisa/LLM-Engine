#!/usr/bin/env python3
"""Convert a Hugging Face Llama-architecture model to llm-engine's .bin format."""
import argparse
import struct
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def unpermute(w, n_heads, rows, cols):
    """Hugging Face rotates the two HALVES of each head; our rope() rotates
    neighbouring PAIRS. Reorder the rows of wq/wk so both give the same result."""
    return w.view(n_heads, 2, rows // n_heads // 2, cols).transpose(1, 2).reshape(rows, cols)


def write(f, t):
    f.write(t.detach().to(torch.float32).cpu().contiguous().numpy().tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="Hugging Face model id or local folder")
    ap.add_argument("out", help="output .bin path")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model).float()
    cfg = model.config
    sd = model.state_dict()

    dim = cfg.hidden_size
    hidden = cfg.intermediate_size
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", None) or n_heads
    vocab = cfg.vocab_size
    seq_len = min(args.max_seq_len, cfg.max_position_embeddings)
    head = dim // n_heads
    kv_dim = n_kv * head

    theta = float(getattr(cfg, "rope_theta", 10000.0))
    if theta != 10000.0 or getattr(cfg, "rope_scaling", None):
        print("WARNING: this model uses different RoPE settings than llm-engine supports", file=sys.stderr)

    shared = "lm_head.weight" not in sd or bool(getattr(cfg, "tie_word_embeddings", False))
    header_vocab = vocab if shared else -vocab

    def layer(name, i):
        return sd[f"model.layers.{i}.{name}"]

    with open(args.out, "wb") as f:
        f.write(struct.pack("7i", dim, hidden, n_layers, n_heads, n_kv, header_vocab, seq_len))
        write(f, sd["model.embed_tokens.weight"])
        for i in range(n_layers):
            write(f, layer("input_layernorm.weight", i))
        for i in range(n_layers):
            write(f, unpermute(layer("self_attn.q_proj.weight", i), n_heads, dim, dim))
        for i in range(n_layers):
            write(f, unpermute(layer("self_attn.k_proj.weight", i), n_kv, kv_dim, dim))
        for i in range(n_layers):
            write(f, layer("self_attn.v_proj.weight", i))
        for i in range(n_layers):
            write(f, layer("self_attn.o_proj.weight", i))
        for i in range(n_layers):
            write(f, layer("post_attention_layernorm.weight", i))
        for i in range(n_layers):
            write(f, layer("mlp.gate_proj.weight", i))
        for i in range(n_layers):
            write(f, layer("mlp.down_proj.weight", i))
        for i in range(n_layers):
            write(f, layer("mlp.up_proj.weight", i))
        write(f, sd["model.norm.weight"])

        freqs = 1.0 / (theta ** (np.arange(0, head, 2, dtype=np.float32) / head))
        angles = np.outer(np.arange(seq_len, dtype=np.float32), freqs)
        f.write(np.cos(angles).astype(np.float32).tobytes())
        f.write(np.sin(angles).astype(np.float32).tobytes())

        if not shared:
            write(f, sd["lm_head.weight"])

    print(f"wrote {args.out}: dim={dim} hidden={hidden} layers={n_layers} heads={n_heads} "
          f"kv_heads={n_kv} vocab={vocab} seq_len={seq_len} shared={shared}")


if __name__ == "__main__":
    main()