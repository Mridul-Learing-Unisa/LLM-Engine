#!/usr/bin/env python3
"""Ground truth from the official Hugging Face implementation."""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("prompt")
    ap.add_argument("-n", type=int, default=40, help="tokens to generate")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).float()
    model.eval()

    ids = tok(args.prompt, return_tensors="pt").input_ids
    print("prompt token ids:", ids[0].tolist())

    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=args.n, do_sample=False)
    print("greedy continuation:")
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()