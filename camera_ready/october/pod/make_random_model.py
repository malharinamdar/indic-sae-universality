"""Create a random-init checkpoint matching an existing model's architecture
(the random-init floor).

  python make_random_model.py --like hindi_54M --seed 1 --out $CKPT_DIR/random_hindi.pt

--init pytorch (default) keeps the released floors' scheme: PyTorch module defaults
(position embeddings N(0,1), token embeddings tied to the uniformly initialized LM head). --init nanogpt reproduces the trained
models' actual step-0 state: every Linear/Embedding N(0,0.02), biases 0, and each
c_proj weight N(0, 0.02/sqrt(2*n_layer)) (TinyStories-Regional model.py, GPT-2 recipe).
"""
import math
import argparse

import torch

import config as C
from slm import GPT, GPTConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--like", default="hindi_54M", help="existing model whose architecture to copy")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", choices=["pytorch", "nanogpt"], default="pytorch")
    args = ap.parse_args()

    ckpt = torch.load(C.CHECKPOINTS[args.like], map_location="cpu", weights_only=False)
    a = ckpt["model_args"]
    torch.manual_seed(args.seed)
    cfg = GPTConfig(block_size=a["block_size"], vocab_size=a["vocab_size"],
                    n_layer=a["n_layer"], n_head=a["n_head"], n_embd=a["n_embd"],
                    dropout=0.0, bias=a["bias"])
    model = GPT(cfg)
    if args.init == "nanogpt":
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
                    torch.nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                    if getattr(mod, "bias", None) is not None:
                        torch.nn.init.zeros_(mod.bias)
            for pn, p in model.named_parameters():
                if pn.endswith("c_proj.weight"):
                    torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
    torch.save({"model": model.state_dict(), "model_args": a, "seed": args.seed,
                "random_init": True, "like": args.like, "init": args.init}, args.out)
    n = sum(p.numel() for p in model.parameters()) - model.transformer.wpe.weight.numel()
    print(f"[make_random] {n/1e6:.1f}M params, {args.like} architecture, {args.init} init, "
          f"seed {args.seed} -> {args.out}")


if __name__ == "__main__":
    main()
