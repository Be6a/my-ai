"""Create an initial MY AI 150M checkpoint with random weights.

This creates a model checkpoint that chat_150m.py can load, but random weights
are NOT trained and will not produce meaningful answers. Run training afterward.
"""
import argparse
from pathlib import Path
import torch
from model_150m import GPTConfig, MYAI150M, count_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="checkpoints/my_ai_150m.pt")
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--fp16", action="store_true",
                        help="Save weights in FP16 to reduce file size.")
    args = parser.parse_args()

    config = GPTConfig(block_size=args.block_size)
    model = MYAI150M(config)
    params = count_parameters(model)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    state = model.state_dict()
    if args.fp16:
        state = {key: value.half() if value.is_floating_point() else value
                 for key, value in state.items()}

    torch.save({
        "model": state,
        "config": config.__dict__,
        "step": 0,
        "parameters": params,
        "note": "Random initialization only. NOT pretrained or conversational."
    }, output)

    print(f"Saved: {output.resolve()}")
    print(f"Trainable parameters: {params:,}")
    print(f"File size: {output.stat().st_size / (1024**2):.1f} MiB")
    print("IMPORTANT: random weights are not trained. Run train_150m.py with a real corpus.")


if __name__ == "__main__":
    main()
