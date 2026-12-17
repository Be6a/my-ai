"""Create a random Qbety 500M checkpoint. It is NOT a trained language model."""
import argparse
from pathlib import Path
import torch

from model_500m import GPTConfig, Qbety500M, count_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="checkpoints/qbety_500m.pt")
    parser.add_argument("--block-size", type=int, default=512)
    args = parser.parse_args()

    config = GPTConfig(block_size=args.block_size)
    # This initialization needs several GB of RAM. Do not run if the machine
    # cannot provide enough free memory.
    model = Qbety500M(config)
    params = count_parameters(model)
    if not 490_000_000 <= params <= 520_000_000:
        raise RuntimeError(f"Unexpected parameter count: {params:,}")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "config": config.__dict__,
        "step": 0,
        "parameters": params,
        "system_prompt": Path("system_prompt.txt").read_text(encoding="utf-8"),
        "note": "Randomly initialized. Not trained; not yet conversational."
    }, output)
    print(f"Saved: {output.resolve()}")
    print(f"Parameters: {params:,} ({params/1e6:.2f}M)")
    print(f"File size: {output.stat().st_size/1024**3:.2f} GiB")
    print("This is an untrained starting checkpoint, not a finished chatbot.")


if __name__ == "__main__":
    main()
