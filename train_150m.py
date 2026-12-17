"""Train MY AI 150M from random initialization on a UTF-8 text corpus.

Each UTF-8 byte is treated as one token (0..255). This is an educational
research starter, not a production training recipe.
"""
import argparse
import time
from pathlib import Path

import torch
from model_150m import GPTConfig, MYAI150M, count_parameters


def load_bytes(path: Path):
    raw = path.read_bytes()
    if len(raw) < 4096:
        raise ValueError(
            "data.txt is too small. Provide at least a few thousand UTF-8 bytes; "
            "much more is needed for useful training."
        )
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.long)
    split = int(len(data) * 0.98)
    if split <= 1024 or len(data) - split <= 512:
        raise ValueError("Corpus is too small for a train/validation split.")
    return data[:split], data[split:], len(raw)


def get_batch(source, batch_size, block_size, device):
    ix = torch.randint(0, len(source) - block_size - 1, (batch_size,))
    offsets = torch.arange(block_size)
    x = source[ix[:, None] + offsets[None, :]]
    y = source[ix[:, None] + offsets[None, :] + 1]
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, device, eval_iters=5):
    model.eval()
    result = {}
    for name, source in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(source, batch_size, block_size, device)
            _, loss = model(x, y)
            losses.append(float(loss.item()))
        result[name] = sum(losses) / len(losses)
    model.train()
    return result


def main():
    parser = argparse.ArgumentParser(description="Train MY AI 150M from scratch")
    parser.add_argument("--data", default="data.txt")
    parser.add_argument("--out", default="checkpoints/my_ai_150m.pt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.grad_accum, args.block_size) < 1:
        parser.error("steps, batch-size, grad-accum, and block-size must be positive")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit(
            "CUDA GPU not detected. 150M training on CPU can be extremely slow. "
            "Use --allow-cpu only when you intentionally want a CPU run."
        )
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    config = GPTConfig(block_size=args.block_size)
    train_data, val_data, nbytes = load_bytes(Path(args.data))
    model = MYAI150M(config).to(device)
    n_params = count_parameters(model)
    print(f"Device: {device}")
    print(f"Corpus: {nbytes:,} UTF-8 bytes")
    print(f"Train/validation: {len(train_data):,} / {len(val_data):,} bytes")
    print(f"Trainable parameters: {n_params:,} ({n_params / 1e6:.3f}M)")
    print("Initialization: random. No pretrained model is loaded.")
    if nbytes < 10_000_000:
        print("WARNING: corpus is under 10 MB. This is only a smoke-test dataset.")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    start_step = 0
    out_path = Path(args.out)
    if args.resume and out_path.exists():
        checkpoint = torch.load(out_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint.get("step", 0))
        print(f"Resuming from step {start_step}")

    use_amp = device == "cuda"
    amp_dtype = (
        torch.bfloat16
        if use_amp and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(use_amp and amp_dtype == torch.float16)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    model.train()

    final_step = start_step + args.steps
    for step in range(start_step + 1, final_step + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(
                train_data, args.batch_size, args.block_size, device
            )
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    _, loss = model(x, y)
                    loss = loss / args.grad_accum
            else:
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            total_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.eval_every == 0 or step == final_step:
            metrics = estimate_loss(
                model, train_data, val_data, args.batch_size,
                args.block_size, device, eval_iters=args.eval_iters
            )
            elapsed = time.time() - started
            print(
                f"step {step:>7} | batch_loss {total_loss:.4f} | "
                f"train {metrics['train']:.4f} | val {metrics['val']:.4f} | "
                f"{elapsed:.1f}s"
            )
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": config.__dict__,
                    "step": step,
                    "parameters": n_params,
                    "corpus_bytes": nbytes,
                    "note": "Initialized and trained from random weights; byte-level model.",
                },
                out_path,
            )
            print(f"Checkpoint saved: {out_path}")

    print("Training run finished. This does not guarantee conversational ability.")


if __name__ == "__main__":
    main()
