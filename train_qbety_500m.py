"""Train Qbety 500M from scratch on a UTF-8 byte corpus.

For an actual useful chat model, a large licensed corpus and substantial compute
are required. The CPU option is for deliberate small experiments only.
"""
import argparse
import time
from pathlib import Path
import torch

from model_500m import GPTConfig, Qbety500M, count_parameters


def load_corpus(path: Path):
    raw = path.read_bytes()
    if len(raw) < 4096:
        raise ValueError("Corpus is too small. Provide at least 4 KB; useful training requires far more.")
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
    split = int(len(data) * 0.98)
    if split <= 2048 or len(data) - split <= 256:
        raise ValueError("Corpus is too small for train/validation split.")
    return data[:split], data[split:], len(raw)


def get_batch(data, batch_size, block_size, device):
    starts = torch.randint(0, len(data)-block_size-1, (batch_size,))
    offsets = torch.arange(block_size)
    x = data[starts[:, None] + offsets[None, :]]
    y = data[starts[:, None] + offsets[None, :] + 1]
    return x.to(device), y.to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data_demo.txt")
    p.add_argument("--out", default="checkpoints/qbety_500m.pt")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-optimizer", action="store_true", help="Include AdamW state in checkpoint; uses several extra GB.")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--checkpoint-fp16", action="store_true", help="Save model weights in FP16 to halve checkpoint size.")
    args = p.parse_args()

    if min(args.steps, args.batch_size, args.grad_accum, args.block_size, args.save_every, args.threads) < 1:
        p.error("All counts must be positive.")
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit("CUDA is unavailable. Add --allow-cpu only for a deliberately slow CPU experiment.")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    train_data, val_data, corpus_bytes = load_corpus(Path(args.data))
    config = GPTConfig(block_size=args.block_size)
    model = Qbety500M(config).to(device)
    params = count_parameters(model)
    print(f"Name: Qbety | Creator: Be6aCompany")
    print(f"Device: {device} | Corpus: {corpus_bytes:,} bytes")
    print(f"Parameters: {params:,} ({params/1e6:.2f}M)")
    print("Initialization: random weights, no pretrained base model.")
    print("WARNING: 500M CPU training is exceptionally slow and memory intensive.")
    if corpus_bytes < 10_000_000:
        print("WARNING: corpus is under 10 MB. The included data_demo.txt is only for a smoke test, not meaningful language training.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    start_step = 0
    if args.resume and output.exists():
        checkpoint = torch.load(output, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint.get("step", 0))
        print(f"Resuming from step {start_step}")

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    model.train()
    started = time.time()

    for step in range(start_step + 1, start_step + args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.block_size, device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    _, loss = model(x, y, gradient_checkpointing=True)
                    loss = loss / args.grad_accum
            else:
                _, loss = model(x, y, gradient_checkpointing=True)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            total_loss += float(loss.detach().item())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % args.save_every == 0 or step == start_step + args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, 1, args.block_size, device)
                _, val_loss = model(vx, vy)
            model.train()
            model_state = model.state_dict()
            if args.checkpoint_fp16:
                model_state = {
                    key: (value.detach().to(dtype=torch.float16, device="cpu")
                          if value.is_floating_point() else value.detach().cpu())
                    for key, value in model_state.items()
                }
            checkpoint = {
                "model": model_state,
                "config": config.__dict__,
                "step": step,
                "parameters": params,
                "corpus_bytes": corpus_bytes,
                "system_prompt": Path("system_prompt.txt").read_text(encoding="utf-8"),
                "note": "Qbety initialized and trained from random weights on the provided corpus."
            }
            if args.save_optimizer:
                checkpoint["optimizer"] = optimizer.state_dict()
            torch.save(checkpoint, output)
            print(f"step {step} | train loss {total_loss:.4f} | val loss {val_loss.item():.4f} | {time.time()-started:.1f}s")
            print(f"Checkpoint: {output.resolve()}")
    print("Run completed. Checkpoint is not guaranteed to be a capable conversational model.")


if __name__ == "__main__":
    main()
