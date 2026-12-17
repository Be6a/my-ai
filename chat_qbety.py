"""Qbety — chat runner for a trained Qbety 500M checkpoint."""
import argparse
from pathlib import Path
import sys
import torch

from model_500m import GPTConfig, Qbety500M


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/qbety_500m.pt")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--system-prompt", default="system_prompt.txt")
    args = p.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"Файл модели не найден: {model_path.resolve()}")
        print("Сначала создай стартовый checkpoint:")
        print(r".venv\Scripts\python.exe init_qbety_500m.py")
        print("Затем обучи его на большом корпусе. Случайные веса не умеют разговаривать.")
        sys.exit(2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    model = Qbety500M(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    system_path = Path(args.system_prompt)
    if system_path.is_file():
        system_text = system_path.read_text(encoding="utf-8").strip()
    else:
        system_text = checkpoint.get("system_prompt", "Ты — Qbety, ИИ Be6aCompany. Отвечай по-русски.")
    system_bytes = (system_text + "\n").encode("utf-8")
    history = b""

    print("Qbety — ИИ, созданный Be6aCompany.")
    print("Напиши 'выход', чтобы завершить чат.")
    print("Важно: качество ответов зависит от обучения модели.")
    while True:
        user_text = input("\nТы: ").strip()
        if user_text.lower() in {"выход", "exit", "quit"}:
            break
        turn = ("Пользователь: " + user_text + "\nQbety: ").encode("utf-8")
        budget = max(0, config.block_size - len(system_bytes) - len(turn))
        history_tail = history[-budget:] if budget else b""
        prompt = system_bytes + history_tail + turn
        if len(prompt) > config.block_size:
            # Preserve the latest user request when an unusually long message arrives.
            prompt = (system_bytes + turn[-max(0, config.block_size-len(system_bytes)):])[-config.block_size:]
        prompt = prompt[-config.block_size:]
        ids = torch.tensor([list(prompt)], dtype=torch.long, device=device)
        with torch.no_grad():
            output = model.generate(
                ids, max_new_tokens=args.tokens,
                temperature=args.temperature, top_k=40
            )
        generated = bytes(output[0].tolist()[ids.shape[1]:]).decode("utf-8", errors="replace")
        answer = generated.split("\nПользователь:")[0].strip()
        print("Qbety:", answer or "(пока не получилось сформировать ответ)")
        history += turn + answer.encode("utf-8") + b"\n"
        history = history[-max(0, config.block_size-len(system_bytes)):]


if __name__ == "__main__":
    main()
