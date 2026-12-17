"""Simple terminal chat for a trained MY AI 150M checkpoint."""
import argparse
from pathlib import Path
import sys

import torch
from model_150m import GPTConfig, MYAI150M


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/my_ai_150m.pt")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        print("\nОШИБКА: файл весов модели не найден.")
        print(f"Искали здесь: {model_path.resolve()}")
        print("\nСначала нужно провести хотя бы один запуск обучения.")
        print("Проверь, что в папке проекта есть data.txt (UTF-8), затем")
        print("открой PowerShell в папке проекта и выполни:")
        print()
        print(r".venv\Scripts\python.exe train_150m.py --data data.txt --out checkpoints\my_ai_150m.pt --steps 10 --batch-size 1 --grad-accum 1 --block-size 128 --eval-every 1 --eval-iters 1 --allow-cpu")
        print()
        print("Внимание: это короткий технический запуск, не полноценное обучение.")
        print("На Xeon модель 150M может обучаться очень медленно и требовать много RAM.")
        print("Не используй крошечный demo-файл для ожидания умного собеседника.")
        sys.exit(2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        config = GPTConfig(**checkpoint["config"])
        model = MYAI150M(config).to(device)
        model.load_state_dict(checkpoint["model"])
    except Exception as exc:
        print(f"Не удалось загрузить checkpoint: {exc}")
        print("Проверь, что файл создан скриптом train_150m.py из этого репозитория.")
        sys.exit(3)

    model.eval()
    print("MY AI 150M. Напиши 'выход' для завершения.")
    print("Это byte-level экспериментальная модель; качество зависит от обучения.")
    while True:
        user_text = input("Ты: ").strip()
        if user_text.lower() in {"выход", "exit", "quit"}:
            break
        prompt = ("\nПользователь: " + user_text + "\nMY AI: ").encode("utf-8")
        idx = torch.tensor([list(prompt)], dtype=torch.long, device=device)
        with torch.no_grad():
            output = model.generate(
                idx,
                max_new_tokens=args.tokens,
                temperature=args.temperature,
                top_k=40,
            )
        generated = bytes(output[0].tolist()[len(prompt):]).decode(
            "utf-8", errors="replace"
        )
        generated = generated.split("\nПользователь:")[0].strip()
        print("MY AI:", generated or "(пока не смогла сформировать ответ)")


if __name__ == "__main__":
    main()
