"""Simple terminal chat for a trained MY AI 150M checkpoint."""
import argparse

import torch
from model_150m import GPTConfig, MYAI150M


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/my_ai_150m.pt")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    model = MYAI150M(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    print("MY AI 150M. Напиши 'выход' для завершения.")
    print("Качество диалога зависит от объёма и качества обучения.")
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
