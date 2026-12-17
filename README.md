# Qbety — Be6aCompany

Qbety — экспериментальный русскоязычный ИИ для общения и написания текстов. Проект разрабатывается как собственная языковая модель с нуля, со случайной инициализацией весов, без подключения готовых Qwen, Llama или ChatGPT.

> **Статус:** архитектура 500M и код обучения опубликованы. Готовых обученных весов Qbety пока нет. Создание checkpoint лишь создаёт случайные параметры; для осмысленной речи нужны большой качественный корпус и длительное обучение.

## Идентичность Qbety

Системная инструкция находится в `system_prompt.txt`:

> Ты — Qbety, русскоязычный ИИ, созданный компанией Be6aCompany.

Она задаёт желаемый стиль генерации, но не обучает веса сама по себе.

## Qbety 500M

- Decoder-only Transformer.
- 40 блоков, 1024 скрытых канала, 16 голов внимания.
- Byte-level UTF-8 токенизация (256 значений).
- Контекст по умолчанию: 512 байт.
- Около 504,6 млн параметров.
- Случайная инициализация.

Byte-level токенизация позволяет кодировать русский язык без отдельного словаря токенов, но менее эффективна по длине контекста, чем BPE.

## Обучить на GPU в Google Colab\n\nОткрой [Qbety_500M_Training.ipynb](https://colab.research.google.com/github/Be6a/my-ai/blob/main/Qbety_500M_Training.ipynb). В Colab выбери Runtime → Change runtime type → GPU, подключи Google Drive и укажи большой UTF-8 корпус. Ноутбук сохраняет checkpoint в `MyDrive/Qbety/qbety_500m.pt`. Короткий прогон — только проверка, не полноценное обучение.\n\n## Получить проект

Нажми **Code → Download ZIP** или скачай [архив проекта](https://github.com/Be6a/my-ai/archive/refs/heads/main.zip).

## Windows 11 / Xeon

Открой PowerShell именно в папке распакованного проекта:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Создать стартовый checkpoint со случайными весами:

```powershell
.\.venv\Scripts\python.exe init_qbety_500m.py
```

Появится `checkpoints\qbety_500m.pt`. Это ещё не обученный собеседник.

## Обучение

Для короткой проверки конвейера (использует маленький `data_demo.txt`):

```powershell
.\.venv\Scripts\python.exe train_qbety_500m.py --data data_demo.txt --steps 1 --batch-size 1 --grad-accum 1 --block-size 32 --save-every 1 --allow-cpu
```

Это только тест кода. Для обучения подготовь `qbety_corpus.txt` в UTF-8 из собственных текстов, материалов общественного достояния или данных с лицензией, допускающей такое использование. Нужен большой разнообразный корпус — диалоги, объяснения, рассказы, статьи, технические тексты и примеры написания.

Длительное обучение 500M на CPU может быть чрезвычайно медленным. Xeon + 32 ГБ RAM — ограниченный вариант; GT 710 не обеспечивает подходящего CUDA-ускорения. FP32-веса занимают около 1,9 ГиБ, а обучение дополнительно требует градиенты, состояния AdamW и активации. Начинай с короткого теста и следи за RAM/температурой.

Продолжить обучение с checkpoint:

```powershell
.\.venv\Scripts\python.exe train_qbety_500m.py --data qbety_corpus.txt --steps 10 --batch-size 1 --grad-accum 1 --block-size 64 --save-every 1 --resume --allow-cpu
```

## Запуск чата

После реального обучения:

```powershell
.\.venv\Scripts\python.exe chat_qbety.py
```

Не ожидай осмысленных ответов от случайных весов или checkpoint, обученного лишь на крошечном демонстрационном тексте.

## Файлы

- `model_500m.py` — архитектура Qbety 500M.
- `init_qbety_500m.py` — создание случайных весов.
- `train_qbety_500m.py` — обучение с нуля.
- `chat_qbety.py` — терминальный чат.
- `system_prompt.txt` — идентичность и инструкции Qbety.
- `QBETY_README_RU.md` — подробная инструкция.
- `SETUP_QBETY.bat` — установка.
- `CREATE_QBETY_WEIGHTS.bat` — создание checkpoint.

## Безопасность

Не публикуй персональные данные и приватную переписку без разрешения. Используй только данные, разрешённые для обучения.
