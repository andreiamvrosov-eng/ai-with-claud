#!/usr/bin/env bash
# Одна кнопка: при первом запуске создаёт окружение .venv и ставит туда PyTorch, затем открывает страницу.
cd "$(dirname "$0")" || exit 1

fail() {
    echo "$1"
    read -r -p "Нажмите Enter, чтобы закрыть окно..." _
    exit 1
}

PY=python3
command -v python3 >/dev/null 2>&1 || PY=python

if [ ! -x .venv/bin/python ]; then
    echo "Первый запуск: создаю окружение .venv..."
    "$PY" -m venv .venv || fail "Не удалось создать окружение. Нужен Python 3.9+ с модулем venv (Debian/Ubuntu: sudo apt install python3-venv)."
fi

if ! .venv/bin/python -c "import torch" >/dev/null 2>&1; then
    echo "Устанавливаю PyTorch. Это может занять несколько минут..."
    .venv/bin/python -m pip install -r requirements-train.txt || fail "Не удалось установить PyTorch. См. README.md в этой папке."
fi

exec .venv/bin/python launcher.py
