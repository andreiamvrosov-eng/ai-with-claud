#!/usr/bin/env python3
"""Офлайн-ИИ: локальный чат-ассистент без интернета.

server.py — мост между браузером и языковой моделью на вашем компьютере:
  • отдаёт веб-интерфейс из папки static/;
  • пересылает сообщения серверу модели по OpenAI-совместимому API
    (Ollama, LM Studio, llama.cpp и др.) и отдаёт ответ потоком.

Сеть: по умолчанию сервер слушает только этот компьютер (127.0.0.1),
интерфейс ничего не загружает из интернета, а запросы уходят только на
адрес модели из --backend.

Нужен Python 3.9+. Сторонние библиотеки не нужны.

Примеры:
    python3 server.py --model qwen2.5:7b
    python3 server.py --backend http://127.0.0.1:1234/v1 --model my-model   # LM Studio
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

DEFAULT_BACKEND = "http://127.0.0.1:11434/v1"  # Ollama
DEFAULT_SYSTEM = (
    "Ты — полезный и точный ИИ-ассистент. Отвечай на языке пользователя. "
    "Если не уверен в ответе, так и скажи и не выдумывай факты. "
    "Код оформляй в блоках с указанием языка."
)
MAX_BODY_BYTES = 5 * 1024 * 1024
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}

# Запросы к модели идут напрямую, в обход системных прокси (даже если они заданы).
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Handler(BaseHTTPRequestHandler):
    server_version = "OfflineAI/1.0"
    backend = DEFAULT_BACKEND  # задаётся в main()
    default_model = ""

    # ----- ответы -----
    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _static(self, rel):
        root = STATIC_DIR.resolve()
        path = (root / rel).resolve()
        if root not in path.parents or not path.is_file():
            return self._json(404, {"error": "Не найдено"})
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", CONTENT_TYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    # ----- маршруты -----
    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route == "/":
            self._static("index.html")
        elif route.startswith("/static/"):
            self._static(route[len("/static/"):])
        elif route == "/api/models":
            self._models()
        else:
            self._json(404, {"error": "Не найдено"})

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/chat":
            return self._json(404, {"error": "Не найдено"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return self._json(400, {"error": "Пустой запрос"})
        if length > MAX_BODY_BYTES:
            return self._json(413, {"error": "Слишком большой запрос"})
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._json(400, {"error": "Некорректный JSON"})
        if not isinstance(req, dict):
            return self._json(400, {"error": "Некорректный запрос"})

        model = req.get("model") or self.default_model
        if not model:
            return self._json(400, {"error": "Не выбрана модель"})

        messages = [
            {"role": m["role"], "content": m["content"]}
            for m in req.get("messages") or []
            if isinstance(m, dict)
            and m.get("role") in ("user", "assistant")
            and isinstance(m.get("content"), str)
        ]
        if not messages:
            return self._json(400, {"error": "Нет сообщений"})

        system = req.get("system")
        if not isinstance(system, str) or not system.strip():
            system = DEFAULT_SYSTEM
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system.strip()}] + messages,
            "stream": True,
        }
        temperature = req.get("temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            payload["temperature"] = min(2.0, max(0.0, float(temperature)))
        self._stream(model, payload)

    # ----- обращения к модели -----
    def _models(self):
        try:
            with _opener.open(self.backend.rstrip("/") + "/models", timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError) as exc:  # URLError и HTTPError — наследники OSError
            return self._json(503, {
                "models": [],
                "error": f"Нет связи с сервером модели ({self.backend}). "
                         f"Запущены ли Ollama или LM Studio? ({exc})",
            })
        items = data.get("data", []) if isinstance(data, dict) else []
        names = sorted({m["id"] for m in items if isinstance(m, dict) and m.get("id")})
        self._json(200, {"models": names, "default": self.default_model})

    def _stream(self, model, payload):
        request = urllib.request.Request(
            self.backend.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        try:
            upstream = _opener.open(request, timeout=300)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            hint = ""
            if exc.code == 404:
                hint = f" Модель «{model}» не найдена. Для Ollama выполните: ollama pull {model}."
            return self._json(502, {"error": f"Сервер модели ответил ошибкой {exc.code}.{hint} {detail}".strip()})
        except OSError as exc:
            return self._json(503, {"error": f"Нет связи с сервером модели ({self.backend}): {exc}"})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            with upstream:
                for line in upstream:  # построчно, сразу пересылаем браузеру
                    self.wfile.write(line)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # пользователь нажал «Стоп» или закрыл страницу
        except Exception as exc:  # сбой посреди ответа: сообщаем браузеру
            event = {"error": {"message": f"Ошибка во время ответа модели: {exc}"}}
            try:
                self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Офлайн-ИИ: чат с локальной языковой моделью")
    parser.add_argument("--host", default="127.0.0.1",
                        help="адрес входа (по умолчанию только этот компьютер)")
    parser.add_argument("--port", type=int, default=8000, help="порт веб-интерфейса")
    parser.add_argument("--backend", default=DEFAULT_BACKEND,
                        help="адрес OpenAI-совместимого API модели (по умолчанию Ollama)")
    parser.add_argument("--model", default="", help="модель по умолчанию, например qwen2.5:7b")
    args = parser.parse_args()

    Handler.backend = args.backend
    Handler.default_model = args.model

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Офлайн-ИИ запущен: http://{args.host}:{args.port}")
    print(f"Сервер модели:     {args.backend}")
    if args.host not in LOOPBACK_HOSTS:
        print("ВНИМАНИЕ: сервер доступен всем в вашей сети и без пароля. "
              "Используйте только в доверенной сети.", file=sys.stderr)
    print("Остановить: Ctrl+C")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
