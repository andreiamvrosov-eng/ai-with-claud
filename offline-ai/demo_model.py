#!/usr/bin/env python3
"""Демо-режим: имитация модели с тем же API, что у Ollama и LM Studio.

Нужен, чтобы посмотреть интерфейс и проверить программу до установки модели.

    python3 demo_model.py                     # слушает http://127.0.0.1:1234
    python3 server.py --backend http://127.0.0.1:1234/v1 --model demo
"""

import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 1234
MODEL_ID = "demo"


def make_reply(user_text: str) -> str:
    quoted = " ".join(user_text.split())[:200]
    thinking = "<think>Сначала разберу вопрос по шагам.</think>" if quoted.lower().startswith("/think") else ""
    return (
        thinking
        + "Это **демо-ответ**: настоящая модель не подключена, поэтому показываю, как работает интерфейс.\n\n"
        + f"Вы написали: {quoted}\n\n"
        + "Пример кода:\n\n"
        + "```python\n"
        + 'def hello(name: str) -> str:\n    return f"Привет, {name}!"\n'
        + "```\n\n"
        + "- ответы приходят потоком, по частям\n"
        + "- история чатов хранится в браузере\n"
        + "- для работы интернет не нужен\n"
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # без лишнего шума в консоли

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _event(self, obj):
        line = "data: " + json.dumps({"model": MODEL_ID, "object": "chat.completion.chunk", **obj},
                                     ensure_ascii=False) + "\n\n"
        self.wfile.write(line.encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "demo"}]})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._json(404, {"error": {"message": "not found"}})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            body = {}
        user_text = next(
            (m.get("content", "") for m in reversed(body.get("messages", [])) if m.get("role") == "user"),
            "",
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            for token in re.findall(r"\S+\s*|\s", make_reply(user_text)):
                self._event({"choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}]})
                time.sleep(0.03)  # имитация скорости генерации
            self._event({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # пользователь нажал «Стоп»


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Демо-модель: http://127.0.0.1:{PORT}/v1 (модель «{MODEL_ID}»). Остановить: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
