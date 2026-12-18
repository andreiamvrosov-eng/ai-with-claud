#!/usr/bin/env python3
"""Сервер обученной модели. Нужен, чтобы подключить свою модель к чату offline-ai.

Модель отвечает по тому же OpenAI-совместимому API, что Ollama и LM Studio,
поэтому чат (offline-ai/server.py) работает с ней без изменений:

    .venv/bin/python serve_model.py                                  # http://127.0.0.1:8200/v1
    .venv/bin/python ../server.py --backend http://127.0.0.1:8200/v1 --model my-trained-model

Важно: модель учится продолжать текст в стиле ваших файлов из data/. Она не
отвечает на вопросы, как ChatGPT: получив сообщение, дописывает к нему текст.
"""

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # train.py лежит рядом и содержит описание модели GPT

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from train import GPT  # noqa: E402

MAX_BODY_BYTES = 5 * 1024 * 1024
DEFAULT_TEMPERATURE = 0.6  # совпадает с sample_temperature в train.py
DEFAULT_MAX_CHARS = 300
TOP_K = 10
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class Model:
    """Загруженная обученная модель: генерирует текст по одному символу."""

    def __init__(self, path, name):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.name = name
        self.chars = checkpoint["chars"]
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        cfg = checkpoint["config"]
        self.block = cfg["block_size"]
        self.net = GPT(**cfg)
        self.net.load_state_dict(checkpoint["model"])
        self.net.eval()
        self.lock = threading.Lock()  # модель отвечает на один запрос за раз

    def generate(self, prompt, max_chars, temperature):
        """Отдаёт символы по одному, чтобы ответ появлялся в чате по мере генерации."""
        ids = [self.stoi[ch] for ch in prompt if ch in self.stoi][-self.block:]
        if not ids:
            ids = [self.stoi.get("\n", 0)]
        idx = torch.tensor([ids], dtype=torch.long)
        for _ in range(max_chars):
            with torch.no_grad():
                logits, _ = self.net(idx[:, -self.block:])
            logits = logits[:, -1, :] / temperature
            top, _ = torch.topk(logits, min(TOP_K, logits.size(-1)))
            logits[logits < top[:, [-1]]] = float("-inf")
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            yield self.chars[next_id.item()]


def build_prompt(messages):
    """Склеивает сообщения чата в текст, который модель будет продолжать."""
    texts = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            text = m["content"].strip()
            if text:
                texts.append(text)
    return "\n".join(texts) + "\n"


def completion(model_name, text):
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:12],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "TrainedModel/1.0"
    model = None  # задаётся в main()

    # ----- ответы -----
    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _event(self, payload):
        line = "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
        self.wfile.write(line.encode("utf-8"))
        self.wfile.flush()

    # ----- маршруты -----
    def do_GET(self):
        if self.path.split("?", 1)[0] in ("/v1/models", "/models"):
            return self._json(200, {
                "object": "list",
                "data": [{"id": self.model.name, "object": "model", "owned_by": "local"}],
            })
        self._json(404, {"error": {"message": "Не найдено"}})

    def do_POST(self):
        if self.path.split("?", 1)[0] not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": {"message": "Не найдено"}})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BODY_BYTES:
            return self._json(400, {"error": {"message": "Пустой или слишком большой запрос"}})
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._json(400, {"error": {"message": "Некорректный JSON"}})
        if not isinstance(req, dict):
            return self._json(400, {"error": {"message": "Некорректный запрос"}})

        prompt = build_prompt(req.get("messages") or [])
        if prompt == "\n":
            return self._json(400, {"error": {"message": "Нет сообщений"}})

        temperature = req.get("temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            temperature = min(2.0, max(0.1, float(temperature)))
        else:
            temperature = DEFAULT_TEMPERATURE
        max_chars = req.get("max_tokens")
        if isinstance(max_chars, int) and not isinstance(max_chars, bool):
            max_chars = min(2000, max(1, max_chars))
        else:
            max_chars = DEFAULT_MAX_CHARS

        if req.get("stream"):
            self._stream(prompt, max_chars, temperature)
        else:
            with self.model.lock:
                text = "".join(self.model.generate(prompt, max_chars, temperature))
            self._json(200, completion(self.model.name, text))

    def _stream(self, prompt, max_chars, temperature):
        chat_id = "chatcmpl-" + uuid.uuid4().hex[:12]
        created = int(time.time())

        def chunk(delta, finish_reason=None):
            return {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model.name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            self._event(chunk({"role": "assistant", "content": ""}))
            with self.model.lock:
                for ch in self.model.generate(prompt, max_chars, temperature):
                    self._event(chunk({"content": ch}))
            self._event(chunk({}, "length"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # пользователь нажал «Стоп» или закрыл страницу
        except Exception as exc:  # сбой посреди ответа: сообщаем чату
            try:
                self._event({"error": {"message": f"Ошибка генерации: {exc}"}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass

    def log_message(self, fmt, *args):
        pass  # не засоряем консоль записями о каждом запросе


def main():
    parser = argparse.ArgumentParser(description="Сервер обученной модели для чата offline-ai.")
    parser.add_argument("--checkpoint", default=str(HERE / "checkpoints" / "model.pt"),
                        help="файл модели после обучения")
    parser.add_argument("--name", default="my-trained-model", help="имя модели в списке чата")
    parser.add_argument("--host", default="127.0.0.1", help="адрес (по умолчанию только этот компьютер)")
    parser.add_argument("--port", type=int, default=8200, help="порт API (по умолчанию 8200)")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not Path(args.checkpoint).exists():
        sys.exit(f"Нет файла модели: {args.checkpoint}. Сначала обучите модель (start-training).")
    if args.host not in LOOPBACK_HOSTS:
        print("ВНИМАНИЕ: модель доступна всем в вашей сети и без пароля.", file=sys.stderr, flush=True)

    Handler.model = Model(args.checkpoint, args.name)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Модель «{args.name}» готова: http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
