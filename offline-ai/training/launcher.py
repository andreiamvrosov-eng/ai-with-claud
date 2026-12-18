#!/usr/bin/env python3
"""Кнопки обучения и чата с обученной моделью.

Открывает страницу в браузере:
  • «Запустить обучение» запускает train.py в отдельном процессе и показывает прогресс;
  • «Открыть чат» запускает сервер обученной модели (serve_model.py) и чат offline-ai
    (../server.py), чтобы поговорить с моделью в браузере.

Запуск: python3 launcher.py  (или двойной клик по start-training.bat / .command / .sh)
"""

import argparse
import collections
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE / "launcher.html"
TRAIN_SCRIPT = HERE / "train.py"
SERVE_SCRIPT = HERE / "serve_model.py"
CHAT_SERVER = HERE.parent / "server.py"  # чат offline-ai из папки выше
MODEL_NAME = "my-trained-model"          # имя модели в списке чата
MODEL_PORT = 8200                        # API обученной модели
CHAT_PORT = 8000                         # веб-интерфейс чата
CHAT_URL = f"http://127.0.0.1:{CHAT_PORT}/"
MODEL_URL = f"http://127.0.0.1:{MODEL_PORT}/v1/models"
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # localhost — без прокси

JOB = None   # обучение, создаётся в main()
CHAT = None  # чат с моделью, создаётся в main()


def port_busy(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def answers(url):
    try:
        with NO_PROXY.open(url, timeout=0.5) as resp:
            return resp.status == 200
    except Exception:
        return False


class TrainingJob:
    """Один запуск train.py: читает его вывод и отдаёт состояние странице."""

    def __init__(self, data_dir, out_dir):
        self.data_dir = data_dir
        self.out_dir = out_dir
        self.stop_file = out_dir / "STOP"
        self.lock = threading.Lock()
        self.proc = None
        self.gen = 0             # номер запуска: вывод уже остановленных процессов игнорируется
        self.state = "idle"      # idle | running | stopping | done | stopped | error
        self.progress = None
        self.sample = ""
        self.result = None
        self.message = ""
        self.log = collections.deque(maxlen=300)

    def _running(self):
        return self.proc is not None and self.proc.poll() is None

    def is_busy(self):
        with self.lock:
            return self._running()

    def start(self):
        with self.lock:
            if self._running():
                return "Обучение уже идёт."
            if not list(self.data_dir.glob("*.txt")):
                return f"В папке {self.data_dir} нет .txt файлов. Положите туда тексты для обучения."
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.stop_file.unlink(missing_ok=True)
            self.gen += 1
            self.state, self.progress, self.sample = "running", None, ""
            self.result, self.message = None, ""
            self.log.clear()
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            self.proc = subprocess.Popen(
                [sys.executable, str(TRAIN_SCRIPT),
                 "--data-dir", str(self.data_dir), "--out-dir", str(self.out_dir)],
                cwd=str(HERE), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            threading.Thread(target=self._read_output, args=(self.proc, self.gen), daemon=True).start()
        return None

    def stop(self):
        with self.lock:
            if not self._running():
                return "Обучение сейчас не идёт."
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.stop_file.touch()  # train.py видит этот файл на каждом шаге и сохраняет модель
            self.state = "stopping"
        return None

    def snapshot(self):
        with self.lock:
            return {
                "state": self.state,
                "progress": self.progress,
                "sample": self.sample,
                "result": self.result,
                "log": list(self.log),
                "message": self.message,
                "model_saved": (self.out_dir / "model.pt").exists(),
            }

    def shutdown(self):
        """Когда закрывают launcher: останавливаем обучение и ждём, пока модель сохранится."""
        with self.lock:
            running = self._running()
        if running:
            self.stop()
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def _read_output(self, proc, gen):
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            kind, _, payload = line.partition(" ")
            with self.lock:
                if gen != self.gen:
                    continue
                if kind in ("PROGRESS", "SAMPLE", "RESULT") and self._store(kind, payload):
                    continue
                self.log.append(line)
        code = proc.wait()
        with self.lock:
            if gen != self.gen:
                return
            if self.result is not None:
                self.state = self.result.get("status", "done")
            else:
                self.state = "error"
                self.message = f"Обучение остановилось с ошибкой (код {code}). Подробности — в журнале ниже."

    def _store(self, kind, payload):
        try:
            value = json.loads(payload)
        except ValueError:
            return False
        if kind == "PROGRESS":
            self.progress = value
        elif kind == "SAMPLE":
            self.sample = value
        else:
            self.result = value
        return True


class ChatService:
    """Чат с обученной моделью: два процесса — сервер модели и веб-интерфейс чата."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.lock = threading.Lock()
        self.procs = []
        self.logs = []

    def _model_file(self):
        return self.out_dir / "model.pt"

    def start(self):
        with self.lock:
            if self.procs and all(p.poll() is None for p in self.procs):
                return "Чат уже запущен."
        self.stop()  # убираем остатки упавшего запуска
        if not self._model_file().exists():
            return "Сначала обучите модель: после обучения чат можно будет открыть."
        for port in (MODEL_PORT, CHAT_PORT):
            if port_busy(port):
                return f"Порт {port} занят другой программой. Закройте её и попробуйте снова."
        self.out_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        with self.lock:
            self.logs = [open(self.out_dir / "chat-model.log", "w", encoding="utf-8"),
                         open(self.out_dir / "chat-server.log", "w", encoding="utf-8")]
            self.procs = [
                subprocess.Popen(
                    [sys.executable, str(SERVE_SCRIPT), "--checkpoint", str(self._model_file()),
                     "--name", MODEL_NAME, "--port", str(MODEL_PORT)],
                    cwd=str(HERE), env=env, stdout=self.logs[0], stderr=subprocess.STDOUT),
                subprocess.Popen(
                    [sys.executable, str(CHAT_SERVER), "--port", str(CHAT_PORT),
                     "--backend", f"http://127.0.0.1:{MODEL_PORT}/v1", "--model", MODEL_NAME],
                    cwd=str(CHAT_SERVER.parent), env=env, stdout=self.logs[1], stderr=subprocess.STDOUT),
            ]
        return None

    def stop(self):
        with self.lock:
            procs, logs = self.procs, self.logs
            self.procs, self.logs = [], []
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        for log in logs:
            log.close()
        return None

    def status(self):
        with self.lock:
            procs = list(self.procs)
        base = {"url": CHAT_URL, "model_ready": self._model_file().exists()}
        if not procs:
            return dict(base, state="off")
        if any(p.poll() is not None for p in procs):
            return dict(base, state="error",
                        error="Чат остановился. Подробности в файлах chat-model.log и chat-server.log в папке checkpoints.")
        if answers(MODEL_URL) and answers(CHAT_URL + "api/models"):
            return dict(base, state="on")
        return dict(base, state="starting")

    def shutdown(self):
        self.stop()


class Handler(BaseHTTPRequestHandler):
    server_version = "TrainingLauncher/1.0"

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/status":
            status = JOB.snapshot()
            status["torch"] = importlib.util.find_spec("torch") is not None
            status["files"] = [
                {"name": p.name, "kb": round(p.stat().st_size / 1024, 1)}
                for p in sorted(JOB.data_dir.glob("*.txt"))
            ]
            status["chat"] = CHAT.status()
            self._json(200, status)
        else:
            self._send(404, b"Not found", "text/plain; charset=utf-8")

    def do_POST(self):
        # Страницу открывает только этот компьютер: запросы с чужих сайтов не принимаем.
        origin = self.headers.get("Origin", "")
        if origin and not origin.startswith(("http://127.0.0.1:", "http://localhost:")):
            return self._json(403, {"ok": False, "error": "Запрос с другого сайта отклонён."})
        if self.path == "/api/start":
            error = JOB.start()
        elif self.path == "/api/stop":
            error = JOB.stop()
        elif self.path == "/api/chat/start":
            error = "Дождитесь конца обучения: модель ещё пишется." if JOB.is_busy() else CHAT.start()
        elif self.path == "/api/chat/stop":
            error = CHAT.stop()
        else:
            return self._send(404, b"Not found", "text/plain; charset=utf-8")
        self._json(200, {"ok": error is None, "error": error})

    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def log_message(self, fmt, *args):
        pass  # не засоряем консоль записями о каждом запросе статуса


def main():
    global JOB, CHAT
    parser = argparse.ArgumentParser(description="Кнопки обучения модели и чата с ней.")
    parser.add_argument("--port", type=int, default=8100, help="порт страницы (по умолчанию 8100)")
    parser.add_argument("--data-dir", default=str(HERE / "data"), help="папка с .txt файлами")
    parser.add_argument("--out-dir", default=str(HERE / "checkpoints"), help="папка для результатов")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер автоматически")
    args = parser.parse_args()

    JOB = TrainingJob(Path(args.data_dir), Path(args.out_dir))
    CHAT = ChatService(Path(args.out_dir))
    # При kill (SIGTERM) тоже выходим через finally: обучение сохранит модель,
    # а чат остановится и освободит порты 8000 и 8200.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        sys.exit(f"Не удалось открыть порт {args.port}: он занят. Укажите другой, например --port 8200.")

    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Страница обучения: {url}", flush=True)
    print("Не закрывайте это окно, пока идёт обучение или чат.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nЗакрываю. Если обучение шло, модель сохранится перед выходом.", flush=True)
    finally:
        JOB.shutdown()
        CHAT.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
