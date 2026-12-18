#!/usr/bin/env python3
"""Кнопка «Запустить обучение».

Открывает страницу в браузере. Кнопка на странице запускает train.py
в отдельном процессе, а страница показывает прогресс, журнал и пример текста.

Запуск: python3 launcher.py  (или двойной клик по start-training.bat / .command / .sh)
"""

import argparse
import collections
import importlib.util
import json
import os
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE / "launcher.html"
TRAIN_SCRIPT = HERE / "train.py"
JOB = None  # создаётся в main()


class TrainingJob:
    """Один запуск train.py: читает его вывод и отдаёт состояние странице."""

    def __init__(self, data_dir, out_dir):
        self.data_dir = data_dir
        self.out_dir = out_dir
        self.stop_file = out_dir / "STOP"
        self.lock = threading.Lock()
        self.proc = None
        self.gen = 0             # номер запуска: вывод уже остановленных процессов игнорируется
        self.state = "idle"     # idle | running | stopping | done | stopped | error
        self.progress = None
        self.sample = ""
        self.result = None
        self.message = ""
        self.log = collections.deque(maxlen=300)

    def _running(self):
        return self.proc is not None and self.proc.poll() is None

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
    global JOB
    parser = argparse.ArgumentParser(description="Кнопка запуска обучения модели.")
    parser.add_argument("--port", type=int, default=8100, help="порт страницы (по умолчанию 8100)")
    parser.add_argument("--data-dir", default=str(HERE / "data"), help="папка с .txt файлами")
    parser.add_argument("--out-dir", default=str(HERE / "checkpoints"), help="папка для результатов")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер автоматически")
    args = parser.parse_args()

    JOB = TrainingJob(Path(args.data_dir), Path(args.out_dir))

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
    print("Не закрывайте это окно, пока идёт обучение. Остановить можно кнопкой на странице.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nЗакрываю. Если обучение шло, модель сохранится перед выходом.", flush=True)
    finally:
        JOB.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
