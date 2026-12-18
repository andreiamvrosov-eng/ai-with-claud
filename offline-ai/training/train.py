#!/usr/bin/env python3
"""Обучение маленькой языковой модели с нуля на текстах из папки data/.

Модель учится предсказывать следующий символ (GPT-подобный трансформер на PyTorch).
Лучшая по качеству на отложенном тексте модель сохраняется в checkpoints/model.pt,
в конце печатается пример текста.

Обычно запускается кнопкой (launcher.py), но работает и из терминала:
    python3 train.py
Остановить обучение во время работы можно, создав файл checkpoints/STOP
(кнопка «Остановить» на странице делает именно это).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    sys.exit("PyTorch не установлен. Выполните: python -m pip install -r requirements-train.txt")

HERE = Path(__file__).resolve().parent

# Настройки по умолчанию. Любое значение можно переопределить в файле config.json рядом с этим скриптом.
DEFAULTS = {
    "steps": 1200,         # сколько шагов обучения
    "batch_size": 32,      # сколько фрагментов текста в одном шаге
    "block_size": 128,     # длина контекста: сколько символов модель видит сразу
    "n_layer": 4,          # число слоёв трансформера
    "n_head": 4,           # число голов внимания
    "n_embd": 128,         # размер векторов внутри модели
    "dropout": 0.2,        # защита от запоминания текста наизусть
    "lr": 2e-3,            # скорость обучения
    "eval_interval": 50,   # как часто проверять модель на отложенном тексте
    "eval_iters": 10,      # сколько батчей берём для каждой проверки
    "patience": 6,         # сколько проверок подряд без улучшения до остановки (0 — не останавливать)
    "sample_chars": 300,   # длина примера текста в конце обучения
    "sample_temperature": 0.6,  # ниже — примера выходит связнее, выше — разнообразнее
    "sample_top_k": 10,         # выбирать только из самых вероятных символов
    "seed": 1337,
}

MIN_CHARS = 2000  # меньше текста не учим: модель просто запомнит его


def emit(text):
    print(text, flush=True)


def num(value):
    """Число для JSON: NaN и бесконечность превращаем в null, иначе страница не разберёт ответ."""
    return round(value, 4) if math.isfinite(value) else None


def read_text(path):
    raw = path.read_bytes()
    # Сначала UTF-8 (с BOM или без), затем Windows-1251: так читаются старые русские файлы.
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="ignore")


def load_corpus(data_dir):
    texts = []
    for path in sorted(data_dir.glob("*.txt")):
        text = read_text(path).replace("\r\n", "\n").strip()
        if text:
            texts.append(text)
    return "\n\n".join(texts)


class CausalSelfAttention(nn.Module):
    """Внимание, которое видит только предыдущие символы (не будущие)."""

    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.n_head = n_head
        self.dropout_p = dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        head = C // self.n_head
        q = q.view(B, T, self.n_head, head).transpose(1, 2)
        k = k.view(B, T, self.n_head, head).transpose(1, 2)
        v = v.view(B, T, self.n_head, head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout_p if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, dropout):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # общие веса входа и выхода экономят память
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        x = self.blocks(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def lr_at(step, base_lr, total_steps, warmup=100):
    """Сначала плавный разгон, потом плавное снижение скорости обучения до 10%."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return base_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def get_batch(data, batch_size, block, device):
    starts = torch.randint(len(data) - block - 1, (batch_size,)).tolist()
    x = torch.stack([data[i:i + block] for i in starts])
    y = torch.stack([data[i + 1:i + 1 + block] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, val_data, cfg, block, device):
    model.eval()
    total = 0.0
    for _ in range(cfg["eval_iters"]):
        x, y = get_batch(val_data, cfg["batch_size"], block, device)
        _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / cfg["eval_iters"]


@torch.no_grad()
def make_sample(model, chars, n_chars, block, device, temperature=0.8, top_k=40):
    model.eval()
    start = chars.index("\n") if "\n" in chars else 0
    idx = torch.tensor([[start]], dtype=torch.long, device=device)
    for _ in range(n_chars):
        logits, _ = model(idx[:, -block:])
        logits = logits[:, -1, :] / temperature
        top, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < top[:, [-1]]] = float("-inf")
        next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    text = "".join(chars[i] for i in idx[0].tolist())
    return text[1:]  # первый символ служебный (старт), его не показываем


def save_checkpoint(path, state, model_cfg, chars, step, val_loss):
    torch.save({
        "model": state,
        "config": model_cfg,
        "chars": "".join(chars),
        "step": step,
        "val_loss": val_loss,
    }, path)


def train(cfg, data_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = out_dir / "STOP"
    torch.manual_seed(cfg["seed"])

    text = load_corpus(data_dir)
    if len(text) < MIN_CHARS:
        raise SystemExit(
            f"В папке {data_dir} мало текста: {len(text)} символов, нужно не меньше {MIN_CHARS}. "
            "Положите туда .txt файлы с текстом.")

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    block = min(cfg["block_size"], len(val_data) - 2)

    model_cfg = {
        "vocab_size": len(chars),
        "block_size": block,
        "n_layer": cfg["n_layer"],
        "n_head": cfg["n_head"],
        "n_embd": cfg["n_embd"],
        "dropout": cfg["dropout"],
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPT(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    emit(f"Данные: {len(text)} символов, алфавит {len(chars)} знаков")
    emit(f"Модель: {n_params / 1e6:.2f} млн параметров, устройство: {device}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(0.9, 0.95))

    best_val, best_step, best_state = float("inf"), 0, None
    recent_losses = []
    evals_without_gain = 0
    started = time.time()
    stopped = False
    early_stopped = False
    step = 0

    for step in range(cfg["steps"]):
        if stop_file.exists():
            stopped = True
            emit("Остановка по запросу.")
            break
        lr = lr_at(step, cfg["lr"], cfg["steps"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, cfg["batch_size"], block, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        recent_losses.append(loss.item())

        if step % cfg["eval_interval"] == 0 or step == cfg["steps"] - 1:
            val_loss = estimate_loss(model, val_data, cfg, block, device)
            train_loss = sum(recent_losses) / len(recent_losses)
            recent_losses.clear()
            if val_loss < best_val:
                best_val, best_step = val_loss, step
                evals_without_gain = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_checkpoint(out_dir / "model.pt", best_state, model_cfg, chars, step, val_loss)
            else:
                evals_without_gain += 1
            emit("PROGRESS " + json.dumps({
                "step": step + 1,
                "steps": cfg["steps"],
                "train_loss": num(train_loss),
                "val_loss": num(val_loss),
                "best_val": num(best_val),
                "elapsed": round(time.time() - started, 1),
            }))
            emit(f"шаг {step + 1}/{cfg['steps']}: потери {train_loss:.3f}, "
                 f"на проверке {val_loss:.3f}, лучшая {best_val:.3f}")
            if cfg["patience"] and evals_without_gain >= cfg["patience"]:
                early_stopped = True
                emit("Проверка перестала улучшаться: модель начала запоминать текст вместо обобщения. "
                     "Обучение завершено раньше срока, лучшая модель сохранена.")
                break

    final_val = estimate_loss(model, val_data, cfg, block, device)
    if final_val < best_val:
        best_val, best_step = final_val, step
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        save_checkpoint(out_dir / "model.pt", best_state, model_cfg, chars, step, final_val)
    if best_state is None:
        raise SystemExit("Потери стали не числами (NaN). Уменьшите lr в config.json и запустите снова.")

    model.load_state_dict(best_state)
    sample = make_sample(model, chars, cfg["sample_chars"], block, device,
                         temperature=cfg["sample_temperature"], top_k=cfg["sample_top_k"])
    (out_dir / "sample.txt").write_text(sample, encoding="utf-8")
    emit("SAMPLE " + json.dumps(sample, ensure_ascii=False))
    emit(f"Готово. Лучшая модель: шаг {best_step + 1}, потери на проверке {best_val:.3f}. "
         f"Файл: {out_dir / 'model.pt'}")
    emit("RESULT " + json.dumps({
        "status": "stopped" if stopped else "done",
        "steps_done": step if stopped else (step + 1 if early_stopped else cfg["steps"]),
        "best_step": best_step + 1,
        "best_val": num(best_val),
        "early_stopped": early_stopped,
        "elapsed": round(time.time() - started, 1),
    }))
    stop_file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Обучить модель на текстах из папки data/.")
    parser.add_argument("--data-dir", default=str(HERE / "data"), help="папка с .txt файлами")
    parser.add_argument("--out-dir", default=str(HERE / "checkpoints"), help="куда сохранить модель")
    parser.add_argument("--steps", type=int, help="число шагов (важнее config.json)")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = dict(DEFAULTS)
    config_file = HERE / "config.json"
    if config_file.exists():
        cfg.update(json.loads(config_file.read_text(encoding="utf-8")))
    if args.steps is not None:
        cfg["steps"] = args.steps
    if cfg["n_embd"] % cfg["n_head"] != 0:
        sys.exit("n_embd должно делиться на n_head, например 128 и 4.")

    train(cfg, Path(args.data_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
