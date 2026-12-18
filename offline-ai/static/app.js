/* Офлайн-ИИ: интерфейс чата. Без внешних библиотек и без обращений к интернету. */
(() => {
  "use strict";

  const STORAGE_KEY = "offline-ai:v1";
  const DEFAULT_SYSTEM =
    "Ты — полезный и точный ИИ-ассистент. Отвечай на языке пользователя. " +
    "Если не уверен в ответе, так и скажи и не выдумывай факты. " +
    "Код оформляй в блоках с указанием языка.";
  const NO_MODEL = "Модель не выбрана. Проверьте, что Ollama или LM Studio запущены, и нажмите «Проверить снова».";
  const SUGGESTIONS = [
    "Объясни простыми словами, как работает квантовый компьютер",
    "Напиши функцию на Python, которая проверяет, является ли строка палиндромом",
    "Составь план изучения английского на 3 месяца по 30 минут в день",
  ];
  const DOTS = '<span class="dots"><i></i><i></i><i></i></span>';

  const $ = (id) => document.getElementById(id);
  const els = {
    newChat: $("newChat"),
    toggleSidebar: $("toggleSidebar"),
    exportBtn: $("exportBtn"),
    settingsBtn: $("settingsBtn"),
    chatList: $("chatList"),
    messages: $("messages"),
    composer: $("composer"),
    input: $("input"),
    sendBtn: $("sendBtn"),
    stopBtn: $("stopBtn"),
    model: $("modelSelect"),
    status: $("status"),
    banner: $("banner"),
    settings: $("settings"),
    system: $("systemPrompt"),
    temp: $("temperature"),
    tempVal: $("tempVal"),
  };

  // ---------- состояние: хранится только в этом браузере ----------
  const state = loadState();
  let streaming = null; // { controller, chatId }, пока модель отвечает

  function loadState() {
    const base = { chats: [], currentId: null, model: "", system: DEFAULT_SYSTEM, temperature: 0.7 };
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
      if (saved && Array.isArray(saved.chats)) return { ...base, ...saved };
    } catch (_) {
      // повреждённые данные: начинаем с чистого листа
    }
    return base;
  }

  function save() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (_) {
      showBanner("Не удалось сохранить чаты в браузере (возможно, закончилось место). Экспортируйте важные диалоги.");
    }
  }

  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  const currentChat = () => state.chats.find((c) => c.id === state.currentId) || null;
  const sortedChats = () => [...state.chats].sort((a, b) => b.updatedAt - a.updatedAt);

  // ---------- чаты ----------
  function newChat() {
    const chat = { id: uid(), title: "Новый чат", messages: [], updatedAt: Date.now() };
    state.chats.push(chat);
    state.currentId = chat.id;
    save();
    renderAll();
    return chat;
  }

  function startNewChat() {
    const cur = currentChat();
    if (cur && cur.messages.length === 0) {
      els.input.focus();
    } else {
      newChat();
    }
    closeSidebar();
  }

  function selectChat(id) {
    state.currentId = id;
    save();
    renderAll();
    closeSidebar();
  }

  function deleteChat(id) {
    const chat = state.chats.find((c) => c.id === id);
    if (!chat || !confirm(`Удалить чат «${chat.title}»?`)) return;
    if (streaming && streaming.chatId === id) stopStreaming();
    state.chats = state.chats.filter((c) => c.id !== id);
    if (state.currentId === id) state.currentId = sortedChats()[0]?.id ?? null;
    save();
    renderAll();
  }

  // ---------- отправка сообщения и потоковый ответ ----------
  async function send(text) {
    const content = text.trim();
    if (!content || streaming) return;
    if (!state.model) {
      showBanner(NO_MODEL, true);
      return;
    }
    const chat = currentChat() || newChat();
    if (chat.title === "Новый чат") chat.title = content.replace(/\s+/g, " ").slice(0, 60);
    chat.messages.push({ role: "user", content });
    save();
    await runAssistant(chat);
  }

  async function regenerate() {
    const chat = currentChat();
    if (!chat || streaming) return;
    while (chat.messages.length && chat.messages[chat.messages.length - 1].role === "assistant") {
      chat.messages.pop();
    }
    if (chat.messages.length) await runAssistant(chat);
  }

  async function runAssistant(chat) {
    const history = chat.messages
      .filter((m) => m.role === "user" || m.content)
      .map(({ role, content }) => ({ role, content }));
    const reply = { role: "assistant", content: "" };
    chat.messages.push(reply);
    const idx = chat.messages.length - 1;

    const controller = new AbortController();
    streaming = { controller, chatId: chat.id };
    renderAll();
    const body = lastBody();

    let text = "";
    let failure = "";
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: state.model,
          system: state.system,
          temperature: state.temperature,
          messages: history,
        }),
        signal: controller.signal,
      });
      if (!resp.ok) throw new Error(await readError(resp));
      await readStream(resp.body, (delta) => {
        text += delta;
        reply.content = text;
        if (body && body.isConnected) {
          body.innerHTML = renderMarkdown(text);
          scrollToBottom();
        }
      });
    } catch (err) {
      if (err.name === "AbortError") reply.stopped = true;
      else failure = err.message || String(err);
    } finally {
      streaming = null;
      reply.content = text;
      if (failure) reply.error = failure;
      if (!text && !failure) chat.messages.splice(idx, 1); // остановили до первого слова
      chat.updatedAt = Date.now();
      save();
      renderAll();
      if (failure) loadModels(); // проверяем, жива ли модель, и обновляем индикатор
    }
  }

  function lastBody() {
    const bodies = els.messages.querySelectorAll(".msg.assistant .md");
    return bodies[bodies.length - 1] || null;
  }

  function stopStreaming() {
    if (streaming) streaming.controller.abort();
  }

  async function readError(resp) {
    try {
      const data = await resp.json();
      if (typeof data.error === "string") return data.error;
      return data.error?.message || `Ошибка ${resp.status}`;
    } catch (_) {
      return `Ошибка ${resp.status}`;
    }
  }

  // Читает поток SSE (формат OpenAI) и передаёт каждый кусок текста в onDelta.
  async function readStream(stream, onDelta) {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) !== -1) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") return;
        let event;
        try {
          event = JSON.parse(data);
        } catch (_) {
          continue;
        }
        if (!event || typeof event !== "object") continue;
        if (event.error) throw new Error(event.error.message || String(event.error));
        const delta = event.choices?.[0]?.delta?.content;
        if (delta) onDelta(delta);
      }
    }
  }

  // ---------- модели и статус ----------
  async function loadModels() {
    setStatus("checking");
    try {
      const resp = await fetch("/api/models", { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `Ошибка ${resp.status}`);
      const models = data.models || [];
      if (models.length === 0) {
        throw new Error("Модели не установлены. Например, выполните: ollama pull qwen2.5:7b");
      }
      els.model.replaceChildren(...models.map((name) => new Option(name, name)));
      if (!models.includes(state.model)) {
        state.model = models.includes(data.default) ? data.default : models[0];
      }
      els.model.value = state.model;
      save();
      setStatus("ok");
      hideBanner();
    } catch (err) {
      els.model.replaceChildren(new Option("нет модели", ""));
      setStatus("off");
      showBanner(err.message, true);
    }
  }

  function setStatus(kind) {
    els.status.className = `status ${kind}`;
    els.status.title = { ok: "Модель доступна", off: "Модель недоступна", checking: "Проверка…" }[kind];
  }

  function showBanner(message, withRetry = false) {
    els.banner.replaceChildren();
    const text = document.createElement("span");
    text.textContent = message;
    els.banner.appendChild(text);
    if (withRetry) {
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "btn small";
      retry.textContent = "Проверить снова";
      retry.addEventListener("click", () => loadModels());
      els.banner.appendChild(retry);
    }
    els.banner.hidden = false;
  }

  function hideBanner() {
    els.banner.hidden = true;
  }

  // ---------- отрисовка ----------
  function renderAll() {
    renderSidebar();
    renderMessages();
    renderComposer();
  }

  function renderComposer() {
    const busy = Boolean(streaming);
    els.sendBtn.hidden = busy;
    els.stopBtn.hidden = !busy;
    els.exportBtn.disabled = !currentChat();
  }

  function renderSidebar() {
    els.chatList.replaceChildren();
    for (const chat of sortedChats()) {
      const item = document.createElement("div");
      item.className = "chat-item" + (chat.id === state.currentId ? " active" : "");
      item.dataset.id = chat.id;
      const title = document.createElement("span");
      title.className = "chat-title";
      title.textContent = chat.title;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "chat-del";
      del.title = "Удалить чат";
      del.textContent = "×";
      item.append(title, del);
      els.chatList.appendChild(item);
    }
  }

  function renderMessages() {
    const chat = currentChat();
    els.messages.replaceChildren();
    if (!chat || chat.messages.length === 0) {
      els.messages.appendChild(buildEmptyState());
      return;
    }
    const last = chat.messages.length - 1;
    const busyHere = streaming !== null && streaming.chatId === chat.id;
    chat.messages.forEach((msg, i) => {
      const isLast = i === last && msg.role === "assistant";
      els.messages.appendChild(
        buildMessage(msg, i, { live: busyHere && isLast, canRegenerate: !streaming && isLast })
      );
    });
    scrollToBottom(true);
  }

  function buildEmptyState() {
    const wrap = document.createElement("div");
    wrap.className = "empty";
    wrap.innerHTML =
      "<h1>Чем могу помочь?</h1>" +
      "<p>Ассистент работает на вашем компьютере: интернет не нужен. Чаты хранятся только в этом браузере.</p>";
    const row = document.createElement("div");
    row.className = "suggestions";
    for (const prompt of SUGGESTIONS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "suggest";
      btn.dataset.prompt = prompt;
      btn.textContent = prompt;
      row.appendChild(btn);
    }
    wrap.appendChild(row);
    return wrap;
  }

  function buildMessage(msg, idx, { live, canRegenerate }) {
    const wrap = document.createElement("div");
    wrap.className = `msg ${msg.role}`;
    wrap.dataset.idx = String(idx);
    const bubble = document.createElement("div");
    bubble.className = "bubble";

    if (msg.role === "user") {
      bubble.textContent = msg.content;
    } else {
      const body = document.createElement("div");
      body.className = "md";
      if (msg.content) {
        body.innerHTML = renderMarkdown(msg.content);
      } else if (live) {
        body.innerHTML = DOTS;
      }
      bubble.appendChild(body);
      if (msg.stopped) bubble.appendChild(textEl("note", "Остановлено"));
      if (msg.error) bubble.appendChild(textEl("error", msg.error));
      if (!live && (msg.content || msg.error)) {
        const actions = document.createElement("div");
        actions.className = "msg-actions";
        if (msg.content) {
          actions.insertAdjacentHTML("beforeend", '<button type="button" class="copy-msg">Копировать</button>');
        }
        if (canRegenerate) {
          actions.insertAdjacentHTML("beforeend", '<button type="button" class="regen">Повторить</button>');
        }
        bubble.appendChild(actions);
      }
    }
    wrap.appendChild(bubble);
    return wrap;
  }

  function textEl(className, text) {
    const el = document.createElement("div");
    el.className = className;
    el.textContent = text;
    return el;
  }

  function scrollToBottom(force = false) {
    const el = els.messages;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 160;
    if (force || nearBottom) el.scrollTop = el.scrollHeight;
  }

  // ---------- markdown → HTML ----------
  // Сначала всё экранируется, поэтому HTML из ответа модели не исполняется.
  function escapeHtml(s) {
    return s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderInline(src) {
    const stash = [];
    const keep = (html) => `\u0001${stash.push(html) - 1}\u0001`;
    let s = src.replace(/`([^`\n]+)`/g, (_, code) => keep(`<code>${code}</code>`));
    s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (_, label, url) => keep(`<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`));
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
    return s.replace(/\u0001(\d+)\u0001/g, (_, i) => stash[Number(i)]);
  }

  function renderCode({ lang, code }) {
    return (
      `<div class="codeblock"><div class="codehead"><span>${escapeHtml(lang || "text")}</span>` +
      '<button type="button" class="copy-code">Копировать</button></div>' +
      `<pre><code>${escapeHtml(code)}</code></pre></div>`
    );
  }

  function renderThought({ text, open }) {
    return (
      `<details class="think"${open ? " open" : ""}><summary>Ход рассуждений</summary>` +
      `<div class="think-body">${escapeHtml(text)}</div></details>`
    );
  }

  function renderMarkdown(input) {
    // управляющие символы убираем: они нужны нам как служебные метки
    let src = input.replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F]/g, "");
    if (src.includes("</think>") && !src.includes("<think>")) src = `<think>${src}`;

    // 1) блоки кода: содержимое экранируем отдельно
    const codes = [];
    src = src.replace(/```([\w+#.-]*)[^\n]*\n?([\s\S]*?)(?:```|$)/g, (_, lang, code) => {
      codes.push({ lang, code: code.replace(/\n$/, "") });
      return `\n\u0003${codes.length - 1}\u0003\n`;
    });

    // 2) размышления модели <think>…</think>: показываем свёрнутыми
    const thoughts = [];
    src = src.replace(/<think>([\s\S]*?)(<\/think>|$)/g, (_, text, end) => {
      thoughts.push({ text: text.trim(), open: !end });
      return `\n\u0002${thoughts.length - 1}\u0002\n`;
    });

    // 3) остальной текст: экранируем и разбираем по строкам
    const out = [];
    let para = [];
    let list = null;
    const flushPara = () => {
      if (para.length) out.push(`<p>${para.map(renderInline).join("<br>")}</p>`);
      para = [];
    };
    const flushList = () => {
      if (!list) return;
      out.push(`<${list.tag}>${list.items.map((it) => `<li>${renderInline(it)}</li>`).join("")}</${list.tag}>`);
      list = null;
    };
    const flushAll = () => {
      flushPara();
      flushList();
    };
    const openList = (tag) => {
      if (list && list.tag === tag) return;
      flushList();
      list = { tag, items: [] };
    };

    for (const line of escapeHtml(src).split("\n")) {
      let m;
      if ((m = line.match(/^\u0003(\d+)\u0003$/))) {
        flushAll();
        out.push(renderCode(codes[Number(m[1])]));
      } else if ((m = line.match(/^\u0002(\d+)\u0002$/))) {
        flushAll();
        out.push(renderThought(thoughts[Number(m[1])]));
      } else if ((m = line.match(/^(#{1,3})\s+(.+)$/))) {
        flushAll();
        const n = m[1].length + 2; // # → h3, ## → h4, ### → h5
        out.push(`<h${n}>${renderInline(m[2])}</h${n}>`);
      } else if (/^\s*(?:-{3,}|\*{3,})\s*$/.test(line)) {
        flushAll();
        out.push("<hr>");
      } else if ((m = line.match(/^&gt;\s?(.*)$/))) {
        flushAll();
        out.push(`<blockquote>${renderInline(m[1])}</blockquote>`);
      } else if ((m = line.match(/^\s*[-*+]\s+(.*)$/))) {
        flushPara();
        openList("ul");
        list.items.push(m[1]);
      } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
        flushPara();
        openList("ol");
        list.items.push(m[1]);
      } else if (!line.trim()) {
        flushAll();
      } else {
        flushList();
        para.push(line);
      }
    }
    flushAll();
    return out.join("");
  }

  // ---------- экспорт и копирование ----------
  function exportChat() {
    const chat = currentChat();
    if (!chat || chat.messages.length === 0) return;
    const body = chat.messages
      .map((m) => `## ${m.role === "user" ? "Вы" : "ИИ"}\n\n${m.content}`)
      .join("\n\n");
    const blob = new Blob([`# ${chat.title}\n\n${body}\n`], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${chat.title.replace(/[\\/:*?"<>|]+/g, "_").slice(0, 60) || "chat"}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      return ok;
    }
  }

  function flash(btn, ok) {
    const original = btn.textContent;
    btn.textContent = ok ? "Скопировано ✓" : "Не удалось";
    setTimeout(() => {
      btn.textContent = original;
    }, 1500);
  }

  // ---------- мелочи интерфейса ----------
  function closeSidebar() {
    document.body.classList.remove("sidebar-open");
  }

  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(els.input.scrollHeight, 220)}px`;
  }

  function showTemp() {
    els.tempVal.textContent = Number(state.temperature).toFixed(2);
  }

  // ---------- события ----------
  els.newChat.addEventListener("click", startNewChat);
  els.toggleSidebar.addEventListener("click", () => document.body.classList.toggle("sidebar-open"));
  els.exportBtn.addEventListener("click", exportChat);
  els.settingsBtn.addEventListener("click", () => {
    els.settings.hidden = !els.settings.hidden;
  });
  els.stopBtn.addEventListener("click", stopStreaming);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") stopStreaming();
  });
  els.model.addEventListener("change", () => {
    state.model = els.model.value;
    save();
  });

  els.system.addEventListener("input", () => {
    state.system = els.system.value;
    save();
  });
  els.temp.addEventListener("input", () => {
    state.temperature = Number(els.temp.value);
    showTemp();
    save();
  });

  els.input.addEventListener("input", autosize);
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      els.composer.requestSubmit();
    }
  });
  els.composer.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = els.input.value;
    if (!text.trim() || streaming) return;
    if (!state.model) {
      showBanner(NO_MODEL, true); // текст остаётся в поле
      return;
    }
    els.input.value = "";
    autosize();
    send(text);
  });

  els.chatList.addEventListener("click", (e) => {
    const item = e.target.closest(".chat-item");
    if (!item) return;
    if (e.target.closest(".chat-del")) deleteChat(item.dataset.id);
    else selectChat(item.dataset.id);
  });

  els.messages.addEventListener("click", (e) => {
    const t = e.target;
    const suggestion = t.closest(".suggest");
    if (suggestion) {
      send(suggestion.dataset.prompt);
      return;
    }
    if (t.closest(".regen")) {
      regenerate();
      return;
    }
    const copyMsg = t.closest(".copy-msg");
    if (copyMsg) {
      const chat = currentChat();
      const msg = chat && chat.messages[Number(copyMsg.closest(".msg").dataset.idx)];
      if (msg) copyText(msg.content).then((ok) => flash(copyMsg, ok));
      return;
    }
    const copyCode = t.closest(".copy-code");
    if (copyCode) {
      const code = copyCode.closest(".codeblock").querySelector("code").textContent;
      copyText(code).then((ok) => flash(copyCode, ok));
    }
  });

  // ---------- старт ----------
  els.system.value = state.system;
  els.temp.value = String(state.temperature);
  showTemp();
  renderAll();
  loadModels();
})();
