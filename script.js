(() => {
  const messagesEl = document.getElementById("messages");
  const chatEl = document.getElementById("chat");
  const inputEl = document.getElementById("input");
  const sendBtn = document.getElementById("send");

  const WELCOME = "Olá! Sou seu assistente. Como posso ajudar hoje?";

  // Histórico da sessão (enviado ao modelo a cada pergunta para manter o contexto).
  const history = [];
  let busy = false;

  /* ---------- Renderização ---------- */
  const escapeHtml = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // Markdown mínimo e seguro: blocos de código, `código`, **negrito** e parágrafos.
  function renderMarkdown(text) {
    const parts = text.split(/```(?:[\w-]*\n)?([\s\S]*?)```/g);
    return parts
      .map((part, i) => {
        if (i % 2 === 1) return `<pre><code>${escapeHtml(part.replace(/\n$/, ""))}</code></pre>`;
        return part
          .split(/\n{2,}/)
          .filter((p) => p.trim())
          .map((p) => {
            let h = escapeHtml(p.trim());
            h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>");
            h = h.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
            return `<p>${h}</p>`;
          })
          .join("");
      })
      .join("");
  }

  function scrollToBottom() {
    chatEl.scrollTo({ top: chatEl.scrollHeight, behavior: "smooth" });
  }

  function addMessage(role, text, { error = false } = {}) {
    const el = document.createElement("div");
    el.className = `msg ${role}${error ? " error" : ""}`;
    if (role === "user") el.textContent = text;
    else el.innerHTML = renderMarkdown(text);
    messagesEl.appendChild(el);
    scrollToBottom();
    return el;
  }

  function addTyping() {
    const el = document.createElement("div");
    el.className = "msg assistant";
    el.setAttribute("aria-label", "O assistente está respondendo");
    el.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';
    messagesEl.appendChild(el);
    scrollToBottom();
    return el;
  }

  /* ---------- Estado ---------- */
  function setBusy(value) {
    busy = value;
    sendBtn.disabled = value;
  }

  function autoGrow() {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + "px";
  }

  /* ---------- Envio ---------- */
  async function send() {
    const text = inputEl.value.trim();
    if (!text || busy) return;

    setBusy(true);
    addMessage("user", text);
    history.push({ role: "user", content: text });
    inputEl.value = "";
    autoGrow();

    const typing = addTyping();

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: history }),
      });
      const data = await res.json().catch(() => ({}));
      typing.remove();

      if (!res.ok || !data.reply) {
        history.pop(); // não mantém no contexto uma pergunta sem resposta
        addMessage("assistant", data.error || "Ocorreu um erro inesperado. Tente novamente.", { error: true });
      } else {
        history.push({ role: "assistant", content: data.reply });
        addMessage("assistant", data.reply);
      }
    } catch (err) {
      typing.remove();
      history.pop();
      addMessage("assistant", "Não foi possível falar com o servidor local. Verifique se o bot.py está em execução.", { error: true });
    } finally {
      setBusy(false);
      inputEl.focus();
    }
  }

  /* ---------- Eventos ---------- */
  sendBtn.addEventListener("click", send);

  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      send();
    }
  });
  inputEl.addEventListener("input", autoGrow);

  // Gancho para autenticação futura.
  document.getElementById("profile-btn").addEventListener("click", () => {
    /* TODO: abrir menu de perfil / login */
  });

  addMessage("assistant", WELCOME);
  inputEl.focus();
})();