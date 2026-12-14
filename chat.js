// AI Twin chat: talks to the FastAPI backend (POST /chat, GET /health).
// One script drives every [data-chat] block: the floating widget on index.html
// and the full-page chat on twin.html. The conversation is kept in sessionStorage,
// so it follows the visitor from the widget to the full page.
(() => {
  const roots = document.querySelectorAll("[data-chat]");
  if (!roots.length) return;

  const IS_LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
  const API_URL = IS_LOCAL ? "http://localhost:8000" : "https://marczhg-ai-twin.hf.space";

  const STORAGE_KEY = "ai-twin-history";
  const TEASER_KEY = "ai-twin-teaser-dismissed";
  const HISTORY_SENT = 20; // the backend only reads the last 20 messages
  const REQUEST_TIMEOUT_MS = 60000; // agent + judge + retry can take a while
  const WAKE_TIMEOUT_MS = 90000; // a sleeping Space can take ~1 min to boot
  const WAKING_DELAY_MS = 1500; // only say "waking up" if /health is slow

  const GREETING =
    "Hi, I'm Marc's AI twin. Ask me anything about my background, skills or projects.";

  const ERROR_MESSAGES = {
    422: "That message couldn't be sent. Please keep it under 1000 characters.",
    429: "You've sent a lot of messages! Please come back later, or use the contact section of the site.",
    503: "I'm unavailable right now. Please try again in a moment, or use the contact section of the site.",
    network: "I couldn't reach the server. It may be waking up: please try again in a few seconds.",
    timeout: "This is taking too long. Please try again.",
    default: "Sorry, something went wrong. Please try again.",
  };

  const STATUS_TEXT = {
    idle: "Ask me about my background",
    waking: "Waking up…",
    online: "Online",
    offline: "Offline, try again later",
  };

  // ---------- Conversation state (shared by every chat on the page) ----------
  let history = loadHistory();
  const instances = [];

  function loadHistory() {
    try {
      const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || "[]");
      return Array.isArray(saved)
        ? saved.filter((m) => m && ["user", "assistant"].includes(m.role) && typeof m.content === "string")
        : [];
    } catch {
      return [];
    }
  }

  function saveHistory() {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(history.slice(-50)));
    } catch {
      /* storage full or disabled: the chat still works, it just won't persist */
    }
  }

  // ---------- Safe markdown rendering ----------
  // Everything is HTML-escaped first; only the tags added below can exist, and
  // links are restricted to http(s) and mailto. Never inject raw model output.
  function escapeHtml(text) {
    return text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderInline(text) {
    return text
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\*)/g, "$1<em>$2</em>")
      .replace(
        /\[([^\]]+)\]\(((?:https?:\/\/|mailto:)[^\s)]+)\)/g,
        '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
      );
  }

  function renderMarkdown(text) {
    const lines = escapeHtml(text.trim()).split(/\r?\n/);
    let html = "";
    let paragraph = [];
    let list = null;

    const flushParagraph = () => {
      if (paragraph.length) html += `<p>${paragraph.map(renderInline).join("<br>")}</p>`;
      paragraph = [];
    };
    const closeList = () => {
      if (list) html += `</${list}>`;
      list = null;
    };

    for (const line of lines) {
      const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
      const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
      const heading = line.match(/^\s*#{1,6}\s+(.*)$/);

      if (bullet || numbered) {
        flushParagraph();
        const type = bullet ? "ul" : "ol";
        if (list !== type) {
          closeList();
          html += `<${type}>`;
          list = type;
        }
        html += `<li>${renderInline((bullet || numbered)[1])}</li>`;
      } else if (heading) {
        flushParagraph();
        closeList();
        html += `<p><strong>${renderInline(heading[1])}</strong></p>`;
      } else if (!line.trim()) {
        flushParagraph();
        closeList();
      } else {
        closeList();
        paragraph.push(line.trim());
      }
    }
    flushParagraph();
    closeList();
    return html;
  }

  // ---------- Waking the backend up ----------
  // Free Hugging Face Spaces sleep when idle. Calling /health early boots the
  // Space while the visitor is still reading or typing.
  let wakePromise = null;

  function setStatus(state) {
    document.querySelectorAll("[data-chat-status]").forEach((el) => {
      el.dataset.state = state;
      el.querySelector("[data-chat-status-text]").textContent = STATUS_TEXT[state];
    });
  }

  function wakeUp() {
    if (wakePromise) return wakePromise;
    const slow = setTimeout(() => setStatus("waking"), WAKING_DELAY_MS);
    wakePromise = fetch(`${API_URL}/health`, { signal: AbortSignal.timeout(WAKE_TIMEOUT_MS) })
      .then((res) => setStatus(res.ok ? "online" : "offline"))
      .catch(() => {
        setStatus("offline");
        wakePromise = null; // allow a later retry
      })
      .finally(() => clearTimeout(slow));
    return wakePromise;
  }

  // ---------- Talking to the API ----------
  class ApiError extends Error {
    constructor(status) {
      super(`HTTP ${status}`);
      this.status = status;
    }
  }

  async function askTwin(message) {
    const response = await fetch(`${API_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, history: history.slice(-HISTORY_SENT) }),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (!response.ok) throw new ApiError(response.status);
    const data = await response.json();
    return data.answer;
  }

  function errorMessage(error) {
    if (error instanceof ApiError) return ERROR_MESSAGES[error.status] || ERROR_MESSAGES.default;
    if (error.name === "TimeoutError" || error.name === "AbortError") return ERROR_MESSAGES.timeout;
    if (error instanceof TypeError) return ERROR_MESSAGES.network; // fetch failed: offline, DNS, CORS...
    return ERROR_MESSAGES.default;
  }

  // ---------- One chat instance per [data-chat] block ----------
  function createChat(root) {
    const messages = root.querySelector("[data-chat-messages]");
    const suggestions = root.querySelector("[data-chat-suggestions]");
    const form = root.querySelector("[data-chat-form]");
    const input = root.querySelector("[data-chat-input]");
    const sendButton = form.querySelector("[type=submit]");
    const resetButton = root.querySelector("[data-chat-reset]");
    let pending = false;

    function scrollToBottom() {
      messages.scrollTop = messages.scrollHeight;
    }

    function addBubble(role, text) {
      const bubble = document.createElement("div");
      bubble.className = `chat-msg chat-msg--${role}`;
      if (role === "assistant") bubble.innerHTML = renderMarkdown(text);
      else bubble.textContent = text;
      messages.append(bubble);
      scrollToBottom();
      return bubble;
    }

    function addTyping() {
      const bubble = document.createElement("div");
      bubble.className = "chat-msg chat-msg--assistant chat-typing";
      bubble.setAttribute("role", "status");
      bubble.setAttribute("aria-label", "Marc's twin is typing");
      bubble.innerHTML = "<span></span><span></span><span></span>";
      messages.append(bubble);
      scrollToBottom();
      return bubble;
    }

    function render() {
      messages.replaceChildren();
      addBubble("assistant", GREETING);
      history.forEach((m) => addBubble(m.role, m.content));
      suggestions.hidden = history.length > 0;
    }

    async function send(text) {
      if (pending) return;
      pending = true;
      sendButton.disabled = true;
      messages.setAttribute("aria-busy", "true");
      suggestions.hidden = true;
      input.value = "";

      addBubble("user", text);
      const typing = addTyping();
      wakeUp();

      try {
        const answer = await askTwin(text);
        history.push({ role: "user", content: text }, { role: "assistant", content: answer });
        saveHistory();
        typing.remove();
        addBubble("assistant", answer);
        setStatus("online");
      } catch (error) {
        typing.remove();
        addBubble("error", errorMessage(error));
        if (!input.value) input.value = text; // let the visitor resend in one click
      } finally {
        pending = false;
        sendButton.disabled = false;
        messages.removeAttribute("aria-busy");
        input.focus();
      }
    }

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const text = input.value.trim();
      if (text) send(text);
    });

    suggestions.addEventListener("click", (event) => {
      const button = event.target.closest(".chat-suggestion");
      if (button) send(button.textContent.trim());
    });

    resetButton?.addEventListener("click", () => {
      history = [];
      saveHistory();
      instances.forEach((chat) => chat.render());
      input.focus();
    });

    render();
    return { render, focus: () => input.focus() };
  }

  roots.forEach((root) => instances.push(createChat(root)));

  // ---------- Floating widget (index.html) ----------
  const widget = document.querySelector("[data-chat-widget]");
  if (widget) {
    const launcher = widget.querySelector("[data-chat-launcher]");
    const panel = widget.querySelector("[data-chat-panel]");
    const closeButton = widget.querySelector("[data-chat-close]");
    const teaser = widget.querySelector("[data-chat-teaser]");
    const chat = instances[0];

    const setOpen = (open) => {
      widget.classList.toggle("is-open", open);
      document.body.classList.toggle("chat-widget-open", open);
      launcher.setAttribute("aria-expanded", String(open));
      launcher.setAttribute("aria-label", open ? "Close the chat" : "Chat with my AI twin");
      panel.inert = !open;
      if (open) {
        hideTeaser();
        wakeUp();
        chat.focus();
      }
    };

    const hideTeaser = () => {
      if (!teaser || teaser.hidden) return;
      teaser.hidden = true;
      try { sessionStorage.setItem(TEASER_KEY, "1"); } catch { /* ignore */ }
    };

    launcher.addEventListener("click", () => setOpen(!widget.classList.contains("is-open")));
    // Start booting the Space as soon as the visitor shows interest.
    launcher.addEventListener("pointerenter", wakeUp, { once: true });
    closeButton.addEventListener("click", () => {
      setOpen(false);
      launcher.focus();
    });
    widget.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && widget.classList.contains("is-open")) {
        setOpen(false);
        launcher.focus();
      }
    });

    if (teaser) {
      teaser.querySelector("[data-chat-teaser-open]").addEventListener("click", () => setOpen(true));
      teaser.querySelector("[data-chat-teaser-close]").addEventListener("click", hideTeaser);
      let dismissed = false;
      try { dismissed = sessionStorage.getItem(TEASER_KEY) === "1"; } catch { /* ignore */ }
      if (!dismissed && !history.length) {
        setTimeout(() => {
          if (!widget.classList.contains("is-open")) teaser.hidden = false;
        }, 4000);
      }
    }

    setOpen(false);
  } else {
    // Full-page chat: wake the backend right away.
    wakeUp();
  }
})();
