(() => {
  "use strict";

  const STORE_KEY = "fast_llama_web_v1";

  const DEFAULT_GEN = {
    effort: "off",
    budget: -1,
    budgetMsg: "",
    preserveThinking: true,
    autoCollapse: true,
    maxTokens: -1,
    temp: 0.7,
    topK: 40,
    topP: 0.95,
    minP: 0.05,
    repPen: 1.0,
    repLastN: 64,
    presPen: 0.0,
    freqPen: 0.0,
    seed: -1,
    stop: "",
  };

  const PRESETS = {
    greedy:   { temp: 0.0, topK: 1, topP: 1.0, minP: 0.0, repPen: 1.0, presPen: 0.0, freqPen: 0.0, effort: "off" },
    balanced: { temp: 0.7, topK: 40, topP: 0.95, minP: 0.05, repPen: 1.0, presPen: 0.0, freqPen: 0.0 },
    creative: { temp: 1.0, topK: 80, topP: 0.97, minP: 0.03, repPen: 1.05, presPen: 0.1, freqPen: 0.1 },
    deep:     { temp: 0.6, topK: 40, topP: 0.95, minP: 0.05, repPen: 1.0, effort: "xhigh", budget: -1 },
  };

  const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
  const $ = (id) => document.getElementById(id);

  let state = loadState();
  let defaults = { defaults: { fast: {}, llama: {} }, models: [], binaries: { fast: true, llama: true }, cores: 8 };
  let serverStatus = { active: null, state: "stopped", error: "", config: {}, cmd: "", rss_gb: null, mem: {} };
  let engineDraft = { fast: {}, llama: {} };
  let abortCtrl = null;
  let generating = false;
  let logsTimer = null;
  let editingMsgId = null;
  let firstStatusSync = true;

  function loadState() {
    const narrow = typeof window !== "undefined" && window.innerWidth <= 1020;
    const defaultUI = { theme: "dark", sidebarOpen: !narrow, settingsOpen: !narrow, tab: "gen" };
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (raw) {
        const s = JSON.parse(raw);
        if (s && Array.isArray(s.chats)) {
          return {
            chats: s.chats,
            activeChatId: s.activeChatId,
            gen: { ...DEFAULT_GEN, ...(s.gen || {}) },
            selectedBackend: s.selectedBackend === "llama" ? "llama" : "fast",
            engine: { fast: s.engine?.fast || null, llama: s.engine?.llama || null },
            ui: { ...defaultUI, ...(s.ui || {}) },
          };
        }
      }
    } catch (_) {}
    const c = makeChat("New chat");
    return {
      chats: [c],
      activeChatId: c.id,
      gen: { ...DEFAULT_GEN },
      selectedBackend: "fast",
      engine: { fast: null, llama: null },
      ui: defaultUI,
    };
  }

  function saveState() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(state)); } catch (_) {}
  }

  function makeChat(title = "New chat") {
    return { id: uid(), title, systemPrompt: "", messages: [], updatedAt: Date.now() };
  }

  function activeChat() {
    let c = state.chats.find((x) => x.id === state.activeChatId);
    if (!c) { c = makeChat(); state.chats.unshift(c); state.activeChatId = c.id; }
    return c;
  }

  function toast(msg, kind = "") {
    const el = document.createElement("div");
    el.className = "toast " + kind;
    el.textContent = msg;
    $("toasts").appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  /* ====================================================================== */
  /* Safe Markdown Renderer                                                 */
  /* ====================================================================== */
  function escHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function inlineMd(s) {
    const codes = [];
    s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(`<code>${c}</code>`); return `\x00C${codes.length - 1}\x00`; });
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    s = s.replace(/\*\*((?:(?!\*\*).)+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
    s = s.replace(/(^|[^\w*])\*([^\s*](?:[^*\n]*[^\s*])?)\*(?!\w)/g, "$1<em>$2</em>");
    return s.replace(/\x00C(\d+)\x00/g, (_, i) => codes[i]);
  }

  function renderMd(raw) {
    if (!raw) return "";
    const blocks = [];
    let text = String(raw).replace(/\r\n/g, "\n");
    const pushCode = (lang, code) => {
      const idx = blocks.length;
      const safeLang = escHtml(lang || "text");
      blocks.push(`<div class="code-wrap"><div class="code-head"><span>${safeLang}</span><button type="button" data-copy-code="${idx}">Copy</button></div><pre><code>${escHtml(code.replace(/\n$/, ""))}</code></pre></div>`);
      return `\n\x00B${idx}\x00\n`;
    };
    text = text.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => pushCode(lang, code));
    // Handle an unclosed trailing code fence while streaming
    text = text.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*)$/, (_, lang, code) => pushCode(lang, code));

    const lines = escHtml(text).split("\n");
    let out = "", inUl = false, inOl = false, inQuote = false, tbl = [];
    const closeLists = () => {
      if (inUl) { out += "</ul>"; inUl = false; }
      if (inOl) { out += "</ol>"; inOl = false; }
      if (inQuote) { out += "</blockquote>"; inQuote = false; }
      if (tbl.length) {
        let html = "<table>";
        tbl.forEach((r, i) => {
          if (i === 1 && /^[\s|:-]+$/.test(r)) return;
          const tag = i === 0 ? "th" : "td";
          const cells = r.replace(/^\||\|$/g, "").split("|").map((c) => `<${tag}>${inlineMd(c.trim())}</${tag}>`).join("");
          html += `<tr>${cells}</tr>`;
        });
        out += html + "</table>";
        tbl = [];
      }
    };

    for (const line of lines) {
      const bm = line.match(/^\x00B(\d+)\x00$/);
      if (bm) { closeLists(); out += blocks[+bm[1]]; continue; }
      if (/^\|.*\|$/.test(line.trim())) { tbl.push(line.trim()); continue; }
      if (tbl.length) closeLists();
      const hm = line.match(/^(#{1,4})\s+(.*)$/);
      if (hm) { closeLists(); out += `<h${hm[1].length}>${inlineMd(hm[2])}</h${hm[1].length}>`; continue; }
      if (/^---+$/.test(line.trim())) { closeLists(); out += "<hr/>"; continue; }
      const qm = line.match(/^&gt;\s?(.*)$/);
      if (qm) { if (!inQuote) { closeLists(); out += "<blockquote>"; inQuote = true; } out += inlineMd(qm[1]) + "<br/>"; continue; }
      const ul = line.match(/^\s*[-*]\s+(.*)$/);
      if (ul) { if (!inUl) { closeLists(); out += "<ul>"; inUl = true; } out += `<li>${inlineMd(ul[1])}</li>`; continue; }
      const ol = line.match(/^\s*\d+\.\s+(.*)$/);
      if (ol) { if (!inOl) { closeLists(); out += "<ol>"; inOl = true; } out += `<li>${inlineMd(ol[1])}</li>`; continue; }
      if (!line.trim()) { closeLists(); continue; }
      closeLists();
      out += `<p>${inlineMd(line)}</p>`;
    }
    closeLists();
    return out;
  }

  /* ====================================================================== */
  /* UI Rendering                                                           */
  /* ====================================================================== */
  const SUN_SVG = '<circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/>';
  const MOON_SVG = '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';

  function applyLayout() {
    const theme = state.ui.theme || "dark";
    document.documentElement.dataset.theme = theme;
    const icon = $("themeIcon");
    if (icon) icon.innerHTML = theme === "dark" ? SUN_SVG : MOON_SVG;
    $("app").classList.toggle("no-sidebar", !state.ui.sidebarOpen);
    $("app").classList.toggle("no-settings", !state.ui.settingsOpen);
    const narrow = window.innerWidth <= 1020;
    const bd = $("drawerBackdrop");
    if (bd) bd.hidden = !(narrow && (state.ui.sidebarOpen || state.ui.settingsOpen));
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === state.ui.tab));
    $("tabGen").hidden = state.ui.tab !== "gen";
    $("tabEngine").hidden = state.ui.tab !== "engine";
  }

  function renderChatList() {
    const q = ($("chatSearch").value || "").toLowerCase().trim();
    const list = $("chatList");
    list.innerHTML = "";
    const chats = state.chats
      .filter((c) => !q || c.title.toLowerCase().includes(q) || c.messages.some((m) => (m.content || "").toLowerCase().includes(q)))
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    for (const c of chats) {
      const item = document.createElement("div");
      item.className = "chat-item" + (c.id === state.activeChatId ? " active" : "");
      item.innerHTML = `
        <div class="chat-item-main">
          <div class="chat-item-title">${escHtml(c.title || "Untitled")}</div>
          <div class="chat-item-meta">${c.messages.length} msg${c.messages.length === 1 ? "" : "s"}</div>
        </div>
        <div class="chat-item-actions">
          <button type="button" data-act="dup" title="Duplicate">⧉</button>
          <button type="button" data-act="del" title="Delete">✕</button>
        </div>`;
      item.addEventListener("click", (e) => {
        const act = e.target.dataset.act;
        if (act === "del") {
          e.stopPropagation();
          if (state.chats.length === 1) { state.chats = [makeChat()]; state.activeChatId = state.chats[0].id; }
          else {
            state.chats = state.chats.filter((x) => x.id !== c.id);
            if (state.activeChatId === c.id) state.activeChatId = state.chats[0].id;
          }
          saveState(); renderAll();
          return;
        }
        if (act === "dup") {
          e.stopPropagation();
          const copy = { ...JSON.parse(JSON.stringify(c)), id: uid(), title: c.title + " (copy)", updatedAt: Date.now() };
          state.chats.unshift(copy);
          state.activeChatId = copy.id;
          saveState(); renderAll();
          return;
        }
        state.activeChatId = c.id;
        editingMsgId = null;
        saveState(); renderAll();
      });
      list.appendChild(item);
    }
  }

  function formatMetrics(m) {
    if (!m) return "";
    const parts = [];
    if (m.backend) parts.push(`<span class="badge engine">${escHtml(m.backend === "fast" ? "fast_llama" : "llama.cpp")}</span>`);
    if (m.effort) parts.push(`<span class="badge effort">${escHtml(m.effort)}</span>`);
    const t = m.timings;
    if (t) {
      if (t.prompt_per_second || t.prompt_n || t.cache_n) {
        const pp = t.prompt_per_second ? `${t.prompt_per_second.toFixed(1)} t/s` : "cached";
        const cn = t.cache_n ? `, ${t.cache_n} cached` : "";
        parts.push(`<span class="badge">pp ${t.prompt_n ?? 0}${cn} (${pp})</span>`);
      }
      if (t.predicted_n !== undefined) {
        const tg = t.predicted_per_second ? `${t.predicted_per_second.toFixed(1)} t/s` : "";
        parts.push(`<span class="badge">gen ${t.predicted_n} (${tg})</span>`);
      }
      if (t.mtp_drafts) {
        const pct = ((100 * (t.mtp_accepts || 0)) / t.mtp_drafts).toFixed(0);
        parts.push(`<span class="badge">mtp ${t.mtp_accepts}/${t.mtp_drafts} (${pct}%)</span>`);
      }
      if (t.prompt_ms !== undefined && t.predicted_ms !== undefined) {
        parts.push(`<span class="badge">${((t.prompt_ms + t.predicted_ms) / 1000).toFixed(2)}s</span>`);
      }
    } else if (m.elapsedMs) {
      parts.push(`<span class="badge">${(m.elapsedMs / 1000).toFixed(2)}s</span>`);
    }
    return parts.join("");
  }

  function renderMessages(forceScroll = false) {
    const chat = activeChat();
    $("chatTitle").value = chat.title || "New chat";
    $("sysPrompt").value = chat.systemPrompt || "";
    $("sysPreview").textContent = chat.systemPrompt ? chat.systemPrompt.slice(0, 80) : "None";

    const box = $("messages");
    const nearBottom = forceScroll || (box.scrollHeight - box.scrollTop - box.clientHeight < 80);
    box.innerHTML = "";
    if (!chat.messages.length) {
      box.innerHTML = `
        <div class="empty-state">
          <h2>fast_llama vs llama.cpp</h2>
          <p>Toggle backends in the top bar, tweak Qwen4 reasoning effort and sampling settings on the right, or add messages directly to history.</p>
          <div class="empty-tips">
            <button class="tip-chip" data-tip="Explain Gated DeltaNet vs standard attention concisely.">Gated DeltaNet</button>
            <button class="tip-chip" data-tip="What is 17 * 23? Show your reasoning.">Math + Think</button>
            <button class="tip-chip" data-tip="Write a tiny C11 ring buffer with push and pop.">C11 snippet</button>
          </div>
        </div>`;
      box.querySelectorAll(".tip-chip").forEach((b) => {
        b.addEventListener("click", () => { $("composerInput").value = b.dataset.tip; sendChat(); });
      });
      return;
    }

    for (let i = 0; i < chat.messages.length; i++) {
      const m = chat.messages[i];
      const el = document.createElement("article");
      el.className = "msg" + (editingMsgId === m.id ? " editing" : "");
      el.dataset.role = m.role;
      el.dataset.id = m.id;

      if (editingMsgId === m.id) {
        el.innerHTML = `
          <div class="msg-head">
            <select class="edit-role">
              <option value="user" ${m.role === "user" ? "selected" : ""}>user</option>
              <option value="assistant" ${m.role === "assistant" ? "selected" : ""}>assistant</option>
              <option value="system" ${m.role === "system" ? "selected" : ""}>system</option>
            </select>
            <span>Editing</span>
          </div>
          <div class="msg-body edit-box">
            <label class="field edit-reason-wrap" ${m.role === "assistant" ? "" : "hidden"}><span>Thinking / reasoning_content</span><textarea class="edit-reason" rows="3">${escHtml(m.reasoning_content || "")}</textarea></label>
            <label class="field"><span>Content</span><textarea class="edit-content" rows="4">${escHtml(m.content || "")}</textarea></label>
            <div class="edit-row">
              <span></span>
              <div style="display:flex;gap:6px;">
                <button class="btn btn-ghost btn-xs" data-act="cancel">Cancel</button>
                <button class="btn btn-primary btn-xs" data-act="save">Save</button>
              </div>
            </div>
          </div>`;
        const roleSel = el.querySelector(".edit-role");
        const reasonWrap = el.querySelector(".edit-reason-wrap");
        roleSel.addEventListener("change", () => {
          reasonWrap.hidden = roleSel.value !== "assistant";
        });
        el.querySelector('[data-act="cancel"]').addEventListener("click", () => { editingMsgId = null; renderMessages(); });
        el.querySelector('[data-act="save"]').addEventListener("click", () => {
          m.role = roleSel.value;
          m.content = el.querySelector(".edit-content").value;
          const er = el.querySelector(".edit-reason");
          if (m.role === "assistant" && er) m.reasoning_content = er.value;
          else delete m.reasoning_content;
          editingMsgId = null;
          chat.updatedAt = Date.now();
          saveState(); renderMessages();
        });
        box.appendChild(el);
        continue;
      }

      const thinkHtml = m.reasoning_content
        ? `<details class="think-box" ${m._thinkOpen ? "open" : ""}>
             <summary>Thinking ${m.streaming && !m.content ? "(streaming…)" : `(${m.reasoning_content.length} chars)`}</summary>
             <div class="think-content">${escHtml(m.reasoning_content)}</div>
           </details>`
        : "";
      const contentHtml = m.role === "user" || m.role === "system"
        ? `<div class="md" style="white-space:pre-wrap">${escHtml(m.content || "")}</div>`
        : `<div class="md ${m.streaming && (m.content || !m.reasoning_content) ? "streaming-cursor" : ""}">${renderMd(m.content || "")}</div>`;

      el.innerHTML = `
        <div class="msg-head">
          <span class="msg-role">${escHtml(m.role)}</span>
          <div class="msg-actions">
            ${m.role === "assistant" ? `<button type="button" data-act="regen" title="Regenerate from here">Regen</button>` : ""}
            <button type="button" data-act="edit" title="Edit message">Edit</button>
            <button type="button" data-act="copy" title="Copy raw text">Copy</button>
            <button type="button" data-act="fork" title="Fork chat up to here">Fork</button>
            <button type="button" data-act="del" title="Delete message">Delete</button>
          </div>
        </div>
        <div class="msg-body">${thinkHtml}${contentHtml}</div>
        ${m.role === "assistant" && (m.timings || m.elapsedMs) ? `<div class="msg-metrics">${formatMetrics(m)}</div>` : ""}`;

      const det = el.querySelector(".think-box");
      if (det) det.addEventListener("toggle", () => { m._thinkOpen = det.open; });

      el.querySelectorAll(".code-head button").forEach((b) => {
        b.addEventListener("click", () => {
          const code = b.closest(".code-wrap").querySelector("code").textContent;
          navigator.clipboard?.writeText(code).then(() => toast("Code copied", "ok"));
        });
      });

      el.querySelector('[data-act="copy"]').addEventListener("click", () => {
        navigator.clipboard?.writeText(m.content || "").then(() => toast("Copied", "ok"));
      });
      el.querySelector('[data-act="edit"]').addEventListener("click", () => {
        editingMsgId = m.id; renderMessages();
      });
      el.querySelector('[data-act="del"]').addEventListener("click", () => {
        chat.messages = chat.messages.filter((x) => x.id !== m.id);
        chat.updatedAt = Date.now();
        saveState(); renderAll();
      });
      el.querySelector('[data-act="fork"]').addEventListener("click", () => {
        const f = makeChat(chat.title + " (fork)");
        f.systemPrompt = chat.systemPrompt;
        f.messages = JSON.parse(JSON.stringify(chat.messages.slice(0, i + 1)));
        state.chats.unshift(f);
        state.activeChatId = f.id;
        saveState(); renderAll();
        toast("Forked chat", "ok");
      });
      const regenBtn = el.querySelector('[data-act="regen"]');
      if (regenBtn) regenBtn.addEventListener("click", () => {
        if (generating) return;
        chat.messages = chat.messages.slice(0, i);
        saveState(); renderMessages();
        generateReply();
      });

      box.appendChild(el);
    }
    if (nearBottom) box.scrollTop = box.scrollHeight;
  }

  function updateStreamingMessage(m) {
    const box = $("messages");
    const el = box.querySelector(`article[data-id="${m.id}"]`);
    if (!el) { renderMessages(true); return; }
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    const body = el.querySelector(".msg-body");
    if (!body) return;
    let thinkBox = body.querySelector(".think-box");
    if (m.reasoning_content) {
      if (!thinkBox) {
        thinkBox = document.createElement("details");
        thinkBox.className = "think-box";
        thinkBox.innerHTML = `<summary></summary><div class="think-content"></div>`;
        thinkBox.addEventListener("toggle", () => { m._thinkOpen = thinkBox.open; });
        body.prepend(thinkBox);
      }
      thinkBox.open = !!m._thinkOpen;
      thinkBox.querySelector("summary").textContent = `Thinking ${m.streaming && !m.content ? "(streaming…)" : `(${m.reasoning_content.length} chars)`}`;
      const tc = thinkBox.querySelector(".think-content");
      tc.textContent = m.reasoning_content;
      tc.scrollTop = tc.scrollHeight;
    }
    const md = body.querySelector(".md");
    if (md) {
      md.classList.toggle("streaming-cursor", !!(m.streaming && (m.content || !m.reasoning_content)));
      md.innerHTML = renderMd(m.content || "");
      md.querySelectorAll(".code-head button").forEach((b) => {
        b.addEventListener("click", () => {
          const code = b.closest(".code-wrap").querySelector("code").textContent;
          navigator.clipboard?.writeText(code).then(() => toast("Code copied", "ok"));
        });
      });
    }
    if (nearBottom) box.scrollTop = box.scrollHeight;
  }

  function renderGenSettings() {
    const g = state.gen;
    $("s_effort").value = g.effort;
    $("s_budget").value = g.budget;
    $("s_budgetMsg").value = g.budgetMsg || "";
    $("s_preserveThinking").checked = !!g.preserveThinking;
    $("s_autoCollapse").checked = !!g.autoCollapse;
    $("s_maxTokens").value = g.maxTokens;
    $("s_temp").value = g.temp;
    $("s_temp_n").value = g.temp;
    $("s_topK").value = g.topK;
    $("s_topP").value = g.topP;
    $("s_minP").value = g.minP;
    $("s_seed").value = g.seed;
    $("s_repPen").value = g.repPen;
    $("s_repLastN").value = g.repLastN;
    $("s_presPen").value = g.presPen;
    $("s_freqPen").value = g.freqPen;
    $("s_stop").value = g.stop || "";
    document.querySelectorAll("#effortPills .pill-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.effort === g.effort);
    });
  }

  function configsEqual(b, a, c) {
    const schema = defaults.defaults[b] || {};
    for (const k of Object.keys(schema)) {
      const def = schema[k];
      const va = a?.[k] ?? def;
      const vc = c?.[k] ?? def;
      if (typeof def === "boolean") { if (!!va !== !!vc) return false; }
      else if (typeof def === "number") { if (Number(va) !== Number(vc)) return false; }
      else { if (String(va) !== String(vc)) return false; }
    }
    return true;
  }

  function renderEngineForm() {
    const b = state.selectedBackend;
    const cfg = engineDraft[b] || {};
    const sel = $("e_model");
    sel.innerHTML = "";
    const models = defaults.models || [];
    if (!models.length) {
      sel.innerHTML = `<option value="${escHtml(cfg.model || "models/Qwen4-35B-A3B-Q4_K_M.gguf")}">${escHtml(cfg.model || "models/Qwen4-35B-A3B-Q4_K_M.gguf")}</option>`;
    } else {
      for (const m of models) {
        const opt = document.createElement("option");
        opt.value = m.path;
        opt.textContent = `${m.path.split("/").pop()} (${m.size_gb} GiB)`;
        sel.appendChild(opt);
      }
    }
    if (cfg.model) sel.value = cfg.model;
    $("e_threads").value = cfg.threads ?? defaults.cores ?? 8;
    $("e_ctx").value = cfg.ctx ?? 4096;

    $("fastFields").hidden = b !== "fast";
    $("llamaFields").hidden = b !== "llama";

    if (b === "fast") {
      $("ef_mtp").checked = !!cfg.mtp;
      $("ef_ple_pread").checked = cfg.ple_pread !== false;
      $("ef_prefetch").checked = cfg.prefetch !== false;
      $("ef_warm_dense").checked = cfg.warm_dense !== false;
      $("ef_snapshots").value = cfg.snapshots ?? 3;
      $("ef_extra").value = cfg.extra || "";
    } else {
      $("el_batch").value = cfg.batch ?? 2048;
      $("el_ubatch").value = cfg.ubatch ?? 512;
      $("el_fa").value = cfg.flash_attn || "auto";
      $("el_cache_ram").value = cfg.cache_ram ?? -1;
      $("el_load_mode").value = cfg.load_mode || "auto";
      $("el_lazy_mode").value = cfg.lazy_mode || "auto";
      $("el_extra").value = cfg.extra || "";
    }
    updateEngineMeta();
  }

  function updateEngineMeta() {
    const b = state.selectedBackend;
    const cfg = engineDraft[b] || {};
    $("btnResetKV").hidden = b !== "fast";
    $("btnResetKV").disabled = !(serverStatus.active === "fast" && serverStatus.state === "ready");
    const running = serverStatus.active === b && (serverStatus.state === "ready" || serverStatus.state === "starting");
    const dirty = running && !configsEqual(b, cfg, serverStatus.config || {});
    $("engineBanner").hidden = !dirty;
    $("cmdPreview").textContent = serverStatus.cmd || "Not running";
    if (serverStatus.mem && serverStatus.mem.MemAvailable != null) {
      $("memInfo").textContent = `RAM avail: ${serverStatus.mem.MemAvailable.toFixed(1)} / ${serverStatus.mem.MemTotal.toFixed(1)} GiB`;
    }
  }

  function renderStatus() {
    const s = serverStatus;
    document.querySelectorAll("#backendToggle .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.backend === state.selectedBackend);
      b.setAttribute("aria-selected", b.dataset.backend === state.selectedBackend ? "true" : "false");
    });
    const pill = $("statusPill");
    pill.dataset.state = s.state || "stopped";
    pill.title = s.state === "error" && s.error ? `${s.error} (click for logs)` : "Click to view backend logs";
    let label = "Stopped";
    if (s.state === "starting") label = `Loading ${s.active === "fast" ? "fast_llama" : "llama.cpp"}…`;
    else if (s.state === "ready") {
      const rss = s.rss_gb != null ? ` · ${s.rss_gb.toFixed(1)}G` : "";
      const ld = s.load_s != null ? ` · ${s.load_s.toFixed(1)}s` : "";
      label = `Ready${ld}${rss}`;
    } else if (s.state === "error") label = "Error";
    $("statusText").textContent = label;
    $("btnBackendPower").textContent = s.state === "ready" || s.state === "starting" ? "Stop" : "Start";

    const lastTimed = activeChat().messages.slice().reverse().find((m) => m.timings);
    if (lastTimed) {
      const t = lastTimed.timings;
      if (t.n_past != null && t.n_ctx) {
        $("ctxMeter").textContent = `ctx ${t.n_past}/${t.n_ctx}`;
      } else {
        const used = (t.cache_n || 0) + (t.prompt_n || 0) + (t.predicted_n || 0);
        const cap = s.config?.ctx || engineDraft[state.selectedBackend]?.ctx || 4096;
        $("ctxMeter").textContent = used ? `ctx ${used}/${cap}` : "";
      }
    } else {
      $("ctxMeter").textContent = "";
    }
    updateEngineMeta();
  }

  function renderAll() {
    applyLayout();
    renderChatList();
    renderMessages();
    renderGenSettings();
    renderEngineForm();
    renderStatus();
  }

  /* ====================================================================== */
  /* Gateway API                                                            */
  /* ====================================================================== */
  async function fetchDefaults() {
    try {
      const r = await fetch("/api/defaults");
      defaults = await r.json();
      const validModels = new Set((defaults.models || []).map((m) => m.path));
      for (const b of ["fast", "llama"]) {
        const saved = { ...(state.engine[b] || {}) };
        if (saved.model && validModels.size && !validModels.has(saved.model)) {
          saved.model = defaults.defaults[b].model;
          if (state.engine[b]) { state.engine[b].model = saved.model; saveState(); }
        }
        engineDraft[b] = { ...defaults.defaults[b], ...saved };
      }
      renderEngineForm();
    } catch (e) {
      toast("Failed to reach gateway: " + e.message, "err");
    }
  }

  async function pollStatus() {
    try {
      const r = await fetch("/api/status");
      serverStatus = await r.json();
      if (firstStatusSync) {
        firstStatusSync = false;
        if (serverStatus.active && (serverStatus.state === "ready" || serverStatus.state === "starting") && serverStatus.active !== state.selectedBackend) {
          state.selectedBackend = serverStatus.active;
          saveState();
          renderEngineForm();
        }
      }
      renderStatus();
    } catch (_) {}
  }

  async function startBackend(name) {
    if (defaults.binaries && defaults.binaries[name] === false) {
      toast(`${name === "fast" ? "fast_server" : "llama-server"} binary is not built yet`, "err");
      return false;
    }
    state.selectedBackend = name;
    const cfg = { ...(engineDraft[name] || defaults.defaults[name]) };
    state.engine[name] = cfg;
    saveState();
    renderEngineForm();
    renderStatus();
    const r = await fetch("/api/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ backend: name, config: cfg }),
    });
    const data = await r.json();
    if (!r.ok) {
      toast(data.error || "Failed to start backend", "err");
      return false;
    }
    serverStatus = data;
    renderStatus();
    toast(`Starting ${name === "fast" ? "fast_llama" : "llama.cpp"}…`);
    return true;
  }

  async function stopBackend() {
    await fetch("/api/stop", { method: "POST" });
    await pollStatus();
    toast("Backend stopped");
  }

  async function ensureReady(name) {
    await pollStatus();
    if (serverStatus.state === "ready" && serverStatus.active === name) return true;
    if (!(serverStatus.state === "starting" && serverStatus.active === name)) {
      const ok = await startBackend(name);
      if (!ok) return false;
    }
    for (let i = 0; i < 180; i++) {
      await new Promise((r) => setTimeout(r, 500));
      await pollStatus();
      if (serverStatus.state === "ready" && serverStatus.active === name) return true;
      if (serverStatus.state === "error" || serverStatus.state === "stopped") {
        toast(serverStatus.error || "Backend stopped", "err");
        return false;
      }
    }
    toast("Timed out waiting for backend", "err");
    return false;
  }

  /* ====================================================================== */
  /* Chat Completion Streaming                                              */
  /* ====================================================================== */
  function buildPayload(chat) {
    const g = state.gen;
    const messages = [];
    if (chat.systemPrompt && chat.systemPrompt.trim()) {
      messages.push({ role: "system", content: chat.systemPrompt.trim() });
    }
    for (const m of chat.messages) {
      const msg = { role: m.role, content: m.content || "" };
      if (m.role === "assistant" && m.reasoning_content) msg.reasoning_content = m.reasoning_content;
      messages.push(msg);
    }
    const payload = {
      messages,
      stream: true,
      return_progress: true,
      reasoning_effort: g.effort || "off",
      chat_template_kwargs: { preserve_thinking: !!g.preserveThinking },
      temperature: Number(g.temp),
      top_k: Number(g.topK),
      top_p: Number(g.topP),
      min_p: Number(g.minP),
      repeat_penalty: Number(g.repPen),
      repeat_last_n: Number(g.repLastN),
      presence_penalty: Number(g.presPen),
      frequency_penalty: Number(g.freqPen),
    };
    if (Number(g.maxTokens) > 0) payload.max_tokens = Number(g.maxTokens);
    if (Number(g.budget) >= 0) payload.reasoning_budget_tokens = Number(g.budget);
    if (g.budgetMsg && g.budgetMsg.trim()) payload.reasoning_budget_message = g.budgetMsg;
    if (Number(g.seed) >= 0) payload.seed = Number(g.seed);
    const stops = (g.stop || "").split("\n").map((s) => s.replace(/\r$/, "")).filter(Boolean);
    if (stops.length) payload.stop = stops;
    return payload;
  }

  function setGenerating(on) {
    generating = on;
    $("btnSend").disabled = on;
    $("btnGenerate").disabled = on;
    $("btnStop").hidden = !on;
    if (!on) $("progressBar").hidden = true;
  }

  async function sendChat() {
    if (generating) return;
    const text = $("composerInput").value;
    if (!text.trim()) return;
    editingMsgId = null;
    const chat = activeChat();
    chat.messages.push({ id: uid(), role: "user", content: text });
    if (chat.messages.length === 1 && chat.title === "New chat") {
      chat.title = text.trim().slice(0, 42);
    }
    $("composerInput").value = "";
    autoResize();
    chat.updatedAt = Date.now();
    saveState(); renderChatList(); renderMessages(true);
    await generateReply();
  }

  async function generateReply() {
    if (generating) return;
    editingMsgId = null;
    const chat = activeChat();
    if (!chat.messages.length) { toast("Add a message first", "err"); return; }

    setGenerating(true);
    const ok = await ensureReady(state.selectedBackend);
    if (!ok) { setGenerating(false); return; }

    const assistantMsg = {
      id: uid(),
      role: "assistant",
      content: "",
      reasoning_content: "",
      backend: state.selectedBackend,
      effort: state.gen.effort,
      streaming: true,
      _thinkOpen: true,
    };
    const payload = buildPayload(chat);
    chat.messages.push(assistantMsg);
    renderMessages(true);

    abortCtrl = new AbortController();
    const t0 = performance.now();
    let collapsedOnce = false;
    let aborted = false;
    try {
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: abortCtrl.signal,
      });
      if (!resp.ok) {
        const errText = await resp.text();
        let errMsg = `HTTP ${resp.status}`;
        try { errMsg = JSON.parse(errText).error?.message || errMsg; } catch (_) {}
        throw new Error(errMsg);
      }

      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let rafPending = false;
      const scheduleRender = () => {
        if (rafPending) return;
        rafPending = true;
        requestAnimationFrame(() => { rafPending = false; updateStreamingMessage(assistantMsg); });
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) !== -1) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const dataStr = line.slice(5).trim();
          if (!dataStr || dataStr === "[DONE]") continue;
          let obj;
          try { obj = JSON.parse(dataStr); } catch (_) { continue; }
          if (obj.prompt_progress) {
            const pp = obj.prompt_progress;
            $("progressBar").hidden = false;
            const pct = pp.total ? Math.min(100, Math.round((pp.processed / pp.total) * 100)) : 0;
            $("progressFill").style.width = pct + "%";
            $("progressLabel").textContent = pp.cache ? `Prefilling (${pp.cache} cached)…` : "Prefilling…";
            $("progressCount").textContent = `${pp.processed} / ${pp.total}`;
          }
          const delta = obj.choices?.[0]?.delta;
          if (delta) {
            if (delta.reasoning_content) {
              $("progressBar").hidden = true;
              assistantMsg.reasoning_content += delta.reasoning_content;
              scheduleRender();
            }
            if (delta.content) {
              $("progressBar").hidden = true;
              if (state.gen.autoCollapse && !collapsedOnce && assistantMsg.reasoning_content) {
                assistantMsg._thinkOpen = false;
                collapsedOnce = true;
              }
              assistantMsg.content += delta.content;
              scheduleRender();
            }
          }
          if (obj.timings) assistantMsg.timings = obj.timings;
        }
      }
    } catch (e) {
      if (e.name === "AbortError") {
        aborted = true;
      } else {
        toast(e.message || "Generation failed", "err");
        if (!assistantMsg.content && !assistantMsg.reasoning_content) {
          assistantMsg.content = `*[Error: ${e.message}]*`;
        }
      }
    } finally {
      assistantMsg.streaming = false;
      assistantMsg.elapsedMs = performance.now() - t0;
      if (state.gen.autoCollapse && assistantMsg.content) assistantMsg._thinkOpen = false;
      if (aborted && !assistantMsg.content && !assistantMsg.reasoning_content) {
        chat.messages = chat.messages.filter((x) => x.id !== assistantMsg.id);
      }
      abortCtrl = null;
      setGenerating(false);
      chat.updatedAt = Date.now();
      saveState();
      renderMessages();
      renderStatus();
    }
  }

  function stopGeneration() {
    if (abortCtrl) abortCtrl.abort();
    fetch("/api/abort", { method: "POST" }).catch(() => {});
  }

  function autoResize() {
    const ta = $("composerInput");
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 220) + "px";
  }

  /* ====================================================================== */
  /* Logs Modal                                                             */
  /* ====================================================================== */
  async function loadLogs() {
    try {
      const r = await fetch("/api/logs?n=300");
      const data = await r.json();
      const body = $("logsBody");
      body.textContent = (data.lines || []).join("\n") || "No logs yet.";
      body.scrollTop = body.scrollHeight;
    } catch (_) {}
  }

  /* ====================================================================== */
  /* Bindings                                                               */
  /* ====================================================================== */
  function bindEvents() {
    const openNewChat = () => {
      editingMsgId = null;
      const c = makeChat(); state.chats.unshift(c); state.activeChatId = c.id;
      saveState(); renderAll(); $("composerInput").focus();
    };
    $("btnNewChat").addEventListener("click", openNewChat);
    $("chatSearch").addEventListener("input", renderChatList);
    $("chatTitle").addEventListener("change", () => {
      activeChat().title = $("chatTitle").value.trim() || "Untitled";
      activeChat().updatedAt = Date.now();
      saveState(); renderChatList();
    });
    $("sysPrompt").addEventListener("input", () => {
      activeChat().systemPrompt = $("sysPrompt").value;
      $("sysPreview").textContent = $("sysPrompt").value ? $("sysPrompt").value.slice(0, 80) : "None";
      saveState();
    });

    $("btnToggleSidebar").addEventListener("click", () => { state.ui.sidebarOpen = !state.ui.sidebarOpen; saveState(); applyLayout(); });
    $("btnToggleSettings").addEventListener("click", () => { state.ui.settingsOpen = !state.ui.settingsOpen; saveState(); applyLayout(); });
    $("drawerBackdrop").addEventListener("click", () => {
      state.ui.sidebarOpen = false; state.ui.settingsOpen = false; saveState(); applyLayout();
    });
    window.addEventListener("resize", applyLayout);
    $("btnTheme").addEventListener("click", () => {
      state.ui.theme = state.ui.theme === "dark" ? "light" : "dark";
      saveState(); applyLayout();
    });

    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => { state.ui.tab = b.dataset.tab; saveState(); applyLayout(); });
    });

    // Backend toggle
    document.querySelectorAll("#backendToggle .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        const target = b.dataset.backend;
        if (generating) { toast("Stop generation before switching backends", "err"); return; }
        if (serverStatus.active === target && (serverStatus.state === "ready" || serverStatus.state === "starting")) {
          if (state.selectedBackend !== target) {
            state.selectedBackend = target;
            saveState(); renderEngineForm(); renderStatus();
          }
          return;
        }
        startBackend(target);
      });
    });
    const openLogs = () => {
      $("logsModal").hidden = false; loadLogs();
      if (!logsTimer) logsTimer = setInterval(loadLogs, 1500);
    };
    $("statusPill").addEventListener("click", openLogs);
    $("btnBackendPower").addEventListener("click", () => {
      if (serverStatus.state === "ready" || serverStatus.state === "starting") stopBackend();
      else startBackend(state.selectedBackend);
    });

    // Composer
    $("composerInput").addEventListener("input", autoResize);
    $("composerInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); }
    });
    $("btnSend").addEventListener("click", sendChat);
    $("btnStop").addEventListener("click", stopGeneration);
    $("btnGenerate").addEventListener("click", generateReply);
    $("btnAddHistory").addEventListener("click", () => {
      const txt = $("composerInput").value;
      if (!txt.trim()) return;
      const role = $("addRole").value;
      const chat = activeChat();
      chat.messages.push({ id: uid(), role, content: txt });
      if (role === "user" && chat.messages.length === 1 && chat.title === "New chat") {
        chat.title = txt.trim().slice(0, 42);
      }
      chat.updatedAt = Date.now();
      $("composerInput").value = "";
      autoResize();
      saveState(); renderChatList(); renderMessages(true);
      toast(`Added ${role} message`, "ok");
    });

    // Quick Effort Pills
    document.querySelectorAll("#effortPills .pill-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.gen.effort = b.dataset.effort;
        saveState(); renderGenSettings();
      });
    });

    const parseNumSafe = (raw) => {
      const t = String(raw).trim();
      if (t === "" || t === "-" || t === "." || t === "-.") return null;
      const v = Number(t);
      return Number.isFinite(v) ? v : null;
    };

    // Generation settings bindings
    const bindGen = (id, key, mode = "str") => {
      const el = $(id);
      const handler = () => {
        if (mode === "bool") {
          state.gen[key] = el.checked;
        } else if (mode === "num") {
          const v = parseNumSafe(el.value);
          if (v === null) return;
          state.gen[key] = v;
          if (key === "temp") {
            if (id !== "s_temp") $("s_temp").value = v;
            if (id !== "s_temp_n") $("s_temp_n").value = v;
          }
        } else {
          state.gen[key] = el.value;
          if (key === "effort") renderGenSettings();
        }
        saveState();
      };
      el.addEventListener("input", handler);
      if (el.tagName === "SELECT" || el.type === "checkbox") el.addEventListener("change", handler);
      if (mode === "num") {
        el.addEventListener("blur", () => {
          if (parseNumSafe(el.value) === null) el.value = state.gen[key];
        });
      }
    };
    bindGen("s_effort", "effort");
    bindGen("s_budget", "budget", "num");
    bindGen("s_budgetMsg", "budgetMsg");
    bindGen("s_preserveThinking", "preserveThinking", "bool");
    bindGen("s_autoCollapse", "autoCollapse", "bool");
    bindGen("s_maxTokens", "maxTokens", "num");
    bindGen("s_temp", "temp", "num");
    bindGen("s_temp_n", "temp", "num");
    bindGen("s_topK", "topK", "num");
    bindGen("s_topP", "topP", "num");
    bindGen("s_minP", "minP", "num");
    bindGen("s_seed", "seed", "num");
    bindGen("s_repPen", "repPen", "num");
    bindGen("s_repLastN", "repLastN", "num");
    bindGen("s_presPen", "presPen", "num");
    bindGen("s_freqPen", "freqPen", "num");
    bindGen("s_stop", "stop");

    document.querySelectorAll("[data-preset]").forEach((b) => {
      b.addEventListener("click", () => {
        Object.assign(state.gen, PRESETS[b.dataset.preset]);
        saveState(); renderGenSettings();
        toast(`Preset: ${b.textContent}`);
      });
    });
    $("btnResetGen").addEventListener("click", () => {
      state.gen = { ...DEFAULT_GEN };
      saveState(); renderGenSettings();
      toast("Generation settings reset");
    });

    // Engine settings bindings (never call renderEngineForm on input!)
    const bindEng = (id, backend, key, mode = "str") => {
      const el = $(id);
      const handler = () => {
        const target = backend || state.selectedBackend;
        if (!engineDraft[target]) engineDraft[target] = {};
        if (mode === "bool") {
          engineDraft[target][key] = el.checked;
        } else if (mode === "num") {
          const v = parseNumSafe(el.value);
          if (v === null) return;
          engineDraft[target][key] = v;
        } else {
          engineDraft[target][key] = el.value;
        }
        updateEngineMeta();
      };
      el.addEventListener("input", handler);
      if (el.tagName === "SELECT" || el.type === "checkbox") el.addEventListener("change", handler);
      if (mode === "num") {
        el.addEventListener("blur", () => {
          const target = backend || state.selectedBackend;
          if (parseNumSafe(el.value) === null) el.value = engineDraft[target]?.[key] ?? "";
        });
      }
    };
    bindEng("e_model", null, "model");
    bindEng("e_threads", null, "threads", "num");
    bindEng("e_ctx", null, "ctx", "num");
    bindEng("ef_mtp", "fast", "mtp", "bool");
    bindEng("ef_ple_pread", "fast", "ple_pread", "bool");
    bindEng("ef_prefetch", "fast", "prefetch", "bool");
    bindEng("ef_warm_dense", "fast", "warm_dense", "bool");
    bindEng("ef_snapshots", "fast", "snapshots", "num");
    bindEng("ef_extra", "fast", "extra");
    bindEng("el_batch", "llama", "batch", "num");
    bindEng("el_ubatch", "llama", "ubatch", "num");
    bindEng("el_fa", "llama", "flash_attn");
    bindEng("el_cache_ram", "llama", "cache_ram", "num");
    bindEng("el_load_mode", "llama", "load_mode");
    bindEng("el_lazy_mode", "llama", "lazy_mode");
    bindEng("el_extra", "llama", "extra");

    $("btnApplyEngine").addEventListener("click", () => startBackend(state.selectedBackend));
    $("btnResetKV").addEventListener("click", async () => {
      const r = await fetch("/reset", { method: "POST" });
      toast(r.ok ? "KV cache reset" : "Reset failed", r.ok ? "ok" : "err");
    });

    // Export / Import
    $("btnExport").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(state.chats, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `fast_llama_chats_${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
    });
    $("btnImport").addEventListener("click", () => $("importFile").click());
    $("importFile").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      try {
        const data = JSON.parse(await file.text());
        const arr = Array.isArray(data) ? data : data.chats;
        if (!Array.isArray(arr)) throw new Error("Expected array of chats");
        for (const c of arr) {
          if (c && Array.isArray(c.messages)) state.chats.unshift({ ...c, id: uid() });
        }
        saveState(); renderAll();
        toast(`Imported ${arr.length} chat(s)`, "ok");
      } catch (err) {
        toast("Import failed: " + err.message, "err");
      }
      e.target.value = "";
    });

    // Logs Modal
    $("btnLogs").addEventListener("click", openLogs);
    const closeLogs = () => { $("logsModal").hidden = true; clearInterval(logsTimer); logsTimer = null; };
    $("btnCloseLogs").addEventListener("click", closeLogs);
    $("logsModal").addEventListener("click", (e) => { if (e.target === $("logsModal")) closeLogs(); });
    $("btnRefreshLogs").addEventListener("click", loadLogs);
    $("btnCopyLogs").addEventListener("click", () => {
      navigator.clipboard?.writeText($("logsBody").textContent).then(() => toast("Logs copied", "ok"));
    });

    // Global keyboard shortcuts
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openNewChat();
      } else if (e.key === "Escape") {
        if (!$("logsModal").hidden) closeLogs();
        else if (editingMsgId) { editingMsgId = null; renderMessages(); }
      }
    });
  }

  /* ====================================================================== */
  /* Boot                                                                   */
  /* ====================================================================== */
  bindEvents();
  renderAll();
  fetchDefaults().then(pollStatus);
  setInterval(pollStatus, 2000);
})();
