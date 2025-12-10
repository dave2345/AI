// static/js/main.js
document.addEventListener("DOMContentLoaded", () => {
  const chatWindow = document.getElementById("chatWindow");
  const userInput = document.getElementById("userInput");
  const submitBtn = document.getElementById("submitBtn");
  const clearBtn = document.getElementById("clearBtn");
  const modeSelect = document.getElementById("modeSelect");
  const memoryCountEl = document.getElementById("memoryCount");

  const teachFileBtn = document.getElementById("teachFileBtn");
  const teachFileInput = document.getElementById("teachFileInput");
  const learnUrlBtn = document.getElementById("learnUrlBtn");
  const urlInput = document.getElementById("urlInput");
  const viewMemoryBtn = document.getElementById("viewMemoryBtn");
  const conversationsBtn = document.getElementById("conversationsBtn");

  const newConvBtn = document.getElementById("newConvBtn");
  const saveConvBtn = document.getElementById("saveConvBtn");
  const loadConvBtn = document.getElementById("loadConvBtn");
  const deleteConvBtn = document.getElementById("deleteConvBtn");

  let conversation = []; // {role, content}
  let currentConvId = null;

  function appendMessage(role, text) {
    const el = document.createElement("div");
    el.classList.add("p-3", "rounded");
    if (role === "user") {
      el.classList.add("bg-gray-700", "text-blue-200");
      el.innerHTML = `<strong>You</strong>: ${escapeHtml(text)}`;
    } else if (role === "ai") {
      el.classList.add("bg-gray-700", "text-green-200");
      el.innerHTML = `<strong>Broken AI</strong>: ${escapeHtml(text)}`;
    } else {
      el.classList.add("bg-gray-700", "text-yellow-200");
      el.innerHTML = `<strong>System</strong>: ${escapeHtml(text)}`;
    }
    chatWindow.appendChild(el);
    chatWindow.scrollTop = chatWindow.scrollHeight;
  }

  function escapeHtml(s) {
    return s?.toString().replaceAll("<","&lt;").replaceAll(">","&gt;") ?? "";
  }

  async function apiPostJson(path, body) {
    const res = await fetch(path, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)
    });
    return res.json();
  }

  submitBtn.addEventListener("click", async () => {
    const text = userInput.value.trim();
    if (!text) return;
    if (modeSelect.value === "teach") {
      // teach text
      appendMessage("system", "Teaching...");
      const res = await apiPostJson("/api/teach_text", {text});
      if (res.error) {
        appendMessage("system", res.error);
      } else {
        appendMessage("system", res.message || "Taught.");
        memoryCountEl.textContent = res.memory_count ?? memoryCountEl.textContent;
      }
      userInput.value = "";
      return;
    }

    // Ask mode
    appendMessage("user", text);
    conversation.push({role: "user", content: text});
    userInput.value = "";
    appendMessage("system", "Thinking...");

    const payload = {query: text, history: conversation};
    const resp = await fetch("/api/ask", {
      method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(payload)
    });
    const data = await resp.json();
    // remove last "Thinking..." system message
    const sysIdx = Array.from(chatWindow.children).findIndex(c => c.textContent?.includes("Thinking..."));
    if (sysIdx >= 0) chatWindow.children[sysIdx].remove();

    if (data.error) {
      appendMessage("system", data.error);
    } else {
      const answer = data.response || "[no response]";
      appendMessage("ai", answer);
      conversation.push({role: "ai", content: answer});
    }
  });

  clearBtn.addEventListener("click", () => {
    userInput.value = "";
  });

  // Teach from file
  teachFileBtn.addEventListener("click", () => teachFileInput.click());
  teachFileInput.addEventListener("change", async (ev) => {
    const f = ev.target.files[0];
    if (!f) return;
    const form = new FormData();
    form.append("file", f);
    appendMessage("system", `Uploading ${f.name}...`);
    const res = await fetch("/api/teach_file", {method:"POST", body: form});
    const data = await res.json();
    if (data.error) appendMessage("system", data.error);
    else {
      appendMessage("system", data.message || "File taught");
      memoryCountEl.textContent = data.memory_count ?? memoryCountEl.textContent;
    }
  });

  // Learn from URL UI toggle + flow
  learnUrlBtn.addEventListener("click", async () => {
    if (urlInput.classList.contains("hidden")) {
      urlInput.classList.remove("hidden");
      urlInput.focus();
      return;
    }
    const url = urlInput.value.trim();
    if (!url) return;
    appendMessage("system", `Fetching ${url} ...`);
    const res = await apiPostJson("/api/learn_url", {url});
    if (res.error) appendMessage("system", res.error);
    else {
      appendMessage("system", res.message || "Learned from URL");
      memoryCountEl.textContent = res.memory_count ?? memoryCountEl.textContent;
    }
    urlInput.value = "";
    urlInput.classList.add("hidden");
  });

  // View memory: open modal
  viewMemoryBtn.addEventListener("click", async () => {
    const res = await fetch("/api/memory?limit=200");
    const data = await res.json();
    openModal("Memory Items", `<pre class="whitespace-pre-wrap text-sm">${escapeHtml((data.items||[]).join("\n\n"))}</pre>`);
  });

  // Conversations list
  conversationsBtn.addEventListener("click", async () => {
    const res = await fetch("/api/conversations");
    const data = await res.json();
    const lines = (data.conversations||[]).map(c => `${c.id} — ${c.created_at}`).join("\n");
    openModal("Conversations", `<pre class="whitespace-pre-wrap text-sm">${escapeHtml(lines)}</pre>`);
  });

  // Conversation control
  newConvBtn.addEventListener("click", () => {
    conversation = [];
    currentConvId = null;
    chatWindow.innerHTML = "";
    appendMessage("system", "New conversation started");
  });

  saveConvBtn.addEventListener("click", async () => {
    if (!conversation.length) { appendMessage("system","No messages to save"); return; }
    const res = await apiPostJson("/api/conversations", {messages: conversation, id: currentConvId});
    if (res.id) {
      currentConvId = res.id;
      appendMessage("system", `Saved conversation ${res.id}`);
    } else appendMessage("system","Failed to save");
  });

  loadConvBtn.addEventListener("click", async () => {
    const res = await fetch("/api/conversations");
    const data = await res.json();
    const convs = data.conversations || [];
    if (!convs.length) { appendMessage("system","No saved conversations"); return; }
    const list = convs.map((c,i) => `${i+1}. ${c.id} — ${c.created_at}`).join("\n");
    const choice = prompt("Pick conversation number to load:\n\n" + list);
    const idx = parseInt(choice)-1;
    if (isNaN(idx) || idx<0 || idx>=convs.length) { appendMessage("system","Invalid selection"); return; }
    const id = convs[idx].id;
    const loaded = await (await fetch(`/api/load_conversation/${id}`)).json();
    if (loaded.messages) {
      conversation = loaded.messages;
      chatWindow.innerHTML = "";
      conversation.forEach(m => appendMessage(m.role, m.content));
      currentConvId = id;
      appendMessage("system", `Loaded ${id}`);
    } else {
      appendMessage("system","Failed to load");
    }
  });

  deleteConvBtn.addEventListener("click", async () => {
    const res = await fetch("/api/conversations");
    const data = await res.json();
    const convs = data.conversations || [];
    if (!convs.length) { appendMessage("system","No saved conversations"); return; }
    const list = convs.map((c,i) => `${i+1}. ${c.id} — ${c.created_at}`).join("\n");
    const choice = prompt("Pick conversation number to delete:\n\n" + list);
    const idx = parseInt(choice)-1;
    if (isNaN(idx) || idx<0 || idx>=convs.length) { appendMessage("system","Invalid selection"); return; }
    const id = convs[idx].id;
    const delRes = await fetch("/api/conversations", {
      method: "DELETE", headers: {"Content-Type":"application/json"}, body: JSON.stringify({id})
    });
    const delData = await delRes.json();
    if (delData.message) appendMessage("system", delData.message);
    else appendMessage("system", delData.error || "Delete failed");
  });

  // Check Ollama
  document.getElementById("checkOllamaBtn").addEventListener("click", async () => {
    appendMessage("system", "Checking Ollama...");
    const res = await fetch("/api/check_ollama");
    const data = await res.json();
    appendMessage("system", JSON.stringify(data).slice(0, 400));
  });

  // Export conversation
  document.getElementById("exportBtn").addEventListener("click", async () => {
    if (!conversation.length) { appendMessage("system","No conversation to export"); return; }
    const res = await fetch("/api/export_conversation", {
      method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({messages: conversation})
    });
    if (!res.ok) { const e = await res.json(); appendMessage("system", "Export failed: " + JSON.stringify(e)); return; }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "conversation.txt";
    a.click();
    URL.revokeObjectURL(url);
  });

  // Modal utilities
  const modal = document.getElementById("modal");
  const modalTitle = document.getElementById("modalTitle");
  const modalBody = document.getElementById("modalBody");
  document.getElementById("modalClose").addEventListener("click", closeModal);

  function openModal(title, html) {
    modalTitle.textContent = title;
    modalBody.innerHTML = html;
    modal.classList.remove("hidden");
    modal.classList.add("flex");
  }
  function closeModal() {
    modal.classList.add("hidden");
    modal.classList.remove("flex");
  }
});
