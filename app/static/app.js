const STORAGE_KEY = "mediqwen.conversations.v1";
const SETTINGS_KEY = "mediqwen.settings.v1";

const elements = {
  conversationList: document.querySelector("#conversationList"),
  conversationTitle: document.querySelector("#conversationTitle"),
  newChatButton: document.querySelector("#newChatButton"),
  deleteChatButton: document.querySelector("#deleteChatButton"),
  modelSelect: document.querySelector("#modelSelect"),
  ragToggle: document.querySelector("#ragToggle"),
  modelStatusDot: document.querySelector("#modelStatusDot"),
  chatScroll: document.querySelector("#chatScroll"),
  emptyState: document.querySelector("#emptyState"),
  messageList: document.querySelector("#messageList"),
  chatForm: document.querySelector("#chatForm"),
  messageInput: document.querySelector("#messageInput"),
  sendButton: document.querySelector("#sendButton"),
  generationNote: document.querySelector("#generationNote"),
  settingsButton: document.querySelector("#settingsButton"),
  settingsDialog: document.querySelector("#settingsDialog"),
  temperatureRange: document.querySelector("#temperatureRange"),
  temperatureValue: document.querySelector("#temperatureValue"),
  maxTokensRange: document.querySelector("#maxTokensRange"),
  maxTokensValue: document.querySelector("#maxTokensValue"),
  resetSettings: document.querySelector("#resetSettings"),
  dismissBanner: document.querySelector("#dismissBanner"),
  safetyBanner: document.querySelector("#safetyBanner"),
  toast: document.querySelector("#toast"),
  menuButton: document.querySelector("#menuButton"),
  sidebar: document.querySelector("#sidebar"),
  sidebarBackdrop: document.querySelector("#sidebarBackdrop"),
};

const defaultSettings = { temperature: 0.3, maxNewTokens: 512, useRag: true };
const state = {
  models: [],
  loadedModel: null,
  conversations: loadStoredConversations(),
  activeId: null,
  generating: false,
  abortController: null,
  settings: loadStoredSettings(),
};

function newConversation() {
  return {
    id: crypto.randomUUID
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    title: "新的健康咨询",
    createdAt: Date.now(),
    messages: [],
  };
}

function loadStoredConversations() {
  try {
    const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    if (Array.isArray(stored) && stored.length) {
      return stored.slice(0, 30);
    }
  } catch {
    // Corrupt local data should not prevent the application from opening.
  }
  return [newConversation()];
}

function loadStoredSettings() {
  try {
    const stored = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    return {
      temperature: Number.isFinite(stored.temperature)
        ? stored.temperature
        : defaultSettings.temperature,
      maxNewTokens: Number.isFinite(stored.maxNewTokens)
        ? stored.maxNewTokens
        : defaultSettings.maxNewTokens,
      useRag:
        typeof stored.useRag === "boolean" ? stored.useRag : defaultSettings.useRag,
    };
  } catch {
    return { ...defaultSettings };
  }
}

function persistConversations() {
  const recent = state.conversations.slice(0, 30);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(recent));
}

function activeConversation() {
  return state.conversations.find((item) => item.id === state.activeId);
}

function displayTitle(conversation) {
  return conversation.title || "新的健康咨询";
}

function renderConversationList() {
  elements.conversationList.replaceChildren();
  state.conversations.forEach((conversation) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `conversation-item${
      conversation.id === state.activeId ? " active" : ""
    }`;
    const label = document.createElement("span");
    label.textContent = displayTitle(conversation);
    button.append(label);
    button.addEventListener("click", () => {
      if (state.generating) return;
      state.activeId = conversation.id;
      renderAll();
      closeSidebar();
    });
    elements.conversationList.append(button);
  });
}

function renderAll() {
  const conversation = activeConversation();
  if (!conversation) return;
  elements.conversationTitle.textContent = displayTitle(conversation);
  elements.emptyState.hidden = conversation.messages.length > 0;
  elements.messageList.replaceChildren();
  elements.messageList.hidden = conversation.messages.length === 0;

  conversation.messages.forEach((message) => {
    elements.messageList.append(createMessageElement(message));
  });
  renderConversationList();
  scrollToBottom(false);
}

function createMessageElement(message) {
  const row = document.createElement("article");
  row.className = `message-row ${message.role}${
    message.error ? " error" : ""
  }`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = message.role === "user" ? "我" : "M";
  avatar.setAttribute("aria-hidden", "true");

  const body = document.createElement("div");
  body.className = "message-body";
  const meta = document.createElement("div");
  meta.className = "message-meta";
  const name = document.createElement("strong");
  name.textContent = message.role === "user" ? "你" : "MediQwen";
  meta.append(name);
  if (message.pending) {
    const pending = document.createElement("span");
    pending.className = "message-pending";
    pending.textContent = "正在生成，完成后显示";
    meta.append(pending);
  }

  const text = document.createElement("p");
  text.className = "message-text";
  if (message.pending && !message.content) {
    const typing = document.createElement("span");
    typing.className = "typing-state";
    typing.setAttribute("aria-label", "模型正在生成回答");
    typing.innerHTML = "<i></i><i></i><i></i>";
    text.append(typing);
  } else {
    text.textContent = renderableMessageContent(message);
  }
  body.append(meta, text);
  if (message.citations?.length) {
    body.append(createCitationsElement(message.citations));
  }
  row.append(avatar, body);
  return row;
}

function createCitationsElement(citations) {
  const section = document.createElement("details");
  section.className = "message-citations";
  const summary = document.createElement("summary");
  summary.textContent = `引用来源（${citations.length}）`;
  section.append(summary);
  citations.forEach((citation, index) => {
    const card = document.createElement("div");
    card.className = "citation-card";
    const title = document.createElement("strong");
    title.textContent = `[${index + 1}] ${citation.question || "医疗回答"}`;
    const meta = document.createElement("small");
    const channels = citation.retrieval_channels?.length
      ? citation.retrieval_channels.join(" + ")
      : "dense";
    meta.textContent = `answer_id=${citation.answer_id || "-"} · ${channels} · score=${Number(
      citation.score || 0,
    ).toFixed(4)}`;
    const text = document.createElement("p");
    text.textContent = citation.answer || citation.text || "";
    card.append(title, meta, text);
    section.append(card);
  });
  return section;
}

function addMessageElement(message) {
  elements.emptyState.hidden = true;
  elements.messageList.hidden = false;
  const node = createMessageElement(message);
  elements.messageList.append(node);
  scrollToBottom(true);
  return node;
}

function stripPromptEcho(content) {
  let text = (content || "")
    .replace(/&#x20;|&nbsp;/gi, " ")
    .replace(/^\s+/, "");
  if (/^用户问题\s*[:：]/.test(text)) {
    const answerMatch = text.match(/(?:^|\n)\s*(?:回答|答复)\s*[:：]\s*/);
    if (answerMatch) {
      text = text.slice(answerMatch.index + answerMatch[0].length);
    } else {
      text = text
        .replace(/^用户问题\s*[:：][^\n]*\n?/, "")
        .replace(/^\s*(?:回答|答复)\s*[:：]\s*/, "");
    }
  } else {
    text = text.replace(/^\s*(?:回答|答复)\s*[:：]\s*/, "");
  }
  return text.trimStart();
}

function renderableMessageContent(message) {
  if (message.role !== "assistant") {
    return message.content || "";
  }
  const cleaned = stripPromptEcho(message.content)
    .replace(/[ \t]*\[\d+\][ \t]*/g, " ")
    .replace(/[ \t]{2,}/g, " ")
    .replace(/[ \t]+([，。！？；：,.!?;:])/g, "$1")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  if (!cleaned && !message.pending && (message.content || "").trim()) {
    return "模型未返回有效作答，请查看下方引用来源。";
  }
  return cleaned;
}

async function loadModels() {
  try {
    const response = await fetch("/api/models");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    state.models = data.models;
    state.loadedModel = data.loaded_model;
    elements.modelSelect.replaceChildren();
    data.models.forEach((model) => {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = `${model.display_name}${model.available ? "" : "（未就绪）"}`;
      elements.modelSelect.append(option);
    });
    const remembered = localStorage.getItem("mediqwen.model");
    const preferred = data.models.find((model) => model.id === remembered)
      ? remembered
      : data.default_model;
    elements.modelSelect.value = preferred;
    updateModelStatus(preferred);
  } catch (error) {
    showToast(`无法读取模型列表：${error.message}`);
  }
}

function selectedModel() {
  return state.models.find((model) => model.id === elements.modelSelect.value);
}

function updateModelStatus(modelId, override = null) {
  const model = state.models.find((item) => item.id === modelId);
  const ready = override === "loading" ? false : Boolean(model?.available);
  elements.modelStatusDot.className = `model-status-dot${
    override === "loading" ? " loading" : ready ? " ready" : ""
  }`;
  if (override === "loading") {
    elements.generationNote.textContent = `正在加载 ${model?.display_name || "模型"}…`;
  } else if (!model?.available) {
    elements.generationNote.textContent =
      "模型权重尚未就绪，请先下载模型或修改 config/models.yaml。";
  } else if (state.loadedModel === modelId) {
    elements.generationNote.textContent = `${model.display_name} 已加载，可以开始对话。`;
  } else {
    elements.generationNote.textContent = "首次回复时会按需加载所选模型。";
  }
}

async function switchModel(modelId) {
  const model = state.models.find((item) => item.id === modelId);
  if (!model) return false;
  if (!model.available) {
    showToast("该模型权重尚未就绪，请查看 README 的下载与部署说明。");
    return false;
  }
  if (state.loadedModel === modelId) {
    updateModelStatus(modelId);
    return true;
  }

  updateModelStatus(modelId, "loading");
  elements.modelSelect.disabled = true;
  try {
    const response = await fetch("/api/models/switch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
    state.loadedModel = modelId;
    localStorage.setItem("mediqwen.model", modelId);
    showToast(`${model.display_name} 已加载`);
    updateModelStatus(modelId);
    return true;
  } catch (error) {
    showToast(`模型加载失败：${error.message}`);
    const previous = state.loadedModel || state.models.find((item) => item.available)?.id;
    if (previous) elements.modelSelect.value = previous;
    updateModelStatus(elements.modelSelect.value);
    return false;
  } finally {
    elements.modelSelect.disabled = false;
  }
}

async function sendMessage(text) {
  const cleanText = text.trim();
  if (!cleanText || state.generating) return;
  const conversation = activeConversation();
  if (!conversation) return;

  closeSidebar();
  const modelId = elements.modelSelect.value;
  const userMessage = {
    role: "user",
    content: cleanText,
    createdAt: Date.now(),
  };
  conversation.messages.push(userMessage);
  if (conversation.messages.length === 1) {
    conversation.title = cleanText.slice(0, 22) || "新的健康咨询";
    elements.conversationTitle.textContent = conversation.title;
  }
  persistConversations();

  elements.messageInput.value = "";
  resizeTextarea();
  elements.conversationTitle.textContent = conversation.title;
  elements.emptyState.hidden = true;
  elements.messageList.hidden = false;
  elements.messageList.append(createMessageElement(userMessage));
  renderConversationList();
  scrollToBottom(true);

  const apiMessages = conversation.messages
    .filter((message) => !message.error && message.role !== "system")
    .map(({ role, content }) => ({ role, content }));
  const assistantMessage = {
    role: "assistant",
    content: "",
    pending: true,
    createdAt: Date.now(),
  };
  conversation.messages.push(assistantMessage);
  let pendingNode = addMessageElement(assistantMessage);
  let completed = false;
  setGenerating(true);

  state.abortController = new AbortController();
  try {
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortController.signal,
      body: JSON.stringify({
        model_id: modelId,
        messages: apiMessages,
        temperature: state.settings.temperature,
        max_new_tokens: state.settings.maxNewTokens,
        use_rag: state.settings.useRag,
      }),
    });
    if (!response.ok) {
      const contentType = response.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        const payload = await response.json();
        throw new Error(payload.detail || `HTTP ${response.status}`);
      }
      throw new Error(`HTTP ${response.status}`);
    }

    await readNdjson(response, (event) => {
      if (event.type === "delta") {
        assistantMessage.content += event.content || "";
      } else if (event.type === "sources") {
        assistantMessage.citations = event.citations || [];
      } else if (event.type === "done") {
        state.loadedModel = event.model || modelId;
        if (event.used_citation_ids) {
          assistantMessage.usedCitationIds = event.used_citation_ids;
        }
        completed = true;
        assistantMessage.pending = false;
      } else if (event.type === "error") {
        throw new Error(event.message || "模型输出失败");
      }
    });
    if (!completed) {
      throw new Error("连接在回复完成前中断");
    }
    assistantMessage.pending = false;
    if (!assistantMessage.content.trim()) {
      assistantMessage.content = "模型未返回有效内容，请重试或缩短问题。";
      assistantMessage.error = true;
    }
  } catch (error) {
    assistantMessage.pending = false;
    if (error.name === "AbortError") {
      assistantMessage.content = "[已停止生成]";
    } else {
      assistantMessage.error = true;
      assistantMessage.content = `请求失败：${error.message}`;
      showToast("生成失败，请检查模型是否已就绪或查看后端日志。");
    }
  } finally {
    assistantMessage.pending = false;
    pendingNode = updateAndReturnMessage(assistantMessage, pendingNode);
    state.abortController = null;
    setGenerating(false);
    persistConversations();
    updateModelStatus(elements.modelSelect.value);
    renderConversationList();
  }
}

function updateAndReturnMessage(message, existingNode) {
  if (!existingNode?.isConnected) {
    const node = createMessageElement(message);
    elements.messageList.append(node);
    scrollToBottom(true);
    return node;
  }

  existingNode.classList.toggle("error", Boolean(message.error));

  const meta = existingNode.querySelector(".message-meta");
  let pendingLabel = meta?.querySelector(".message-pending");
  if (message.pending && !pendingLabel && meta) {
    pendingLabel = document.createElement("span");
    pendingLabel.className = "message-pending";
    pendingLabel.textContent = "正在生成，完成后显示";
    meta.append(pendingLabel);
  } else if (!message.pending && pendingLabel) {
    pendingLabel.remove();
  }

  const text = existingNode.querySelector(".message-text");
  if (text) {
    if (message.pending && !message.content) {
      if (!text.querySelector(".typing-state")) {
        const typing = document.createElement("span");
        typing.className = "typing-state";
        typing.setAttribute("aria-label", "模型正在生成回答");
        typing.innerHTML = "<i></i><i></i><i></i>";
        text.replaceChildren(typing);
      }
    } else {
      const renderedContent = renderableMessageContent(message);
      if (text.textContent !== renderedContent) {
        text.textContent = renderedContent;
      }
    }
  }

  if (message.citations?.length) {
    let citations = existingNode.querySelector(".message-citations");
    if (!citations) {
      citations = createCitationsElement(message.citations);
      existingNode.querySelector(".message-body")?.append(citations);
    }
  }

  scrollToBottom(false);
  return existingNode;
}

async function readNdjson(response, onEvent) {
  if (!response.body) throw new Error("浏览器不支持流式响应");
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline = buffer.indexOf("\n");
    while (newline >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (line) onEvent(JSON.parse(line));
      newline = buffer.indexOf("\n");
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) onEvent(JSON.parse(buffer.trim()));
}

function setGenerating(generating) {
  state.generating = generating;
  elements.sendButton.classList.toggle("is-stop", generating);
  elements.sendButton.setAttribute(
    "aria-label",
    generating ? "停止生成" : "发送消息",
  );
  elements.messageInput.disabled = generating;
  if (generating) {
    elements.messageInput.placeholder = "正在生成回复…";
  } else {
    elements.messageInput.placeholder = "描述你的症状、持续时间或想了解的健康问题…";
    elements.messageInput.focus();
  }
}

function stopGeneration() {
  state.abortController?.abort();
}

function resizeTextarea() {
  const input = elements.messageInput;
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
}

function scrollToBottom(smooth) {
  requestAnimationFrame(() => {
    elements.chatScroll.scrollTo({
      top: elements.chatScroll.scrollHeight,
      behavior: smooth ? "smooth" : "auto",
    });
  });
}

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add("show");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => {
    elements.toast.classList.remove("show");
  }, 4000);
}

function updateSettingsUI() {
  elements.temperatureRange.value = String(state.settings.temperature);
  elements.temperatureValue.value = state.settings.temperature.toFixed(1);
  elements.maxTokensRange.value = String(state.settings.maxNewTokens);
  elements.maxTokensValue.value = String(state.settings.maxNewTokens);
  elements.ragToggle.checked = Boolean(state.settings.useRag);
}

function saveSettings() {
  state.settings.temperature = Number(elements.temperatureRange.value);
  state.settings.maxNewTokens = Number(elements.maxTokensRange.value);
  state.settings.useRag = elements.ragToggle.checked;
  elements.temperatureValue.value = state.settings.temperature.toFixed(1);
  elements.maxTokensValue.value = String(state.settings.maxNewTokens);
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
}

function openSidebar() {
  elements.sidebar.classList.add("open");
  elements.sidebarBackdrop.classList.add("open");
}

function closeSidebar() {
  elements.sidebar.classList.remove("open");
  elements.sidebarBackdrop.classList.remove("open");
}

elements.newChatButton.addEventListener("click", () => {
  if (state.generating) return;
  const current = activeConversation();
  if (!current?.messages.length) {
    closeSidebar();
    elements.messageInput.focus();
    return;
  }
  const conversation = newConversation();
  state.conversations.unshift(conversation);
  state.activeId = conversation.id;
  persistConversations();
  renderAll();
  closeSidebar();
  elements.messageInput.focus();
});

elements.deleteChatButton.addEventListener("click", () => {
  if (state.generating) return;
  const index = state.conversations.findIndex((item) => item.id === state.activeId);
  if (index < 0) return;
  state.conversations.splice(index, 1);
  if (!state.conversations.length) state.conversations.push(newConversation());
  state.activeId = state.conversations[Math.min(index, state.conversations.length - 1)].id;
  persistConversations();
  renderAll();
});

elements.chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.generating) {
    stopGeneration();
    return;
  }
  sendMessage(elements.messageInput.value);
});

elements.messageInput.addEventListener("input", resizeTextarea);
elements.messageInput.addEventListener("keydown", (event) => {
  if (
    event.key === "Enter" &&
    !event.shiftKey &&
    !event.isComposing &&
    !state.generating
  ) {
    event.preventDefault();
    elements.chatForm.requestSubmit();
  }
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    elements.messageInput.value = button.dataset.prompt;
    resizeTextarea();
    elements.messageInput.focus();
  });
});

elements.modelSelect.addEventListener("change", async () => {
  if (state.generating) return;
  const target = elements.modelSelect.value;
  await switchModel(target);
});

elements.settingsButton.addEventListener("click", () => {
  updateSettingsUI();
  elements.settingsDialog.showModal();
});

elements.temperatureRange.addEventListener("input", saveSettings);
elements.maxTokensRange.addEventListener("input", saveSettings);
elements.ragToggle.addEventListener("change", saveSettings);

elements.resetSettings.addEventListener("click", () => {
  state.settings = { ...defaultSettings };
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
  updateSettingsUI();
});

elements.dismissBanner.addEventListener("click", () => {
  elements.safetyBanner.classList.add("hidden");
});

elements.menuButton.addEventListener("click", openSidebar);
elements.sidebarBackdrop.addEventListener("click", closeSidebar);

state.activeId = state.conversations[0].id;
updateSettingsUI();
renderAll();
loadModels();
