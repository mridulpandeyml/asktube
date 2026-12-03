// askTube side panel: chat UI with two modes, clickable timestamp citations,
// follow-up history and a configurable backend URL.

const DEFAULT_BASE_URL = "http://127.0.0.1:8000";
const HISTORY_LIMIT = 20; // messages kept for follow-ups (10 turns)

const ERROR_HINTS = {
  gemini_not_configured:
    "Add a real GEMINI_API_KEY to the backend .env and restart it.",
  gemini_overloaded: "The AI model is busy. Try again in a moment.",
  gemini_request_failed: "The AI request failed. Check the backend logs.",
  video_not_indexed:
    "This video has no transcript index yet - it will be indexed on your next question.",
  invalid_video_url: "Could not parse a YouTube video from this page.",
  transcript_not_found: "No transcript is available for this video.",
  youtube_blocked: "YouTube is rate-limiting requests right now. Try again later.",
  youtube_fetch_failed: "Could not fetch the transcript from YouTube.",
  video_unavailable: "This video is unavailable.",
};

const state = {
  baseUrl: DEFAULT_BASE_URL,
  mode: "transcript_grounded",
  videoId: null,
  title: null,
  indexed: false,
  history: [],
  busy: false,
  lastQuestion: null,
};

const els = {};

function createEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined && text !== null) el.textContent = text;
  return el;
}

function truncate(text, max) {
  const value = String(text || "");
  return value.length > max ? value.slice(0, max - 1) + "…" : value;
}

function clearMessages() {
  els.messages.textContent = "";
}

function scrollDown() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

/* ---------- settings ---------- */

async function loadSettings() {
  const stored = await chrome.storage.local.get(["baseUrl", "mode"]);
  state.baseUrl = stored.baseUrl || DEFAULT_BASE_URL;
  state.mode = stored.mode || "transcript_grounded";
}

async function saveSettings() {
  await chrome.storage.local.set({ baseUrl: state.baseUrl, mode: state.mode });
}

/* ---------- history ---------- */

async function loadHistory(videoId) {
  const key = `asktube:history:${videoId}`;
  const stored = await chrome.storage.local.get(key);
  return stored[key] || [];
}

async function persistHistory() {
  if (!state.videoId) return;
  const key = `asktube:history:${state.videoId}`;
  await chrome.storage.local.set({ [key]: state.history.slice(-HISTORY_LIMIT) });
}

function renderHistory() {
  for (const turn of state.history) {
    if (turn.role === "user") appendUser(turn.content);
    else appendAssistantText(turn.content);
  }
  scrollDown();
}

/* ---------- message rendering ---------- */

function appendUser(text) {
  const msg = createEl("div", "msg user");
  msg.appendChild(createEl("div", "bubble", text));
  els.messages.appendChild(msg);
  scrollDown();
}

function appendAssistantText(text) {
  const msg = createEl("div", "msg assistant");
  const bubble = createEl("div", "bubble");
  bubble.appendChild(createEl("div", "answer", text));
  msg.appendChild(bubble);
  els.messages.appendChild(msg);
  scrollDown();
}

function appendAssistant(data) {
  const citations = data.citations || [];
  const msg = createEl("div", "msg assistant");
  const bubble = createEl("div", "bubble");

  const answer = createEl("div", "answer");
  renderAnswer(answer, data.answer || "", citations);
  bubble.appendChild(answer);

  const sources = data.sources || [];
  if (sources.length) {
    const details = createEl("details", "sources");
    details.appendChild(
      createEl("summary", null, `Sources (${sources.length})`)
    );
    const list = createEl("div", "source-list");
    for (const source of sources) list.appendChild(sourceRow(source));
    details.appendChild(list);
    bubble.appendChild(details);
  }

  msg.appendChild(bubble);
  els.messages.appendChild(msg);
  scrollDown();
}

// Turn "[1] ... [2]" into text + clickable citation chips.
function renderAnswer(container, text, citations) {
  const parts = String(text).split(/(\[\d+\])/);
  for (const part of parts) {
    const match = part.match(/^\[(\d+)\]$/);
    if (!match) {
      if (part) container.appendChild(document.createTextNode(part));
      continue;
    }
    const index = Number(match[1]);
    const citation = citations.find((c) => c.index === index);
    const chip = createEl("button", "cite", String(index));
    chip.type = "button";
    chip.title = citation
      ? `${citation.time_label} - ${citation.snippet}`
      : `Excerpt ${index}`;
    if (citation) chip.addEventListener("click", () => seek(citation.start));
    else chip.classList.add("unresolved");
    container.appendChild(chip);
  }
}

function sourceRow(source) {
  const row = createEl("button", "source");
  row.type = "button";
  row.title = source.text;
  row.appendChild(createEl("span", "source-time", source.time_label));
  row.appendChild(createEl("span", "source-text", truncate(source.text, 90)));
  row.addEventListener("click", () => seek(source.start));
  return row;
}

function appendError(error, retry) {
  const msg = createEl("div", "msg error");
  const bubble = createEl("div", "bubble");
  const code = error.code || "error";
  bubble.appendChild(createEl("div", "error-code", code));
  bubble.appendChild(createEl("div", "error-hint", error.message || ""));
  const hint = ERROR_HINTS[code];
  if (hint && hint !== error.message) {
    bubble.appendChild(createEl("div", "error-hint", hint));
  }
  if (retry) {
    const button = createEl("button", "retry", "Retry");
    button.type = "button";
    button.addEventListener("click", retry);
    bubble.appendChild(button);
  }
  msg.appendChild(bubble);
  els.messages.appendChild(msg);
  scrollDown();
}

/* ---------- talking to the page ---------- */

async function seek(seconds) {
  const active = await chrome.tabs.query({
    active: true,
    lastFocusedWindow: true,
  });
  const activeYouTube = active.find(
    (tab) => tab.url && tab.url.includes("youtube.com/")
  );
  const targets = activeYouTube ? [activeYouTube] : await youtubeTabs();
  for (const tab of targets) {
    if (tab.id === undefined) continue;
    try {
      await chrome.tabs.sendMessage(tab.id, {
        type: "ASKTUBE_SEEK",
        seconds,
      });
    } catch (e) {
      // tab without the content script - ignore
    }
  }
}

async function youtubeTabs() {
  return chrome.tabs.query({ url: "https://www.youtube.com/*" });
}

async function getTranscriptFromTab(videoId) {
  const active = await chrome.tabs.query({
    active: true,
    lastFocusedWindow: true,
  });
  const candidates = [
    ...active.filter((tab) => tab.url && tab.url.includes("youtube.com/")),
    ...(await youtubeTabs()),
  ];
  const seen = new Set();
  for (const tab of candidates) {
    if (tab.id === undefined || seen.has(tab.id)) continue;
    seen.add(tab.id);
    try {
      const response = await chrome.tabs.sendMessage(tab.id, {
        type: "ASKTUBE_GET_TRANSCRIPT",
        video_id: videoId,
      });
      if (
        response &&
        response.ok &&
        Array.isArray(response.segments) &&
        response.segments.length
      ) {
        return response;
      }
    } catch (e) {
      // keep looking
    }
  }
  return null;
}

async function getCurrentVideo() {
  const active = await chrome.tabs.query({
    active: true,
    lastFocusedWindow: true,
  });
  const candidates = [
    ...active.filter((tab) => tab.url && tab.url.includes("youtube.com/")),
    ...(await youtubeTabs()),
  ];
  const seen = new Set();
  for (const tab of candidates) {
    if (tab.id === undefined || seen.has(tab.id)) continue;
    seen.add(tab.id);
    try {
      const response = await chrome.tabs.sendMessage(tab.id, {
        type: "ASKTUBE_GET_VIDEO",
      });
      if (response && response.video_id) return response;
    } catch (e) {
      // keep looking
    }
  }
  return null;
}

/* ---------- video state ---------- */

async function setVideo(video) {
  const id = video && video.video_id ? video.video_id : null;
  const changed = id !== state.videoId;
  state.videoId = id;
  state.title = (video && video.title) || null;

  els.title.textContent = state.title || (id ? id : "Open a YouTube video to start");

  if (!id) {
    state.history = [];
    clearMessages();
    els.indexStatus.textContent = "";
    els.indexStatus.className = "index-status";
    return;
  }

  if (changed) {
    state.indexed = false;
    state.history = await loadHistory(id);
    clearMessages();
    renderHistory();
  }
  updateIndexStatus(id);
}

async function updateIndexStatus(videoId) {
  els.indexStatus.className = "index-status";
  els.indexStatus.textContent = "Checking index…";
  try {
    const response = await fetch(
      `${state.baseUrl}/api/videos/${encodeURIComponent(videoId)}/index`
    );
    const data = await response.json();
    state.indexed = Boolean(data.indexed);
    if (data.indexed) {
      els.indexStatus.className = "index-status ok";
      els.indexStatus.textContent = `Indexed · ${data.chunk_count} chunks`;
    } else {
      els.indexStatus.textContent = "Not indexed yet (indexes on first question)";
    }
  } catch (e) {
    state.indexed = false;
    els.indexStatus.textContent = "Backend unreachable - check it is running";
  }
}

async function ingestFromTabIfNeeded(videoId) {
  if (state.indexed) return;
  const extracted = await getTranscriptFromTab(videoId);
  if (!extracted) return;

  setStatus("Indexing transcript from your browser…");
  const response = await fetch(
    `${state.baseUrl}/api/videos/ingest-transcript`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: videoId,
        title: extracted.title || state.title,
        language: extracted.language || "Unknown",
        language_code: extracted.language_code || "en",
        is_generated: Boolean(extracted.is_generated),
        segments: extracted.segments,
      }),
    }
  );
  if (response.ok) {
    state.indexed = true;
  }
}

/* ---------- asking ---------- */

function setStatus(text) {
  els.status.textContent = text || "";
}

async function ask() {
  const question = els.input.value.trim();
  if (!question || state.busy || !state.videoId) return;

  state.busy = true;
  state.lastQuestion = question;
  els.send.disabled = true;
  setStatus("Thinking… (first question also indexes the video)");
  appendUser(question);
  els.input.value = "";
  autosize();

  try {
    await ingestFromTabIfNeeded(state.videoId);
    setStatus("Thinking…");
    const response = await fetch(`${state.baseUrl}/api/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: state.videoId,
        question,
        mode: state.mode,
        history: state.history.slice(-HISTORY_LIMIT),
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      const error = (data && data.error) || {};
      throw Object.assign(new Error(error.message || `HTTP ${response.status}`), {
        code: error.code,
        detail: error.detail,
      });
    }

    state.history.push({ role: "user", content: question });
    state.history.push({ role: "assistant", content: data.answer || "" });
    await persistHistory();
    appendAssistant(data);
    setStatus("");
    updateIndexStatus(state.videoId);
  } catch (error) {
    setStatus("");
    appendError(error, () => retry());
  } finally {
    state.busy = false;
    els.send.disabled = false;
  }
}

async function retry() {
  if (!state.lastQuestion) return;
  els.input.value = state.lastQuestion;
  autosize();
  await ask();
}

/* ---------- wiring ---------- */

function autosize() {
  els.input.style.height = "auto";
  els.input.style.height = Math.min(els.input.scrollHeight, 160) + "px";
}

function bindUi() {
  els.messages = document.getElementById("messages");
  els.title = document.getElementById("video-title");
  els.indexStatus = document.getElementById("index-status");
  els.input = document.getElementById("input");
  els.send = document.getElementById("send");
  els.status = document.getElementById("status");
  els.baseUrl = document.getElementById("base-url");
  els.saveSettings = document.getElementById("save-settings");

  els.baseUrl.value = state.baseUrl;

  els.send.addEventListener("click", () => ask());
  els.input.addEventListener("input", autosize);
  els.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      ask();
    }
  });

  for (const radio of document.querySelectorAll("input[name=mode]")) {
    radio.checked = radio.value === state.mode;
    radio.addEventListener("change", () => {
      if (radio.checked) {
        state.mode = radio.value;
        saveSettings();
      }
    });
  }

  els.saveSettings.addEventListener("click", () => {
    const value = els.baseUrl.value.trim().replace(/\/+$/, "");
    state.baseUrl = value || DEFAULT_BASE_URL;
    els.baseUrl.value = state.baseUrl;
    saveSettings();
    if (state.videoId) updateIndexStatus(state.videoId);
  });
}

chrome.runtime.onMessage.addListener((message) => {
  if (message && message.type === "ASKTUBE_VIDEO") {
    setVideo(message);
  }
});

async function init() {
  await loadSettings();
  bindUi();
  const video = await getCurrentVideo();
  await setVideo(video);
}

init();
