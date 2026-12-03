// askTube content script: detects the current video and seeks on demand.
// Runs on youtube.com/* and talks to the side panel via chrome.runtime.

const VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/;
const SPA_POLL_MS = 700;

// Parse a video ID from any YouTube URL (watch, shorts, embed, live, /v/, youtu.be).
function extractVideoId(href) {
  try {
    const url = new URL(href);
    const host = url.hostname.replace(/^(www|m|music)\./, "");
    if (host === "youtu.be") {
      const id = url.pathname.split("/").filter(Boolean)[0] || "";
      return VIDEO_ID_RE.test(id) ? id : null;
    }
    if (host !== "youtube.com" && host !== "youtube-nocookie.com") return null;
    const parts = url.pathname.split("/").filter(Boolean);
    if (parts[0] === "watch") {
      const id = url.searchParams.get("v") || "";
      return VIDEO_ID_RE.test(id) ? id : null;
    }
    if (["shorts", "embed", "live", "v"].includes(parts[0]) && parts[1]) {
      return VIDEO_ID_RE.test(parts[1]) ? parts[1] : null;
    }
  } catch (e) {
    // fall through
  }
  return null;
}

function getTitle() {
  const title = document.title || "";
  return title.replace(/\s*-\s*YouTube\s*$/, "").trim() || null;
}

function seekTo(seconds) {
  const video = document.querySelector("video");
  const target = Number(seconds);
  if (!video || !Number.isFinite(target)) return false;
  video.currentTime = Math.max(0, target);
  const played = video.play();
  if (played && typeof played.catch === "function") played.catch(() => {});
  return true;
}

function extractPlayerResponse(html) {
  const match = /ytInitialPlayerResponse\s*=\s*\{/.exec(html);
  if (!match) return null;
  const start = match.index + match[0].length - 1;
  let depth = 0;
  let inString = false;
  let escape = false;
  for (let i = start; i < html.length; i += 1) {
    const ch = html[i];
    if (inString) {
      if (escape) escape = false;
      else if (ch === "\\") escape = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') {
      inString = true;
    } else if (ch === "{") {
      depth += 1;
    } else if (ch === "}") {
      depth -= 1;
      if (depth === 0) {
        try {
          return JSON.parse(html.slice(start, i + 1));
        } catch (e) {
          return null;
        }
      }
    }
  }
  return null;
}

function selectCaptionTrack(tracks) {
  const valid = (tracks || []).filter((t) => t && t.baseUrl);
  if (!valid.length) return null;
  const isEnglish = (t) =>
    t.languageCode === "en" || String(t.languageCode || "").startsWith("en-");
  const manual = valid.filter((t) => t.kind !== "asr");
  const generated = valid.filter((t) => t.kind === "asr");
  return (
    manual.find(isEnglish) ||
    generated.find(isEnglish) ||
    manual[0] ||
    valid[0]
  );
}

function parseJson3Transcript(data) {
  const events = (data && data.events) || [];
  const segments = [];
  for (const ev of events) {
    if (!ev || !Array.isArray(ev.segs)) continue;
    const text = ev.segs
      .map((s) => (s && s.utf8 ? s.utf8 : ""))
      .join("")
      .replace(/\s+/g, " ")
      .trim();
    if (!text) continue;
    const start = Number(ev.tStartMs || 0) / 1000;
    const duration = Number(ev.dDurationMs || 0) / 1000;
    segments.push({
      text,
      start,
      duration,
      end: start + duration,
    });
  }
  return segments;
}

function parseXmlTranscript(xmlText) {
  if (typeof DOMParser !== "undefined") {
    const doc = new DOMParser().parseFromString(xmlText, "text/xml");
    const nodes = Array.from(doc.querySelectorAll("text"));
    return nodes
      .map((node) => {
        const text = (node.textContent || "").replace(/\s+/g, " ").trim();
        const start = Number(node.getAttribute("start") || 0);
        const duration = Number(node.getAttribute("dur") || 0);
        return { text, start, duration, end: start + duration };
      })
      .filter((seg) => seg.text);
  }
  return [];
}

async function fetchTranscriptFromPage(videoId) {
  const watchUrl = `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`;
  const resp = await fetch(watchUrl, { credentials: "same-origin" });
  if (!resp.ok) {
    return { ok: false, error: `watch_http_${resp.status}` };
  }
  const html = await resp.text();
  const playerResponse = extractPlayerResponse(html);
  if (!playerResponse) {
    return { ok: false, error: "player_response_not_found" };
  }
  const tracks =
    playerResponse.captions &&
    playerResponse.captions.playerCaptionsTracklistRenderer &&
    playerResponse.captions.playerCaptionsTracklistRenderer.captionTracks;
  const track = selectCaptionTrack(tracks);
  if (!track) {
    return { ok: false, error: "transcript_not_found" };
  }

  const captionUrl = new URL(track.baseUrl);
  captionUrl.searchParams.set("fmt", "json3");
  const capResp = await fetch(captionUrl.toString(), {
    credentials: "same-origin",
  });
  if (!capResp.ok) {
    return { ok: false, error: `caption_http_${capResp.status}` };
  }

  const raw = await capResp.text();
  let segments = [];
  try {
    segments = parseJson3Transcript(JSON.parse(raw));
  } catch (e) {
    segments = parseXmlTranscript(raw);
  }
  if (!segments.length) {
    return { ok: false, error: "transcript_empty" };
  }

  const title =
    (playerResponse.videoDetails && playerResponse.videoDetails.title) ||
    getTitle();
  const language =
    (track.name && track.name.simpleText) || track.languageCode || "Unknown";

  return {
    ok: true,
    video_id: videoId,
    title,
    language,
    language_code: track.languageCode || "en",
    is_generated: track.kind === "asr",
    segments,
  };
}

function sendToPanel(message) {
  try {
    const result = chrome.runtime.sendMessage(message);
    if (result && typeof result.catch === "function") result.catch(() => {});
  } catch (e) {
    // No listener yet (panel closed) - fine.
  }
}

let lastVideoId = null;

function notifyIfChanged() {
  const id = extractVideoId(window.location.href);
  if (id && id !== lastVideoId) {
    lastVideoId = id;
    sendToPanel({ type: "ASKTUBE_VIDEO", video_id: id, title: getTitle() });
  } else if (!id && lastVideoId) {
    lastVideoId = null;
    sendToPanel({ type: "ASKTUBE_VIDEO", video_id: null, title: null });
  }
}

// YouTube is a single-page app: poll the URL and also hook its navigation event.
setInterval(notifyIfChanged, SPA_POLL_MS);
window.addEventListener("yt-navigate-finish", notifyIfChanged);
notifyIfChanged();

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message) return false;
  if (message.type === "ASKTUBE_GET_VIDEO") {
    sendResponse({
      video_id: lastVideoId || extractVideoId(window.location.href),
      title: getTitle(),
    });
    return true;
  }
  if (message.type === "ASKTUBE_SEEK") {
    sendResponse({ ok: seekTo(message.seconds) });
    return true;
  }
  if (message.type === "ASKTUBE_GET_TRANSCRIPT") {
    const videoId =
      message.video_id || lastVideoId || extractVideoId(window.location.href);
    if (!videoId) {
      sendResponse({ ok: false, error: "invalid_video_url" });
      return false;
    }
    fetchTranscriptFromPage(videoId)
      .then((result) => sendResponse(result))
      .catch((err) =>
        sendResponse({
          ok: false,
          error: err && err.message ? err.message : "fetch_failed",
        })
      );
    return true;
  }
  return false;
});
