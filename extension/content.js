(() => {
  if (window.__VCR_CONTENT_MOUNTED__) {
    return;
  }
  window.__VCR_CONTENT_MOUNTED__ = true;
  document.documentElement.dataset.vcrExtensionActive = "1";

  const Review = globalThis.VCRReview || null;
  const scheduleTimer = typeof setTimeout === "function" ? setTimeout : () => 0;
  const cancelTimer = typeof clearTimeout === "function" ? clearTimeout : () => {};

  const state = {
    sessionId: `sess_${Math.random().toString(36).slice(2, 10)}`,
    sessionEpoch: 0,
    videoUrl: cleanVideoUrl(location.href),
    videoSrc: "",
    activeVideo: null,
    cleanupFns: [],
    eventQueue: [],
    stablePlayheadSec: 0,
    lastSeekFromSec: null,
    lastPlaybackRate: 1.0,
    pauseStartedWallMs: null,
    pauseVideoSec: 0,
    pauseCount: 0,
    rewindCount: 0,
    isProgrammaticJump: false,
    segments: [],
    liveSubtitles: [],
    lastLiveSubText: "",
    hintTracker: Review ? new Review.HintTracker() : null,
    cvPollInFlight: false,
    hintData: null,
    hintTimer: 0,
    panelDraft: null,
    panelRefs: null,
    reportOpen: false,
    reportData: null,
    explainSession: null,
    explainEntries: [],
    entrySeq: 0,
    cardNotices: {},
    manualTextOpen: {},
    manualTextDrafts: {},
    batchRunning: false,
    reviewClosed: false,
    autoExplainProviderId: null,
    studyHost: null,
    studyRoot: null,
    studyLayer: null
  };

  const SHADOW_CSS = `
    :host {
      all: initial;
    }
    .vcr-layer {
      position: fixed;
      inset: 0;
      z-index: 2147483646;
      pointer-events: none;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      color: #f1f5f9;
    }
    .vcr-layer * {
      box-sizing: border-box;
    }
    .vcr-hint {
      position: fixed;
      right: 24px;
      bottom: 76px;
      pointer-events: auto;
      display: flex;
      align-items: center;
      gap: 6px;
      padding: 8px 10px;
      border-radius: 999px;
      background: rgba(15, 23, 42, 0.94);
      border: 1px solid rgba(56, 189, 248, 0.5);
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
    }
    .vcr-hint-main {
      background: transparent;
      border: none;
      color: #f8fafc;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      padding: 3px 8px;
      text-align: left;
    }
    .vcr-hint-main:hover {
      color: #7dd3fc;
    }
    .vcr-hint-reason {
      display: inline-block;
      margin-left: 6px;
      font-size: 11px;
      font-weight: 400;
      color: #94a3b8;
    }
    .vcr-close, .vcr-hint-ignore {
      background: transparent;
      border: none;
      color: #94a3b8;
      cursor: pointer;
      font-size: 16px;
      line-height: 1;
      padding: 3px 7px;
      border-radius: 6px;
    }
    .vcr-close:hover, .vcr-hint-ignore:hover {
      color: #ffffff;
      background: rgba(255, 255, 255, 0.12);
    }
    .vcr-panel {
      position: fixed;
      right: 20px;
      top: 24px;
      width: 372px;
      max-height: calc(100vh - 48px);
      overflow-y: auto;
      pointer-events: auto;
      padding: 14px;
      border-radius: 14px;
      background: rgba(15, 23, 42, 0.96);
      border: 1px solid rgba(56, 189, 248, 0.38);
      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.5);
      display: flex;
      flex-direction: column;
      gap: 9px;
    }
    .vcr-report {
      position: fixed;
      right: 20px;
      top: 20px;
      width: 420px;
      max-height: calc(100vh - 40px);
      pointer-events: auto;
      padding: 14px;
      border-radius: 14px;
      background: rgba(15, 23, 42, 0.96);
      border: 1px solid rgba(56, 189, 248, 0.38);
      box-shadow: 0 18px 44px rgba(0, 0, 0, 0.52);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .vcr-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .vcr-title-group {
      display: flex;
      align-items: center;
      gap: 7px;
      min-width: 0;
    }
    .vcr-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #38bdf8;
      flex-shrink: 0;
    }
    .vcr-heading {
      font-size: 13.5px;
      font-weight: 700;
      color: #f8fafc;
    }
    .vcr-tag {
      font-size: 10.5px;
      padding: 2px 7px;
      border-radius: 99px;
      background: rgba(56, 189, 248, 0.16);
      color: #7dd3fc;
      flex-shrink: 0;
    }
    .vcr-disclosure {
      font-size: 11px;
      line-height: 1.45;
      color: #cbd5e1;
      background: rgba(30, 41, 59, 0.85);
      border: 1px solid rgba(148, 163, 184, 0.2);
      border-radius: 8px;
      padding: 7px 9px;
    }
    .vcr-field-label {
      font-size: 11px;
      color: #94a3b8;
      display: flex;
      justify-content: space-between;
    }
    .vcr-material, .vcr-question, .vcr-manual-input {
      width: 100%;
      background: #0b1120;
      color: #f1f5f9;
      border: 1px solid rgba(148, 163, 184, 0.3);
      border-radius: 8px;
      padding: 7px 9px;
      font-size: 12px;
      line-height: 1.45;
      font-family: inherit;
    }
    .vcr-material {
      resize: vertical;
      min-height: 64px;
    }
    .vcr-row-actions {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    .vcr-btn, .vcr-send, .vcr-all, .vcr-jump, .vcr-retry, .vcr-seg-explain {
      border: 1px solid rgba(148, 163, 184, 0.28);
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      background: #1e293b;
      color: #f1f5f9;
    }
    .vcr-send, .vcr-all {
      background: linear-gradient(135deg, #0284c7, #2563eb);
      border-color: transparent;
      color: #ffffff;
    }
    .vcr-jump {
      background: rgba(2, 132, 199, 0.22);
      border-color: rgba(56, 189, 248, 0.45);
      color: #7dd3fc;
      padding: 4px 9px;
      font-size: 11.5px;
    }
    .vcr-btn:disabled, .vcr-send:disabled, .vcr-all:disabled {
      opacity: 0.48;
      cursor: not-allowed;
    }
    .vcr-shot-preview {
      max-width: 100%;
      max-height: 120px;
      border-radius: 7px;
      border: 1px solid rgba(148, 163, 184, 0.25);
      display: block;
      margin-top: 5px;
    }
    .vcr-timeline {
      position: relative;
      height: 8px;
      border-radius: 99px;
      background: #1e293b;
      overflow: hidden;
      flex-shrink: 0;
    }
    .vcr-timeline-seg {
      position: absolute;
      top: 0;
      bottom: 0;
      background: linear-gradient(90deg, #38bdf8, #fbbf24);
      border-radius: 99px;
    }
    .vcr-report-body {
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 9px;
      padding-right: 2px;
    }
    .vcr-card {
      background: rgba(30, 41, 59, 0.85);
      border: 1px solid rgba(148, 163, 184, 0.22);
      border-radius: 10px;
      padding: 10px 11px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .vcr-time-badge {
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 11.5px;
      font-weight: 700;
      padding: 2px 6px;
      border-radius: 5px;
      background: #0284c7;
      color: #ffffff;
    }
    .vcr-seg-title {
      font-size: 13px;
      font-weight: 600;
      color: #f8fafc;
    }
    .vcr-meta {
      font-size: 11px;
      color: #94a3b8;
      line-height: 1.4;
    }
    .vcr-reason {
      font-size: 11.5px;
      color: #cbd5e1;
      line-height: 1.4;
    }
    .vcr-answer-box {
      background: rgba(15, 23, 42, 0.78);
      border: 1px solid rgba(56, 189, 248, 0.24);
      border-radius: 8px;
      padding: 8px 9px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      font-size: 11.5px;
      line-height: 1.45;
    }
    .vcr-answer-head {
      font-size: 11px;
      font-weight: 600;
      color: #38bdf8;
    }
    .vcr-answer-item {
      color: #e2e8f0;
    }
    .vcr-answer-key {
      color: #94a3b8;
      font-weight: 600;
      margin-right: 4px;
    }
    .vcr-error {
      font-size: 11.5px;
      color: #fca5a5;
      line-height: 1.4;
    }
    .vcr-auto-toggle {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 11px;
      color: #cbd5e1;
      cursor: pointer;
    }
    .vcr-footnote {
      font-size: 10.5px;
      color: #64748b;
      line-height: 1.35;
    }
  `;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function formatSec(sec) {
    if (Review && typeof Review.formatTime === "function") {
      return Review.formatTime(sec);
    }
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function sanitizeSegmentKey(key, fallbackSec) {
    const cleaned = String(key || "").replace(/[^A-Za-z0-9_.-]/g, "_").slice(0, 96);
    return cleaned || `live-${Math.max(0, Math.round(fallbackSec || 0))}`;
  }

  function cleanVideoUrl(rawUrl) {
    try {
      const u = new URL(rawUrl);
      return `${u.origin}${u.pathname}${u.search}`;
    } catch {
      return rawUrl;
    }
  }

  function apiCall(method, path, body, headers) {
    return new Promise((resolve) => {
      try {
        const msg = { type: "API_REQUEST", method, path, body };
        if (headers) msg.headers = headers;
        chrome.runtime.sendMessage(msg, (resp) => {
          if (chrome.runtime.lastError || !resp) {
            resolve({ ok: false, error: "扩展后台通信未就绪" });
            return;
          }
          resolve(resp);
        });
      } catch (e) {
        resolve({ ok: false, error: String(e) });
      }
    });
  }

  function ensureStudyLayer() {
    if (typeof document.createElement !== "function" || !document.body) {
      return null;
    }
    const mountTarget = document.fullscreenElement || document.body;
    if (!state.studyHost) {
      const host = document.createElement("div");
      host.id = "vcr-study-tools";
      const shadow = host.attachShadow({ mode: "closed" });
      const style = document.createElement("style");
      style.textContent = SHADOW_CSS;
      const layer = document.createElement("div");
      layer.className = "vcr-layer";
      shadow.appendChild(style);
      shadow.appendChild(layer);
      state.studyHost = host;
      state.studyRoot = shadow;
      state.studyLayer = layer;
    }
    if (state.studyHost.parentNode !== mountTarget) {
      mountTarget.appendChild(state.studyHost);
    }
    return state.studyLayer;
  }

  function findLargestVisibleVideo() {
    const videos = Array.from(document.querySelectorAll("video"));
    let best = null;
    let bestArea = 0;

    for (const v of videos) {
      const rect = v.getBoundingClientRect();
      const style = window.getComputedStyle(v);
      if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || "1") < 0.05) {
        continue;
      }
      if (rect.width < 160 || rect.height < 90) {
        continue;
      }
      const area = rect.width * rect.height;
      if (area > bestArea) {
        bestArea = area;
        best = v;
      }
    }
    return best;
  }

  function extractPageSubtitles(video) {
    const embeddedEl = document.getElementById("vcr-course-subtitles");
    if (embeddedEl && embeddedEl.textContent) {
      try {
        const parsed = JSON.parse(embeddedEl.textContent);
        if (Array.isArray(parsed) && parsed.length > 0) {
          return parsed;
        }
      } catch {
        // ignore invalid json
      }
    }

    if (video && video.textTracks && video.textTracks.length > 0) {
      for (const track of Array.from(video.textTracks)) {
        if (track.cues && track.cues.length > 0) {
          const cues = [];
          for (const c of Array.from(track.cues)) {
            if (c.text && c.text.trim()) {
              cues.push({
                start_sec: Number(c.startTime || 0),
                end_sec: Number(c.endTime || 0),
                text: c.text.trim()
              });
            }
          }
          if (cues.length > 0) {
            return cues;
          }
        }
      }
    }
    return null;
  }

  function extractCleanCourseTitle() {
    const h1 = document.querySelector("h1.video-title, .video-title, .course-title, h1");
    let mainTitle = (h1 && h1.textContent ? h1.textContent.trim() : "") || document.title || "当前网课";
    mainTitle = mainTitle.replace(/(_哔哩哔哩_bilibili|-哔哩哔哩|\s*-\s*YouTube)$/i, "").trim();
    const activePart = document.querySelector(".video-pod__item.is-active .title, .multi-page .list-box li.on a, .cur-list li.on a");
    if (activePart && activePart.textContent) {
      const pText = activePart.textContent.trim();
      if (pText && !mainTitle.includes(pText)) {
        return `${mainTitle.slice(0, 10)} · ${pText.slice(0, 12)}`;
      }
    }
    return mainTitle;
  }

  function parseTimestampSec(str) {
    const parts = str.split(":").map((n) => parseInt(n, 10));
    if (parts.some((n) => Number.isNaN(n))) return null;
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    return null;
  }

  function extractDescriptionChapters(durationSec) {
    const descEl = document.querySelector("#v_desc, .desc-info-text, .video-desc-container, #description");
    if (!descEl || !descEl.textContent) return null;
    const regex = /(\d{1,2}:\d{2}(?::\d{2})?)\s+([^\n\r]{2,26})/g;
    const found = [];
    let m;
    while ((m = regex.exec(descEl.textContent)) !== null) {
      const sec = parseTimestampSec(m[1]);
      if (sec !== null && (!durationSec || sec < durationSec)) {
        found.push({ start_sec: sec, title: m[2].trim() });
      }
    }
    if (found.length < 2) return null;
    found.sort((a, b) => a.start_sec - b.start_sec);
    return found.map((item, idx) => ({
      start_sec: item.start_sec,
      end_sec: idx + 1 < found.length ? found[idx + 1].start_sec : Math.max(item.start_sec + 30, durationSec || item.start_sec + 120),
      text: `接下来讲解${item.title}`
    }));
  }

  function collectLiveDomSubtitle(video) {
    if (!video) return;
    const subEl = document.querySelector(".bpx-player-subtitle-panel-text, .bilibili-player-video-subtitle, .vjs-text-track-cue");
    if (!subEl || !subEl.textContent) return;
    const txt = subEl.textContent.trim();
    if (!txt || txt === state.lastLiveSubText) return;
    state.lastLiveSubText = txt;
    const nowSec = Math.max(0, Number(video.currentTime || 0));
    if (state.liveSubtitles.length > 0) {
      const prev = state.liveSubtitles[state.liveSubtitles.length - 1];
      if (nowSec > prev.start_sec) {
        prev.end_sec = Number(Math.min(nowSec, prev.start_sec + 8.0).toFixed(2));
      }
    }
    state.liveSubtitles.push({
      start_sec: Number(nowSec.toFixed(2)),
      end_sec: Number((nowSec + 4.0).toFixed(2)),
      text: txt
    });
  }

  function gatherBestSubtitles(video) {
    const direct = extractPageSubtitles(video);
    if (direct && direct.length > 0) return direct;
    const dur = video && Number.isFinite(video.duration) ? video.duration : null;
    const chapters = extractDescriptionChapters(dur);
    if (chapters && chapters.length >= 2) return chapters;
    if (state.liveSubtitles.length >= 3) return state.liveSubtitles;
    return null;
  }

  function gatherAllSubtitles(video) {
    const direct = extractPageSubtitles(video);
    if (direct && direct.length > 0) return direct;
    const dur = video && Number.isFinite(video.duration) ? video.duration : null;
    const chapters = extractDescriptionChapters(dur);
    if (chapters && chapters.length > 0) return chapters;
    if (state.liveSubtitles.length > 0) return state.liveSubtitles;
    return [];
  }

  function segmentKeyAt(timeSec) {
    const seg = state.segments.find((s) => timeSec >= s.start_sec && timeSec < s.end_sec);
    if (seg && seg.id) return sanitizeSegmentKey(seg.id, timeSec);
    return `win-${Math.floor(Math.max(0, timeSec) / 60)}`;
  }

  function buildTrackerView(video) {
    const t = video ? Number(video.currentTime || 0) : 0;
    return {
      now: performance.now(),
      playing: Boolean(video && !video.paused && !video.ended && !document.hidden),
      sessionId: state.sessionId,
      segmentKey: segmentKeyAt(t),
      time: t
    };
  }

  async function closeActiveReviewSession() {
    const prevSid = state.sessionId;
    const prevToken = state.explainSession && state.explainSession.token;
    state.explainSession = null;
    state.explainEntries = [];
    state.autoExplainProviderId = null;
    state.reportOpen = false;
    state.reportData = null;
    state.panelDraft = null;
    state.panelRefs = null;
    state.cardNotices = {};
    state.manualTextOpen = {};
    state.manualTextDrafts = {};
    clearHintBubble();
    clearStudyLayerChildren();
    if (prevSid && prevToken) {
      await apiCall("POST", "/api/explain/close", { session_id: prevSid }, { "X-VCR-Session-Token": prevToken });
    }
  }

  function clearStudyLayerChildren() {
    if (state.studyLayer) {
      state.studyLayer.replaceChildren();
    }
  }

  async function syncSessionMetadata(video) {
    if (!video) return;
    const epoch = state.sessionEpoch;
    const dur = Number.isFinite(video.duration) && video.duration > 0 ? Number(video.duration) : null;
    const subtitles = gatherBestSubtitles(video);
    const resp = await apiCall("POST", "/api/session/start", {
      session_id: state.sessionId,
      video_url: state.videoUrl,
      video_title: extractCleanCourseTitle(),
      duration_sec: dur,
      subtitles
    });
    if (epoch === state.sessionEpoch && resp && resp.ok && resp.data && Array.isArray(resp.data.segments)) {
      state.segments = resp.data.segments;
    }
  }

  async function initSessionForVideo(video) {
    if (state.explainSession && state.explainSession.token && !state.reviewClosed) {
      closeActiveReviewSession();
    } else {
      clearHintBubble();
      clearStudyLayerChildren();
    }
    state.sessionEpoch += 1;
    state.sessionId = `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    state.videoUrl = cleanVideoUrl(location.href);
    state.videoSrc = video.currentSrc || (typeof video.getAttribute === "function" ? video.getAttribute("src") || "" : "");
    state.eventQueue = [];
    state.segments = [];
    state.liveSubtitles = [];
    state.lastLiveSubText = "";
    state.stablePlayheadSec = Number(video.currentTime || 0);
    state.lastPlaybackRate = Number(video.playbackRate || 1.0);
    state.pauseStartedWallMs = null;
    state.pauseCount = 0;
    state.rewindCount = 0;
    state.hintTracker = Review ? new Review.HintTracker() : null;
    state.explainSession = null;
    state.explainEntries = [];
    state.reportOpen = false;
    state.reportData = null;
    state.panelDraft = null;
    state.panelRefs = null;
    state.cardNotices = {};
    state.manualTextOpen = {};
    state.manualTextDrafts = {};
    state.reviewClosed = false;
    state.autoExplainProviderId = null;

    document.documentElement.dataset.vcrSessionId = state.sessionId;
    await syncSessionMetadata(video);

    window.dispatchEvent(
      new CustomEvent("vcr:session-ready", {
        detail: { sessionId: state.sessionId, segments: state.segments }
      })
    );
  }

  function enqueueEvent(eventType, extra = {}) {
    const v = state.activeVideo;
    const vTime = extra.video_time !== undefined ? extra.video_time : (v ? Number(v.currentTime || 0) : 0);
    if (eventType === "pause") state.pauseCount += 1;
    if (eventType === "rewind") state.rewindCount += 1;
    const ev = {
      session_id: state.sessionId,
      video_url: state.videoUrl,
      event_type: eventType,
      video_time: Math.max(0, Number(vTime.toFixed(2))),
      delta_sec: Number((extra.delta_sec || 0).toFixed(2)),
      playback_rate: v ? Number(v.playbackRate || 1.0) : 1.0,
      duration_sec: Number((extra.duration_sec || 0).toFixed(2)),
      timestamp: Date.now() / 1000.0
    };
    state.eventQueue.push(ev);
    window.dispatchEvent(new CustomEvent("vcr:behavior-event", { detail: ev }));
  }

  async function flushEvents() {
    const v = state.activeVideo;
    const batch = state.eventQueue.splice(0, state.eventQueue.length);
    if (!batch.length && (!v || document.hidden || v.paused || v.ended)) {
      return;
    }
    await apiCall("POST", "/api/events", {
      session_id: state.sessionId,
      current_video_time: v ? Number(v.currentTime || 0) : 0,
      is_foreground: !document.hidden,
      is_playing: v ? (!v.paused && !v.ended) : false,
      playback_rate: v ? Number(v.playbackRate || 1.0) : 1.0,
      events: batch
    });
  }

  function clearHintBubble() {
    if (state.hintTimer) {
      cancelTimer(state.hintTimer);
      state.hintTimer = 0;
    }
    state.hintData = null;
    if (state.studyLayer) {
      const existing = state.studyLayer.querySelector(".vcr-hint");
      if (existing) existing.remove();
    }
  }

  function showHintBubble(hint) {
    if (!hint || state.reportOpen || state.panelDraft) return;
    const layer = ensureStudyLayer();
    if (!layer) return;
    clearHintBubble();
    state.hintData = hint;

    const wrap = el("div", "vcr-hint");
    const mainBtn = el("button", "vcr-hint-main");
    mainBtn.type = "button";
    mainBtn.appendChild(el("span", "", "这段需要讲解吗？"));
    mainBtn.appendChild(el("span", "vcr-hint-reason", hint.reason));
    mainBtn.addEventListener("click", () => {
      const captured = hint;
      clearHintBubble();
      openLivePanel(captured);
    });

    const closeBtn = el("button", "vcr-hint-ignore", "×");
    closeBtn.type = "button";
    closeBtn.title = "忽略提示";
    closeBtn.addEventListener("click", () => {
      clearHintBubble();
    });

    wrap.appendChild(mainBtn);
    wrap.appendChild(closeBtn);
    layer.appendChild(wrap);

    state.hintTimer = scheduleTimer(() => {
      clearHintBubble();
    }, 8000);
  }

  async function refreshExplainSession(isReport) {
    if (state.reviewClosed) {
      return null;
    }
    const epoch = state.sessionEpoch;
    const resp = await apiCall("POST", "/api/explain/session", {
      session_id: state.sessionId,
      report: Boolean(isReport)
    });
    if (epoch !== state.sessionEpoch) return null;
    if (resp && resp.ok && resp.data) {
      if (state.autoExplainProviderId && state.autoExplainProviderId !== resp.data.provider_id) {
        state.autoExplainProviderId = null;
      }
      state.explainSession = resp.data;
      return resp.data;
    }
    if (resp && resp.status === 410) {
      state.reviewClosed = true;
      state.explainSession = null;
    }
    return null;
  }

  function formatDisclosureText(cfg) {
    if (state.reviewClosed) {
      return "本次课程讲解会话已结束。本地回看仍可使用，如需重新发起讲解请刷新课程页面。";
    }
    if (!cfg) {
      return "正在读取本地讲解服务配置...";
    }
    if (!cfg.configured) {
      return cfg.message || "AI 讲解未配置，仍可使用本地 Top-2 推荐与跳转回看。";
    }
    const modeTxt = cfg.vision ? "支持可选单帧课程画面" : "仅文本模式";
    return `接收方：${cfg.receiver} · 模型：${cfg.model}（${modeTxt}）· 仅发送确认后的课程字幕/提问，绝不上传摄像头画面或面部指标。`;
  }

  function renderExplanationBox(entry, labelPrefix) {
    const box = el("div", "vcr-answer-box");
    box.appendChild(el("div", "vcr-answer-head", labelPrefix));
    if (entry.status === "pending") {
      box.appendChild(el("div", "vcr-meta", "正在请求讲解服务，请稍候（不超过 30 秒）..."));
      return box;
    }
    if (entry.status === "error") {
      box.appendChild(el("div", "vcr-error", entry.error || "讲解失败，请重试。"));
      const retryBtn = el("button", "vcr-retry", "重试");
      retryBtn.type = "button";
      retryBtn.addEventListener("click", () => {
        submitExplanation(entry.draft);
      });
      box.appendChild(retryBtn);
      return box;
    }
    if (entry.answer) {
      const fields = [
        ["要点概括", entry.answer.summary],
        ["通俗解释", entry.answer.explanation],
        ["具体例子", entry.answer.example],
        ["前置知识", entry.answer.prerequisites],
        ["复述自测", entry.answer.self_test]
      ];
      for (const [k, val] of fields) {
        if (!val) continue;
        const row = el("div", "vcr-answer-item");
        row.appendChild(el("span", "vcr-answer-key", `${k}：`));
        row.appendChild(el("span", "", val));
        box.appendChild(row);
      }
    }
    return box;
  }

  function captureCourseVideoFrame(draft) {
    const v = state.activeVideo || findLargestVisibleVideo();
    if (!v || !v.videoWidth || !v.videoHeight) {
      return { error: "当前未检测到可读的视频画面，请补充课程文本。" };
    }
    const nowSec = Number(v.currentTime || 0);
    if (nowSec < draft.range.start || nowSec > draft.range.end || Math.abs(nowSec - draft.time) > 10) {
      return { error: "当前播放位置已偏离提示时刻超过 10 秒，请先回看至提示附近再截图，或直接使用文字。" };
    }
    const scale = Math.min(1, 1280 / Math.max(v.videoWidth, v.videoHeight));
    const width = Math.max(1, Math.round(v.videoWidth * scale));
    const height = Math.max(1, Math.round(v.videoHeight * scale));
    try {
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(v, 0, 0, width, height);
      const sample = ctx.getImageData(0, 0, Math.min(width, 64), Math.min(height, 64)).data;
      let lumaSum = 0;
      const pxCount = sample.length / 4;
      for (let i = 0; i < sample.length; i += 4) {
        lumaSum += 0.299 * sample[i] + 0.587 * sample[i + 1] + 0.114 * sample[i + 2];
      }
      if (pxCount > 0 && lumaSum / pxCount < 4) {
        return { error: "当前视频画面接近黑屏，请切换到有课件内容的位置或补充文字。" };
      }
      const dataUrl = canvas.toDataURL("image/jpeg", 0.84);
      const base64Len = dataUrl.length - dataUrl.indexOf(",") - 1;
      if (Math.ceil((base64Len * 3) / 4) > 1024 * 1024) {
        return { error: "课程截图超过 1 MB 限制，请改用文字材料。" };
      }
      return { dataUrl, sec: Number(nowSec.toFixed(2)) };
    } catch {
      return { error: "该视频源受跨域画布保护，无法直接截取画面，请使用或粘贴课程文本。" };
    }
  }

  function closeLivePanel() {
    state.panelDraft = null;
    state.panelRefs = null;
    if (state.studyLayer) {
      const existing = state.studyLayer.querySelector(".vcr-panel");
      if (existing) existing.remove();
    }
  }

  function updateLivePanelState() {
    const refs = state.panelRefs;
    const draft = state.panelDraft;
    if (!refs || !draft) return;

    const cfg = state.explainSession;
    refs.disclosure.textContent = formatDisclosureText(cfg);

    refs.shotBox.replaceChildren();
    if (cfg && cfg.configured && cfg.vision) {
      const btnRow = el("div", "vcr-row-actions");
      const shotBtn = el("button", "vcr-btn", draft.screenshot ? "重新截取当前课件画面" : "附加当前课件画面（单次确认）");
      shotBtn.type = "button";
      shotBtn.addEventListener("click", () => {
        const res = captureCourseVideoFrame(draft);
        if (res.error) {
          draft.shotError = res.error;
        } else {
          draft.shotError = "";
          draft.screenshot = res.dataUrl;
          draft.screenshotSec = res.sec;
        }
        updateLivePanelState();
      });
      btnRow.appendChild(shotBtn);

      if (draft.screenshot) {
        const rmBtn = el("button", "vcr-btn", "移除画面");
        rmBtn.type = "button";
        rmBtn.addEventListener("click", () => {
          draft.screenshot = null;
          draft.screenshotSec = null;
          draft.shotError = "";
          updateLivePanelState();
        });
        btnRow.appendChild(rmBtn);
      }
      refs.shotBox.appendChild(btnRow);
      if (draft.shotError) {
        refs.shotBox.appendChild(el("div", "vcr-error", draft.shotError));
      }
      if (draft.screenshot) {
        refs.shotBox.appendChild(el("div", "vcr-meta", `已预览课件帧 (${formatSec(draft.screenshotSec)})：`));
        const img = document.createElement("img");
        img.className = "vcr-shot-preview";
        img.src = draft.screenshot;
        img.alt = "课程画面预览";
        refs.shotBox.appendChild(img);
      }
    }

    const hasMaterial = Boolean((draft.material && draft.material.trim()) || draft.screenshot);
    const activeEntry = draft.entryId ? state.explainEntries.find((e) => e.id === draft.entryId) : null;
    const isPending = Boolean(activeEntry && activeEntry.status === "pending");
    refs.sendBtn.disabled = Boolean(!hasMaterial || isPending || (cfg && !cfg.configured) || state.reviewClosed);
    refs.sendBtn.textContent = isPending ? "正在生成讲解..." : "发送课程材料并讲解";

    refs.resultBox.replaceChildren();
    if (draft.localNotice) {
      refs.resultBox.appendChild(el("div", "vcr-error", draft.localNotice));
    }
    if (activeEntry) {
      const tag = activeEntry.personal
        ? `课中问答 · ${formatSec(activeEntry.time)}`
        : `课中讲解 · ${formatSec(activeEntry.time)}`;
      refs.resultBox.appendChild(renderExplanationBox(activeEntry, tag));
    }
  }

  async function openLivePanel(hint) {
    if (!Review) return;
    const layer = ensureStudyLayer();
    if (!layer) return;
    closeLivePanel();

    const v = state.activeVideo || findLargestVisibleVideo();
    const dur = v && Number.isFinite(v.duration) && v.duration > 0 ? Number(v.duration) : 0;
    const rawRange = Review.liveRange(hint.time, dur);
    const range = {
      start: Number(rawRange.start.toFixed(2)),
      end: Number(rawRange.end.toFixed(2))
    };
    const cues = gatherAllSubtitles(v);
    const initialMaterial = Review.materialFor(cues, range);

    const draft = {
      sessionId: state.sessionId,
      epoch: state.sessionEpoch,
      kind: "live",
      time: Number(hint.time.toFixed(2)),
      segmentKey: sanitizeSegmentKey(hint.segmentKey, hint.time),
      title: extractCleanCourseTitle(),
      range,
      material: initialMaterial,
      question: "",
      screenshot: null,
      screenshotSec: null,
      shotError: "",
      localNotice: "",
      entryId: null
    };
    state.panelDraft = draft;

    const panel = el("div", "vcr-panel");
    const top = el("div", "vcr-top");
    const titleGroup = el("div", "vcr-title-group");
    titleGroup.appendChild(el("span", "vcr-dot"));
    titleGroup.appendChild(el("span", "vcr-heading", `课中知识点讲解 (${formatSec(draft.time)})`));
    titleGroup.appendChild(el("span", "vcr-tag", hint.reason));
    const closeBtn = el("button", "vcr-close", "×");
    closeBtn.type = "button";
    closeBtn.title = "关闭面板";
    closeBtn.addEventListener("click", () => {
      closeLivePanel();
    });
    top.appendChild(titleGroup);
    top.appendChild(closeBtn);

    const disclosure = el("div", "vcr-disclosure", formatDisclosureText(state.explainSession));

    const matLabel = el("div", "vcr-field-label");
    matLabel.appendChild(el("span", "", `发送字幕范围 ${formatSec(range.start)} – ${formatSec(range.end)}（可编辑）`));
    matLabel.appendChild(el("span", "", "限 3000 字"));

    const matInput = el("textarea", "vcr-material");
    matInput.maxLength = 3000;
    matInput.placeholder = "未提取到当前区间字幕，请在此粘贴或输入课程要点后再发送...";
    matInput.value = initialMaterial;
    matInput.addEventListener("input", () => {
      draft.material = matInput.value;
      draft.localNotice = "";
      updateLivePanelState();
    });

    const qInput = el("input", "vcr-question");
    qInput.type = "text";
    qInput.maxLength = 500;
    qInput.placeholder = "补充你的问题（可选，如：为什么这样做？）";
    qInput.value = "";
    qInput.addEventListener("input", () => {
      draft.question = qInput.value;
      updateLivePanelState();
    });

    const shotBox = el("div", "");

    const sendBtn = el("button", "vcr-send", "发送课程材料并讲解");
    sendBtn.type = "button";
    sendBtn.addEventListener("click", async () => {
      draft.material = matInput.value;
      draft.question = qInput.value;
      const entry = await submitExplanation(draft);
      if (entry) {
        draft.entryId = entry.id;
        updateLivePanelState();
      }
    });

    const resultBox = el("div", "");

    panel.appendChild(top);
    panel.appendChild(disclosure);
    panel.appendChild(matLabel);
    panel.appendChild(matInput);
    panel.appendChild(qInput);
    panel.appendChild(shotBox);
    panel.appendChild(sendBtn);
    panel.appendChild(resultBox);
    layer.appendChild(panel);

    state.panelRefs = { panel, disclosure, matInput, qInput, shotBox, sendBtn, resultBox };
    updateLivePanelState();

    await refreshExplainSession(false);
    if (state.panelDraft === draft) {
      updateLivePanelState();
    }
  }

  async function submitExplanation(draft) {
    if (!Review || state.reviewClosed) return null;
    const epoch = draft.epoch !== undefined ? draft.epoch : state.sessionEpoch;
    if (epoch !== state.sessionEpoch) return null;

    const payload = Review.courseRequest({
      ...draft,
      sessionId: state.sessionId,
      title: draft.title || extractCleanCourseTitle()
    });
    if (!payload) {
      if (state.panelDraft === draft) {
        draft.localNotice = "未检测到可发送的课程文本或画面，请先补充课程内容。";
        updateLivePanelState();
      }
      return null;
    }

    let cfg = state.explainSession;
    if (!cfg || !cfg.token) {
      cfg = await refreshExplainSession(draft.kind === "report");
    }
    if (!cfg || !cfg.configured) {
      if (state.panelDraft === draft) {
        draft.localNotice = (cfg && cfg.message) || "AI 讲解未配置，请先在后端配置环境变量。";
        updateLivePanelState();
      }
      return null;
    }

    const reqKey = JSON.stringify([cfg.provider_id || "", payload]);
    let entry = state.explainEntries.find((e) => e.reqKey === reqKey);
    if (entry && (entry.status === "done" || entry.status === "pending")) {
      if (state.panelDraft === draft) {
        draft.entryId = entry.id;
        updateLivePanelState();
      }
      renderReportIfOpen();
      return entry;
    }

    if (!entry) {
      entry = {
        id: `exp_${++state.entrySeq}`,
        reqKey,
        kind: draft.kind,
        segmentKey: payload.segment_key,
        time: draft.time,
        range: { start: payload.start_sec, end: payload.end_sec },
        personal: Boolean(payload.question || payload.screenshot),
        draft: { ...draft },
        status: "pending",
        answer: null,
        error: ""
      };
      state.explainEntries.push(entry);
    } else {
      entry.status = "pending";
      entry.error = "";
      entry.draft = { ...draft };
    }

    if (state.panelDraft === draft) {
      draft.entryId = entry.id;
      draft.localNotice = "";
      updateLivePanelState();
    }
    renderReportIfOpen();

    let resp = await apiCall("POST", "/api/explain", payload, {
      "X-VCR-Session-Token": cfg.token
    });

    if (epoch !== state.sessionEpoch || state.reviewClosed) {
      return entry;
    }

    if (!resp.ok && resp.status === 403 && resp.data?.detail?.code === "expired") {
      const prevProvider = cfg.provider_id;
      const renewed = await refreshExplainSession(draft.kind === "report");
      if (renewed && renewed.token && renewed.provider_id === prevProvider) {
        resp = await apiCall("POST", "/api/explain", payload, {
          "X-VCR-Session-Token": renewed.token
        });
      }
    } else if (!resp.ok && resp.status === 409) {
      await refreshExplainSession(draft.kind === "report");
    }

    if (epoch !== state.sessionEpoch || state.reviewClosed) {
      return entry;
    }

    if (resp && resp.ok && resp.data && resp.data.summary) {
      entry.status = "done";
      entry.answer = resp.data;
      entry.error = "";
    } else {
      entry.status = "error";
      entry.error = (resp && resp.data && resp.data.detail && resp.data.detail.message)
        || (resp && resp.error)
        || "讲解请求失败，请稍后重试。";
    }

    if (state.panelDraft && state.panelDraft.entryId === entry.id) {
      updateLivePanelState();
    }
    renderReportIfOpen();
    return entry;
  }

  function modeLabel(mode) {
    const map = {
      multimodal: "CV+行为融合",
      behavior_only: "交互行为感知",
      cv_only: "端侧视觉感知",
      cold_start_prior: "先验难度推荐"
    };
    return map[mode] || "智能推荐";
  }

  async function explainMissingReportSegments() {
    if (!Review || !state.reportData || state.batchRunning || state.reviewClosed) return;
    const items = (state.reportData.recommendations || []).slice(0, 2);
    if (!items.length) return;
    state.batchRunning = true;
    renderReportIfOpen();
    try {
      const v = state.activeVideo || findLargestVisibleVideo();
      const cues = gatherAllSubtitles(v);
      for (const item of items) {
        if (!state.reportOpen || state.reviewClosed) break;
        const related = Review.relatedEntries(state.explainEntries, item);
        if (related.some((e) => e.status === "done" || e.status === "pending")) {
          continue;
        }
        const range = { start: Number(item.start_sec), end: Number(item.end_sec) };
        const material = Review.materialFor(cues, range);
        if (!material) {
          state.cardNotices[item.segment_id] = "该候选区间无可用字幕，请手动粘贴课程文本后再请求讲解。";
          state.manualTextOpen[item.segment_id] = true;
          renderReportIfOpen();
          continue;
        }
        delete state.cardNotices[item.segment_id];
        await submitExplanation({
          sessionId: state.sessionId,
          epoch: state.sessionEpoch,
          kind: "report",
          time: Number(item.start_sec),
          segmentKey: sanitizeSegmentKey(item.segment_id, item.start_sec),
          title: extractCleanCourseTitle(),
          range,
          material,
          question: "",
          screenshot: null,
          screenshotSec: null
        });
      }
    } finally {
      state.batchRunning = false;
      renderReportIfOpen();
    }
  }

  function renderReportIfOpen() {
    if (!state.reportOpen || !state.reportData) return;
    const layer = ensureStudyLayer();
    if (!layer) return;

    const old = layer.querySelector(".vcr-report");
    if (old) old.remove();

    const recData = state.reportData;
    const items = (recData.recommendations || []).slice(0, 2);
    const cfg = state.explainSession;
    const v = state.activeVideo || findLargestVisibleVideo();
    const totalDur = Math.max(
      v && Number.isFinite(v.duration) && v.duration > 0 ? Number(v.duration) : 0,
      ...items.map((x) => Number(x.end_sec || 0)),
      1
    );

    const report = el("div", "vcr-report");

    const top = el("div", "vcr-top");
    const titleGroup = el("div", "vcr-title-group");
    titleGroup.appendChild(el("span", "vcr-dot"));
    titleGroup.appendChild(el("span", "vcr-heading", "本节重点复习报告 (Top-2)"));
    titleGroup.appendChild(el("span", "vcr-tag", modeLabel(recData.mode)));

    const closeBtn = el("button", "vcr-close", "×");
    closeBtn.type = "button";
    closeBtn.title = "关闭报告并结束本节讲解会话";
    closeBtn.addEventListener("click", () => {
      state.reviewClosed = true;
      closeActiveReviewSession();
    });
    top.appendChild(titleGroup);
    top.appendChild(closeBtn);
    report.appendChild(top);

    report.appendChild(el("div", "vcr-disclosure", formatDisclosureText(cfg)));

    if (items.length > 0) {
      const actionRow = el("div", "vcr-row-actions");
      const autoLabel = el("label", "vcr-auto-toggle");
      const autoBox = document.createElement("input");
      autoBox.type = "checkbox";
      autoBox.checked = Boolean(cfg && cfg.configured && state.autoExplainProviderId === cfg.provider_id);
      autoBox.disabled = Boolean(!cfg || !cfg.configured || state.reviewClosed);
      autoBox.addEventListener("change", () => {
        if (autoBox.checked && cfg && cfg.configured) {
          state.autoExplainProviderId = cfg.provider_id;
          explainMissingReportSegments();
        } else {
          state.autoExplainProviderId = null;
        }
      });
      autoLabel.appendChild(autoBox);
      autoLabel.appendChild(el("span", "", "本节课后自动讲解缺失片段（仅发字幕）"));
      actionRow.appendChild(autoLabel);

      const allCovered = Review
        ? items.every((it) => Review.relatedEntries(state.explainEntries, it).some((e) => e.status === "done" || e.status === "pending"))
        : false;
      const allBtn = el("button", "vcr-all", state.batchRunning ? "正在补齐讲解..." : "一键讲解全部");
      allBtn.type = "button";
      allBtn.disabled = Boolean(!cfg || !cfg.configured || state.batchRunning || allCovered || state.reviewClosed);
      allBtn.addEventListener("click", () => {
        explainMissingReportSegments();
      });
      actionRow.appendChild(allBtn);
      report.appendChild(actionRow);

      const timeline = el("div", "vcr-timeline");
      for (const item of items) {
        const marker = el("div", "vcr-timeline-seg");
        const leftPct = Math.max(0, Math.min(100, (Number(item.start_sec) / totalDur) * 100));
        const widthPct = Math.max(2, Math.min(100 - leftPct, ((Number(item.end_sec) - Number(item.start_sec)) / totalDur) * 100));
        marker.style.left = `${leftPct.toFixed(2)}%`;
        marker.style.width = `${widthPct.toFixed(2)}%`;
        timeline.appendChild(marker);
      }
      report.appendChild(timeline);
    }

    const body = el("div", "vcr-report-body");
    if (items.length === 0) {
      body.appendChild(el("div", "vcr-reason", "本节暂无明显高困惑片段，可随时拖动进度条自由复习。"));
    }

    items.forEach((item) => {
      const card = el("div", "vcr-card");
      const startLabel = item.formatted_time || formatSec(item.start_sec);
      const endLabel = formatSec(item.end_sec);
      const scorePct = Math.round(Number(item.score || 0) * 100);

      const cardTop = el("div", "vcr-top");
      const mainInfo = el("div", "vcr-title-group");
      mainInfo.appendChild(el("span", "vcr-time-badge", `${startLabel}–${endLabel}`));
      mainInfo.appendChild(el("span", "vcr-seg-title", item.title));
      cardTop.appendChild(mainInfo);

      const jumpBtn = el("button", "vcr-jump", `回看 ${startLabel}`);
      jumpBtn.type = "button";
      jumpBtn.addEventListener("click", async () => {
        const player = state.activeVideo || findLargestVisibleVideo();
        if (player) {
          state.isProgrammaticJump = true;
          player.currentTime = Number(item.start_sec);
          player.play().catch(() => {});
        }
        enqueueEvent("click_rec", { video_time: Number(item.start_sec) });
        await flushEvents();
      });
      cardTop.appendChild(jumpBtn);
      card.appendChild(cardTop);

      card.appendChild(el("div", "vcr-reason", item.reason));
      card.appendChild(
        el(
          "div",
          "vcr-meta",
          `综合排序分 ${scorePct}%（视觉 ${Math.round(Number(item.s_cv || 0) * 100)}% · 行为 ${Math.round(Number(item.s_beh || 0) * 100)}% · 先验 ${Math.round(Number(item.prior_difficulty || 0) * 100)}% · 视觉权重 ${Math.round(Number(item.gate_alpha || 0) * 100)}%）`
        )
      );

      if (state.cardNotices[item.segment_id]) {
        card.appendChild(el("div", "vcr-error", state.cardNotices[item.segment_id]));
      }

      const related = Review ? Review.relatedEntries(state.explainEntries, item) : [];
      for (const entry of related) {
        const rangeTxt = `${formatSec(entry.range.start)}–${formatSec(entry.range.end)}`;
        const head = entry.kind === "live"
          ? `${entry.personal ? "课中问答" : "课中讲解"} · 原触发 ${formatSec(entry.time)} · 材料 ${rangeTxt}`
          : `本段完整讲解 · 材料 ${rangeTxt}`;
        card.appendChild(renderExplanationBox(entry, head));
      }

      const hasFullReportEntry = related.some((e) => e.kind === "report" && (e.status === "done" || e.status === "pending"));
      if (!hasFullReportEntry && cfg && cfg.configured && !state.reviewClosed) {
        const cues = gatherAllSubtitles(v);
        const segRange = { start: Number(item.start_sec), end: Number(item.end_sec) };
        const autoMat = Review ? Review.materialFor(cues, segRange) : "";

        if (state.manualTextOpen[item.segment_id]) {
          const manualBox = el("textarea", "vcr-manual-input");
          manualBox.rows = 2;
          manualBox.maxLength = 3000;
          manualBox.placeholder = "请粘贴或输入该片段的课程字幕/讲义文本（限 3000 字）...";
          manualBox.value = state.manualTextDrafts[item.segment_id] ?? autoMat;
          manualBox.addEventListener("input", () => {
            state.manualTextDrafts[item.segment_id] = manualBox.value;
          });
          card.appendChild(manualBox);

          const submitSegBtn = el("button", "vcr-seg-explain", "发送本段课程文本并讲解");
          submitSegBtn.type = "button";
          submitSegBtn.addEventListener("click", () => {
            const text = (state.manualTextDrafts[item.segment_id] ?? manualBox.value).trim();
            if (!text) {
              state.cardNotices[item.segment_id] = "请先输入课程文本。";
              renderReportIfOpen();
              return;
            }
            delete state.cardNotices[item.segment_id];
            state.manualTextOpen[item.segment_id] = false;
            submitExplanation({
              sessionId: state.sessionId,
              epoch: state.sessionEpoch,
              kind: "report",
              time: Number(item.start_sec),
              segmentKey: sanitizeSegmentKey(item.segment_id, item.start_sec),
              title: extractCleanCourseTitle(),
              range: segRange,
              material: text,
              question: "",
              screenshot: null,
              screenshotSec: null
            });
          });
          card.appendChild(submitSegBtn);
        } else {
          const btnText = related.length > 0 ? "请求整段解释" : (autoMat ? "生成本段讲解" : "补充文本并讲解");
          const segBtn = el("button", "vcr-seg-explain", btnText);
          segBtn.type = "button";
          segBtn.addEventListener("click", () => {
            if (!autoMat) {
              state.manualTextOpen[item.segment_id] = true;
              renderReportIfOpen();
              return;
            }
            submitExplanation({
              sessionId: state.sessionId,
              epoch: state.sessionEpoch,
              kind: "report",
              time: Number(item.start_sec),
              segmentKey: sanitizeSegmentKey(item.segment_id, item.start_sec),
              title: extractCleanCourseTitle(),
              range: segRange,
              material: autoMat,
              question: "",
              screenshot: null,
              screenshotSec: null
            });
          });
          card.appendChild(segBtn);
        }
      }

      body.appendChild(card);
    });

    report.appendChild(body);
    report.appendChild(el("div", "vcr-footnote", "说明：排序分仅代表建议优先回看的相对顺序，不代表“未理解概率”。关闭本报告将立即取消待处理请求并销毁临时会话缓存。"));
    layer.appendChild(report);
  }

  async function openRecommendationReport(recData) {
    clearHintBubble();
    closeLivePanel();
    state.reportData = recData;
    state.reportOpen = true;
    renderReportIfOpen();
    const cfg = await refreshExplainSession(true);
    if (!state.reportOpen) return;
    renderReportIfOpen();
    if (cfg && cfg.configured && state.autoExplainProviderId && state.autoExplainProviderId === cfg.provider_id) {
      await explainMissingReportSegments();
    }
  }

  async function pollVisualHint() {
    if (!Review || !state.hintTracker || !state.activeVideo || state.cvPollInFlight) {
      return;
    }
    const v = state.activeVideo;
    if (document.hidden || v.paused || v.ended) {
      state.hintTracker.resetContinuity();
      return;
    }
    state.cvPollInFlight = true;
    const epoch = state.sessionEpoch;
    try {
      const resp = await apiCall("GET", "/api/cv/status");
      if (epoch !== state.sessionEpoch || !resp || !resp.ok || !resp.data) {
        if (state.hintTracker) state.hintTracker.resetContinuity();
        return;
      }
      if (resp.data.running && resp.data.session_id !== state.sessionId && !document.hidden && !v.paused && !v.ended) {
        await apiCall("POST", "/api/cv/sync", {
          session_id: state.sessionId,
          video_time: Number(v.currentTime || 0),
          is_playing: true,
          is_foreground: true,
          playback_rate: Number(v.playbackRate || 1.0)
        });
      }
      const hint = state.hintTracker.sample(buildTrackerView(v), resp.data);
      if (hint) {
        showHintBubble(hint);
      }
    } finally {
      state.cvPollInFlight = false;
    }
  }

  function bindVideoElement(video) {
    unbindCurrentVideo();
    state.activeVideo = video;
    initSessionForVideo(video);

    const onTimeUpdate = () => {
      if (!video.seeking && !state.isProgrammaticJump) {
        state.stablePlayheadSec = Number(video.currentTime || 0);
      }
      collectLiveDomSubtitle(video);
    };

    const onLoadedMetadata = () => {
      syncSessionMetadata(video);
    };

    const onSeeking = () => {
      if (state.isProgrammaticJump) {
        return;
      }
      if (state.hintTracker) {
        state.hintTracker.resetContinuity();
      }
      if (state.lastSeekFromSec === null) {
        state.lastSeekFromSec = state.stablePlayheadSec;
      }
    };

    const onSeeked = () => {
      if (state.isProgrammaticJump) {
        state.isProgrammaticJump = false;
        state.lastSeekFromSec = null;
        state.stablePlayheadSec = Number(video.currentTime || 0);
        return;
      }
      const fromSec = state.lastSeekFromSec !== null ? state.lastSeekFromSec : state.stablePlayheadSec;
      const toSec = Number(video.currentTime || 0);
      const delta = toSec - fromSec;
      state.lastSeekFromSec = null;
      state.stablePlayheadSec = toSec;
      if (state.hintTracker) {
        state.hintTracker.resetContinuity();
      }

      if (delta <= -5.0 && delta >= -45.0) {
        enqueueEvent("rewind", {
          video_time: fromSec,
          delta_sec: delta
        });
        flushEvents();
        if (state.hintTracker) {
          const hint = state.hintTracker.rewind(buildTrackerView(video));
          if (hint) {
            showHintBubble(hint);
          }
        }
      }
    };

    const onRateChange = () => {
      const currRate = Number(video.playbackRate || 1.0);
      const diff = currRate - state.lastPlaybackRate;
      if (diff <= -0.1) {
        enqueueEvent("speed_drop", {
          video_time: Number(video.currentTime || 0),
          delta_sec: diff
        });
        flushEvents();
      }
      state.lastPlaybackRate = currRate;
    };

    const onPause = () => {
      if (state.hintTracker) {
        state.hintTracker.resetContinuity();
      }
      apiCall("POST", "/api/cv/sync", {
        session_id: state.sessionId,
        video_time: Number(video.currentTime || 0),
        is_playing: false,
        is_foreground: !document.hidden,
        playback_rate: video.playbackRate
      });
      if (video.ended || video.seeking) {
        return;
      }
      state.pauseStartedWallMs = performance.now();
      state.pauseVideoSec = Number(video.currentTime || 0);
    };

    const onPlay = () => {
      if (state.pauseStartedWallMs !== null) {
        const durSec = (performance.now() - state.pauseStartedWallMs) / 1000.0;
        state.pauseStartedWallMs = null;
        if (durSec >= 3.0) {
          enqueueEvent("pause", {
            video_time: state.pauseVideoSec,
            duration_sec: durSec
          });
        }
      }
      flushEvents();
    };

    const onEnded = async () => {
      state.pauseStartedWallMs = null;
      if (state.hintTracker) {
        state.hintTracker.resetContinuity();
      }
      await flushEvents();
      await requestAndShowRecommendations();
    };

    video.addEventListener("loadedmetadata", onLoadedMetadata);
    video.addEventListener("timeupdate", onTimeUpdate);
    video.addEventListener("seeking", onSeeking);
    video.addEventListener("seeked", onSeeked);
    video.addEventListener("ratechange", onRateChange);
    video.addEventListener("pause", onPause);
    video.addEventListener("play", onPlay);
    video.addEventListener("ended", onEnded);

    state.cleanupFns.push(() => {
      video.removeEventListener("loadedmetadata", onLoadedMetadata);
      video.removeEventListener("timeupdate", onTimeUpdate);
      video.removeEventListener("seeking", onSeeking);
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("ratechange", onRateChange);
      video.removeEventListener("pause", onPause);
      video.removeEventListener("play", onPlay);
      video.removeEventListener("ended", onEnded);
    });
  }

  function unbindCurrentVideo() {
    while (state.cleanupFns.length > 0) {
      const fn = state.cleanupFns.pop();
      try {
        fn();
      } catch {
        // ignore
      }
    }
    state.activeVideo = null;
  }

  async function requestAndShowRecommendations(overrideTitle, overrideUrl) {
    await flushEvents();
    const epoch = state.sessionEpoch;
    const v = state.activeVideo || findLargestVisibleVideo();
    const dur = v && Number.isFinite(v.duration) && v.duration > 0 ? Number(v.duration) : null;
    const rawTitle = extractCleanCourseTitle();
    const bestTitle = (!rawTitle || rawTitle === "当前网课" || rawTitle === "Online Lesson") && overrideTitle
      ? overrideTitle.replace(/(_哔哩哔哩_bilibili|-哔哩哔哩|\s*-\s*YouTube)$/i, "").trim()
      : rawTitle;
    const resp = await apiCall("POST", "/api/recommend", {
      session_id: state.sessionId,
      video_url: overrideUrl || state.videoUrl,
      video_title: bestTitle,
      duration_sec: dur,
      current_video_time: v ? Number(v.currentTime || 0) : 0,
      subtitles: gatherBestSubtitles(v)
    });
    if (epoch === state.sessionEpoch && resp && resp.ok && resp.data) {
      await openRecommendationReport(resp.data);
      return resp.data;
    }
    return null;
  }

  document.addEventListener("visibilitychange", () => {
    if (!state.activeVideo) {
      return;
    }
    if (document.hidden) {
      if (state.hintTracker) state.hintTracker.resetContinuity();
      enqueueEvent("tab_hidden");
    } else {
      enqueueEvent("tab_visible");
    }
    flushEvents();
  });

  document.addEventListener("fullscreenchange", () => {
    if (state.studyHost && document.body) {
      const target = document.fullscreenElement || document.body;
      if (state.studyHost.parentNode !== target) {
        target.appendChild(state.studyHost);
      }
    }
  });

  window.addEventListener("vcr:trigger-recommend", () => {
    requestAndShowRecommendations();
  });

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || !msg.type) {
      return false;
    }
    const isTop = window === window.top;
    if (msg.type === "GET_PLAYER_STATE") {
      const v = state.activeVideo || findLargestVisibleVideo();
      if (v && !state.activeVideo) {
        bindVideoElement(v);
      }
      if (v) {
        const cfg = state.explainSession;
        sendResponse({
          mounted: true,
          sessionId: state.sessionId,
          videoUrl: state.videoUrl,
          currentTime: Number(v.currentTime || 0),
          duration: Number.isFinite(v.duration) ? Number(v.duration) : 0,
          playbackRate: Number(v.playbackRate || 1.0),
          pauseCount: state.pauseCount,
          rewindCount: state.rewindCount,
          autoExplain: Boolean(cfg && cfg.configured && state.autoExplainProviderId === cfg.provider_id),
          explainConfigured: Boolean(cfg && cfg.configured),
          explainReceiver: cfg ? cfg.receiver : "",
          explainModel: cfg ? cfg.model : ""
        });
        return false;
      }
      if (!isTop) {
        return false;
      }
      scheduleTimer(() => {
        sendResponse({
          mounted: false,
          sessionId: state.sessionId,
          videoUrl: state.videoUrl,
          currentTime: 0,
          duration: 0,
          playbackRate: null,
          pauseCount: 0,
          rewindCount: 0,
          autoExplain: false
        });
      }, 100);
      return true;
    }
    if (msg.type === "SET_AUTO_EXPLAIN") {
      const v = state.activeVideo || findLargestVisibleVideo();
      if (!v) return false;
      (async () => {
        if (!msg.enabled) {
          state.autoExplainProviderId = null;
          renderReportIfOpen();
          sendResponse({ ok: true, enabled: false });
          return;
        }
        const cfg = await refreshExplainSession(false);
        if (!cfg || !cfg.configured) {
          state.autoExplainProviderId = null;
          sendResponse({
            ok: false,
            enabled: false,
            message: (cfg && cfg.message) || "AI 讲解未配置"
          });
          return;
        }
        state.autoExplainProviderId = cfg.provider_id;
        renderReportIfOpen();
        sendResponse({
          ok: true,
          enabled: true,
          receiver: cfg.receiver,
          model: cfg.model
        });
      })();
      return true;
    }
    if (msg.type === "TRIGGER_RECOMMEND") {
      const v = state.activeVideo || findLargestVisibleVideo();
      if (!v && !isTop) {
        return false;
      }
      if (!v && isTop) {
        scheduleTimer(() => {
          requestAndShowRecommendations(msg.tabTitle, msg.tabUrl).then((data) => {
            sendResponse({ ok: Boolean(data), data });
          });
        }, 120);
        return true;
      }
      requestAndShowRecommendations(msg.tabTitle, msg.tabUrl).then((data) => {
        sendResponse({ ok: Boolean(data), data });
      });
      return true;
    }
    if (msg.type === "JUMP_TO_TIME") {
      const v = state.activeVideo || findLargestVisibleVideo();
      if (!v) {
        return false;
      }
      if (msg.startSec !== undefined) {
        state.isProgrammaticJump = true;
        v.currentTime = Number(msg.startSec);
        v.play().catch(() => {});
        enqueueEvent("click_rec", { video_time: Number(msg.startSec) });
        flushEvents();
        sendResponse({ ok: true });
      } else {
        sendResponse({ ok: false });
      }
      return false;
    }
    return false;
  });

  function scanAndMaintain() {
    const currUrl = cleanVideoUrl(location.href);
    const candidate = findLargestVisibleVideo();
    const currSrc = candidate
      ? (candidate.currentSrc || (typeof candidate.getAttribute === "function" ? candidate.getAttribute("src") || "" : ""))
      : "";

    if (
      candidate &&
      (candidate !== state.activeVideo ||
        currUrl !== state.videoUrl ||
        (currSrc && state.videoSrc && currSrc !== state.videoSrc))
    ) {
      bindVideoElement(candidate);
    } else if (state.activeVideo && !document.contains(state.activeVideo)) {
      unbindCurrentVideo();
    }

    if (state.activeVideo) {
      if (!state.videoSrc && currSrc) {
        state.videoSrc = currSrc;
      }
      flushEvents();
    }
  }

  scanAndMaintain();
  setInterval(scanAndMaintain, 2500);
  setInterval(pollVisualHint, 500);

  const observer = new MutationObserver(() => {
    if (!state.activeVideo || !document.contains(state.activeVideo)) {
      const v = findLargestVisibleVideo();
      if (v) {
        bindVideoElement(v);
      }
    }
  });
  observer.observe(document.documentElement, { childList: true, subtree: true });
})();
