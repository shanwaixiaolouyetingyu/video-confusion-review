(() => {
  if (window.__VCR_CONTENT_MOUNTED__) {
    return;
  }
  window.__VCR_CONTENT_MOUNTED__ = true;
  document.documentElement.dataset.vcrExtensionActive = "1";

  const state = {
    sessionId: `sess_${Math.random().toString(36).slice(2, 10)}`,
    videoUrl: cleanVideoUrl(location.href),
    activeVideo: null,
    cleanupFns: [],
    eventQueue: [],
    stablePlayheadSec: 0,
    lastSeekFromSec: null,
    lastPlaybackRate: 1.0,
    pauseStartedWallMs: null,
    pauseVideoSec: 0,
    isProgrammaticJump: false,
    segments: [],
    liveSubtitles: [],
    lastLiveSubText: "",
    overlayEl: null
  };

  function cleanVideoUrl(rawUrl) {
    try {
      const u = new URL(rawUrl);
      // 保留 B站 ?p=、YouTube ?v= 等核心课程标识，去除瞬态 hash
      return `${u.origin}${u.pathname}${u.search}`;
    } catch {
      return rawUrl;
    }
  }

  function apiCall(method, path, body) {
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage({ type: "API_REQUEST", method, path, body }, (resp) => {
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
    // 1. 优先读取页面内嵌结构化字幕脚本（如测试页或课程平台暴露的数据）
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

    // 2. 读取标准 HTML5 <video> TextTracks 字幕队列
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

  async function syncSessionMetadata(video) {
    if (!video) return;
    const dur = Number.isFinite(video.duration) && video.duration > 0 ? Number(video.duration) : null;
    const subtitles = gatherBestSubtitles(video);
    const resp = await apiCall("POST", "/api/session/start", {
      session_id: state.sessionId,
      video_url: state.videoUrl,
      video_title: extractCleanCourseTitle(),
      duration_sec: dur,
      subtitles
    });
    if (resp && resp.ok && resp.data && Array.isArray(resp.data.segments)) {
      state.segments = resp.data.segments;
    }
  }

  async function initSessionForVideo(video) {
    state.sessionId = `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    state.videoUrl = cleanVideoUrl(location.href);
    state.eventQueue = [];
    state.liveSubtitles = [];
    state.lastLiveSubText = "";
    state.stablePlayheadSec = Number(video.currentTime || 0);
    state.lastPlaybackRate = Number(video.playbackRate || 1.0);
    state.pauseStartedWallMs = null;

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
    if (batch.length === 0 && !v) {
      return;
    }
    await apiCall("POST", "/api/events", {
      session_id: state.sessionId,
      current_video_time: v ? Number(v.currentTime || 0) : 0,
      is_playing: v ? (!v.paused && !v.ended) : false,
      playback_rate: v ? Number(v.playbackRate || 1.0) : 1.0,
      events: batch
    });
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

      // 识别 5–45 秒局部回拖（Spec 4.3.2）
      if (delta <= -5.0 && delta >= -45.0) {
        enqueueEvent("rewind", {
          video_time: fromSec,
          delta_sec: delta
        });
        flushEvents();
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
          flushEvents();
        }
      }
    };

    const onEnded = async () => {
      state.pauseStartedWallMs = null;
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

  function positionOverlayNearVideo() {
    if (!state.overlayEl || !state.activeVideo) {
      return;
    }
    const rect = state.activeVideo.getBoundingClientRect();
    const rightGap = Math.max(16, window.innerWidth - rect.right + 16);
    const bottomGap = Math.max(20, window.innerHeight - rect.bottom + 54);
    state.overlayEl.style.right = `${Math.min(window.innerWidth - 344, rightGap)}px`;
    state.overlayEl.style.bottom = `${Math.min(window.innerHeight - 220, bottomGap)}px`;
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

  function renderRecommendationOverlay(recData) {
    if (state.overlayEl) {
      state.overlayEl.remove();
      state.overlayEl = null;
    }
    const items = (recData && recData.recommendations) || [];
    if (items.length === 0) {
      return;
    }

    const container = document.createElement("div");
    container.id = "vcr-recommend-overlay";

    const header = document.createElement("div");
    header.className = "vcr-header";
    header.innerHTML = `
      <div class="vcr-title-wrap">
        <span class="vcr-dot"></span>
        <span class="vcr-heading">本节重点复习建议 (Top-2)</span>
        <span class="vcr-mode-tag">${modeLabel(recData.mode)}</span>
      </div>
      <button class="vcr-close-btn" title="关闭">×</button>
    `;
    header.querySelector(".vcr-close-btn").addEventListener("click", () => {
      container.remove();
      state.overlayEl = null;
    });

    const cardsWrap = document.createElement("div");
    cardsWrap.className = "vcr-cards";

    items.slice(0, 2).forEach((item) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "vcr-card";
      card.dataset.startSec = String(item.start_sec);
      card.dataset.segmentId = item.segment_id;

      const scorePct = Math.round(Number(item.score || 0) * 100);
      const pillLabel = recData.mode === "cold_start_prior" ? `先验难度 ${scorePct}%` : `困惑度 ${scorePct}%`;
      card.innerHTML = `
        <div class="vcr-card-top">
          <div class="vcr-card-main">
            <span class="vcr-time-badge">${item.formatted_time}</span>
            <span class="vcr-seg-title">${item.title}</span>
          </div>
          <span class="vcr-score-pill">${pillLabel}</span>
        </div>
        <div class="vcr-reason">${item.reason}</div>
      `;

      card.addEventListener("click", async () => {
        const v = state.activeVideo || findLargestVisibleVideo();
        if (v) {
          state.isProgrammaticJump = true;
          v.currentTime = Number(item.start_sec);
          v.play().catch(() => {});
        }
        cardsWrap.querySelectorAll(".vcr-card").forEach((c) => c.classList.remove("vcr-jumped"));
        card.classList.add("vcr-jumped");
        card.querySelector(".vcr-score-pill").textContent = `已跳回 ${item.formatted_time}`;

        enqueueEvent("click_rec", {
          video_time: Number(item.start_sec)
        });
        await flushEvents();
      });

      cardsWrap.appendChild(card);
    });

    const footer = document.createElement("div");
    footer.className = "vcr-footer-hint";
    footer.innerHTML = `
      <span>点击卡片精准跳回讲解起点</span>
      <span>端侧隐私保护</span>
    `;

    container.appendChild(header);
    container.appendChild(cardsWrap);
    container.appendChild(footer);

    const mountRoot = document.fullscreenElement || document.body;
    mountRoot.appendChild(container);
    state.overlayEl = container;
    positionOverlayNearVideo();
  }

  async function requestAndShowRecommendations(overrideTitle, overrideUrl) {
    await flushEvents();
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
    if (resp && resp.ok && resp.data) {
      renderRecommendationOverlay(resp.data);
      return resp.data;
    }
    return null;
  }

  // 监听切屏事件（Spec 4.3.2）
  document.addEventListener("visibilitychange", () => {
    if (!state.activeVideo) {
      return;
    }
    if (document.hidden) {
      enqueueEvent("tab_hidden");
    } else {
      enqueueEvent("tab_visible");
    }
    flushEvents();
  });

  window.addEventListener("resize", positionOverlayNearVideo);
  window.addEventListener("scroll", positionOverlayNearVideo, { passive: true });

  // 支持测试页自定义事件触发推荐
  window.addEventListener("vcr:trigger-recommend", () => {
    requestAndShowRecommendations();
  });

  // 响应扩展 Popup 消息（兼容多层 iframe 视频播放器，如超星学习通/中国大学MOOC/嵌入式B站）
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
        sendResponse({
          mounted: true,
          sessionId: state.sessionId,
          videoUrl: state.videoUrl,
          currentTime: Number(v.currentTime || 0),
          duration: Number.isFinite(v.duration) ? Number(v.duration) : 0
        });
        return false;
      }
      // 子 iframe 若无 <video> 直接忽略，让真正含 <video> 的 iframe 抢先响应
      if (!isTop) {
        return false;
      }
      // 顶层窗口若自身无 <video>，延迟 100ms 兜底返回，优先让含 <video> 的子 iframe 响应
      setTimeout(() => {
        sendResponse({
          mounted: false,
          sessionId: state.sessionId,
          videoUrl: state.videoUrl,
          currentTime: 0,
          duration: 0
        });
      }, 100);
      return true;
    }
    if (msg.type === "TRIGGER_RECOMMEND") {
      const v = state.activeVideo || findLargestVisibleVideo();
      if (!v && !isTop) {
        return false;
      }
      if (!v && isTop) {
        setTimeout(() => {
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

  // 定时扫描主 <video> 与 SPA 路由切换（如 B 站切 P、YouTube 切课）并同步播放时钟
  function scanAndMaintain() {
    const currUrl = cleanVideoUrl(location.href);
    const candidate = findLargestVisibleVideo();

    if (candidate && (candidate !== state.activeVideo || currUrl !== state.videoUrl)) {
      bindVideoElement(candidate);
    } else if (state.activeVideo && !document.contains(state.activeVideo)) {
      unbindCurrentVideo();
    }

    if (state.activeVideo) {
      flushEvents();
      positionOverlayNearVideo();
    }
  }

  scanAndMaintain();
  setInterval(scanAndMaintain, 2500);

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
