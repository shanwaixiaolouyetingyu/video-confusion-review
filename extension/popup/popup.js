const serviceBadge = document.getElementById("service-badge");
const cvToggle = document.getElementById("cv-toggle");
const calibLabel = document.getElementById("calib-label");
const calibPct = document.getElementById("calib-pct");
const calibBar = document.getElementById("calib-bar");
const scvBar = document.getElementById("scv-bar");
const scvState = document.getElementById("scv-state");
const mScv = document.getElementById("m-scv");
const mFlowAu = document.getElementById("m-flow-au");
const mAway = document.getElementById("m-away");
const mVideo = document.getElementById("m-video");
const btnRecommend = document.getElementById("btn-recommend");
const btnOpenTutor = document.getElementById("btn-open-tutor");
const recContainer = document.getElementById("rec-container");

let activeTabId = null;
let activeTabUrl = "https://live-course.local/watch";
let activeTabTitle = "当前网课";
let currentSessionId = "sess_popup_default";
let currentVideoTime = 0;
let currentDurationSec = null;
let togglePending = false;
let triedAutoInject = false;
let statusInFlight = false;
let pollTick = 0;

function apiCall(method, path, body) {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage({ type: "API_REQUEST", method, path, body }, (resp) => {
      if (chrome.runtime.lastError || !resp) {
        resolve({ ok: false });
        return;
      }
      resolve(resp);
    });
  });
}

function formatMMSS(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

async function tryInjectContentScript(tabId) {
  if (triedAutoInject || !chrome.scripting) return;
  triedAutoInject = true;
  try {
    await chrome.scripting.insertCSS({
      target: { tabId, allFrames: true },
      files: ["overlay.css"]
    }).catch(() => {});
    await chrome.scripting.executeScript({
      target: { tabId, allFrames: true },
      files: ["content.js"]
    });
  } catch {
    // chrome:// 等受保护内部页面不可注入，正常忽略
  }
}

async function queryActiveTabPlayer() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tabs || tabs.length === 0) {
    return;
  }
  activeTabId = tabs[0].id;
  if (tabs[0].url && /^https?:/i.test(tabs[0].url)) {
    activeTabUrl = tabs[0].url;
  }
  if (tabs[0].title) {
    activeTabTitle = tabs[0].title;
  }

  return new Promise((resolve) => {
    try {
      chrome.tabs.sendMessage(activeTabId, { type: "GET_PLAYER_STATE" }, async (resp) => {
        if (chrome.runtime.lastError || !resp) {
          await tryInjectContentScript(activeTabId);
          mVideo.textContent = "自动挂载中";
          resolve();
          return;
        }
        if (resp.mounted) {
          currentSessionId = resp.sessionId || currentSessionId;
          currentVideoTime = resp.currentTime || 0;
          currentDurationSec = resp.duration > 0 ? resp.duration : currentDurationSec;
          mVideo.textContent = formatMMSS(resp.currentTime);
        } else {
          mVideo.textContent = "无视频";
        }
        resolve();
      });
    } catch {
      mVideo.textContent = "未挂载";
      resolve();
    }
  });
}

async function refreshStatus() {
  if (statusInFlight) return;
  statusInFlight = true;
  try {
    if (pollTick % 4 === 0) {
      await queryActiveTabPlayer();
    }
    pollTick += 1;
    const resp = await apiCall("GET", "/api/cv/status");
    if (!resp.ok) {
      serviceBadge.textContent = "后端离线";
      serviceBadge.className = "badge offline";
      return;
    }

    serviceBadge.textContent = "本地在线";
    serviceBadge.className = "badge online";

    const st = resp.data;
    if (!togglePending) {
      cvToggle.checked = Boolean(st.running);
    }
    // 若摄像头已在运行，但页面刚完成自动挂载获得了真实课程 sessionId，自动将视觉流无缝绑定到当前课程会话
    if (st.running && currentSessionId !== "sess_popup_default" && st.session_id !== currentSessionId) {
      apiCall("POST", "/api/cv/sync", {
        session_id: currentSessionId,
        video_time: currentVideoTime,
        is_playing: true,
        playback_rate: 1.0
      });
    }

    if (st.error && !st.running) {
      calibLabel.textContent = st.error.slice(0, 26);
      calibPct.textContent = "已降级";
      calibBar.style.width = "0%";
      if (scvBar) scvBar.style.width = "0%";
      mAway.textContent = "仅行为";
      return;
    }

    if (!st.running) {
      calibLabel.textContent = "个人中性基线校准 (15s)";
      calibPct.textContent = "待开启";
      calibBar.style.width = "0%";
      if (scvBar) scvBar.style.width = "0%";
      if (scvState) {
        scvState.textContent = "未启动";
        scvState.style.color = "#94a3b8";
      }
      mScv.textContent = "0.00";
      mFlowAu.textContent = "0.00 / 0.00";
      mAway.textContent = "关闭";
      return;
    }

    const prog = Math.round((st.calibration_progress || 0) * 100);
    calibBar.style.width = `${prog}%`;
    if (st.calibrating) {
      calibLabel.textContent = "正在采集 15s 中性基线...";
      calibPct.textContent = `${prog}%`;
    } else {
      calibLabel.textContent = "个人中性基线已锁定";
      calibPct.textContent = `100% (${(st.fps || 30).toFixed(0)}FPS)`;
    }

    if (st.latest_point) {
      const pt = st.latest_point;
      const scvVal = Number(pt.s_cv_calibrated || 0);
      mScv.textContent = scvVal.toFixed(2);
      mFlowAu.textContent = `${Number(pt.flow_micro_score || 0).toFixed(2)} / ${Number(pt.au_confusion_score || 0).toFixed(2)}`;
      mAway.textContent = pt.is_away ? "离席过滤" : "专注在席";

      if (scvBar && scvState) {
        scvBar.style.width = `${Math.min(100, Math.round(scvVal * 100))}%`;
        if (scvVal >= 0.70) {
          scvBar.style.background = "#ef4444";
          scvState.textContent = "高度困惑 (建议回看)";
          scvState.style.color = "#f87171";
          mScv.style.color = "#f87171";
        } else if (scvVal >= 0.45) {
          scvBar.style.background = "#f59e0b";
          scvState.textContent = "轻中度困惑";
          scvState.style.color = "#fbbf24";
          mScv.style.color = "#fbbf24";
        } else {
          scvBar.style.background = "#10b981";
          scvState.textContent = "专注平稳";
          scvState.style.color = "#34d399";
          mScv.style.color = "#f8fafc";
        }
      }
    }
  } finally {
    statusInFlight = false;
  }
}

cvToggle.addEventListener("change", async () => {
  togglePending = true;
  try {
    if (cvToggle.checked) {
      await apiCall("POST", "/api/cv/start", {
        session_id: currentSessionId,
        camera_index: 0,
        initial_video_time: currentVideoTime
      });
    } else {
      await apiCall("POST", "/api/cv/stop", { session_id: currentSessionId });
    }
  } finally {
    togglePending = false;
    setTimeout(refreshStatus, 200);
  }
});

function renderPopupRecommendations(recData) {
  recContainer.innerHTML = "";
  const items = (recData && recData.recommendations) || [];
  const isPriorOnly = recData && recData.mode === "cold_start_prior";
  items.slice(0, 2).forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "rec-item";
    const pct = Math.round((item.score || 0) * 100);
    const badgeTxt = isPriorOnly ? `先验 ${pct}%` : `${pct}%`;
    btn.innerHTML = `
      <div class="rec-top">
        <span><span class="rec-time">${item.formatted_time}</span>${item.title}</span>
        <span style="color:#fbbf24;font-size:11px;">${badgeTxt}</span>
      </div>
      <div class="rec-reason">${item.reason}</div>
    `;
    btn.addEventListener("click", () => {
      if (activeTabId) {
        chrome.tabs.sendMessage(activeTabId, {
          type: "JUMP_TO_TIME",
          startSec: item.start_sec
        });
      }
    });
    recContainer.appendChild(btn);
  });
}

btnRecommend.addEventListener("click", async () => {
  btnRecommend.textContent = "正在融合计算 Top-2 片段...";
  const fallbackPayload = {
    session_id: currentSessionId,
    video_url: activeTabUrl,
    video_title: activeTabTitle,
    duration_sec: currentDurationSec,
    current_video_time: currentVideoTime
  };
  if (activeTabId) {
    chrome.tabs.sendMessage(
      activeTabId,
      { type: "TRIGGER_RECOMMEND", tabTitle: activeTabTitle, tabUrl: activeTabUrl },
      async (resp) => {
        btnRecommend.textContent = "生成本节 Top-2 复习建议";
        if (!chrome.runtime.lastError && resp && resp.ok && resp.data) {
          renderPopupRecommendations(resp.data);
        } else {
          const direct = await apiCall("POST", "/api/recommend", fallbackPayload);
          if (direct.ok && direct.data) {
            renderPopupRecommendations(direct.data);
          }
        }
      }
    );
  } else {
    const direct = await apiCall("POST", "/api/recommend", fallbackPayload);
    btnRecommend.textContent = "生成本节 Top-2 复习建议";
    if (direct.ok && direct.data) {
      renderPopupRecommendations(direct.data);
    }
  }
});

if (btnOpenTutor) {
  btnOpenTutor.addEventListener("click", () => {
    chrome.tabs.create({ url: "http://127.0.0.1:8765/tutor" });
  });
}

refreshStatus();
setInterval(refreshStatus, 220);
