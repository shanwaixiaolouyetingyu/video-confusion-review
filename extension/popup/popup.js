const serviceBadge = document.getElementById("service-badge");
const cvToggle = document.getElementById("cv-toggle");
const calibLabel = document.getElementById("calib-label");
const calibPct = document.getElementById("calib-pct");
const calibBar = document.getElementById("calib-bar");
const scvBar = document.getElementById("scv-bar");
const scvState = document.getElementById("scv-state");
const mScv = document.getElementById("m-scv");
const mFlowAu = document.getElementById("m-flow-au");
const mMouth = document.getElementById("m-mouth");
const mSaccade = document.getElementById("m-saccade");
const mVis = document.getElementById("m-vis");
const mFps = document.getElementById("m-fps");
const mAway = document.getElementById("m-away");
const mVideo = document.getElementById("m-video");
const mBehCounts = document.getElementById("m-beh-counts");
const mRate = document.getElementById("m-rate");
const mTrend = document.getElementById("m-trend");
const trendLine = document.getElementById("trend-line");
const autoExplainToggle = document.getElementById("auto-explain-toggle");
const autoExplainDesc = document.getElementById("auto-explain-desc");
const btnRecommend = document.getElementById("btn-recommend");
const recContainer = document.getElementById("rec-container");

let activeTabId = null;
let activeTabUrl = "https://live-course.local/watch";
let activeTabTitle = "当前网课";
let currentSessionId = "sess_popup_default";
let currentVideoTime = 0;
let currentDurationSec = null;
let togglePending = false;
let autoTogglePending = false;
let triedAutoInject = false;
let statusInFlight = false;
let pollTick = 0;
const trendSamples = [];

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

function fmtMetric(val) {
  return typeof val === "number" && Number.isFinite(val) ? val.toFixed(2) : "暂无数据";
}

function updateTrendDisplay() {
  const cutoff = Date.now() - 60000;
  while (trendSamples.length > 0 && trendSamples[0].ts < cutoff) {
    trendSamples.shift();
  }
  if (trendSamples.length === 0) {
    mTrend.textContent = "暂无数据";
    if (trendLine && typeof trendLine.setAttribute === "function") {
      trendLine.setAttribute("points", "");
    }
    return;
  }
  const vals = trendSamples.map((x) => x.v);
  const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
  const peak = Math.max(...vals);
  const nowTs = Date.now();
  const recent = trendSamples.filter((x) => nowTs - x.ts <= 8000).map((x) => x.v);
  const earlier = trendSamples.filter((x) => nowTs - x.ts > 8000 && nowTs - x.ts <= 20000).map((x) => x.v);
  let phase = "平稳";
  if (recent.length >= 4) {
    const rAvg = recent.reduce((a, b) => a + b, 0) / recent.length;
    const eAvg = earlier.length >= 3 ? earlier.reduce((a, b) => a + b, 0) / earlier.length : rAvg;
    const slope = rAvg - eAvg;
    if (rAvg >= 0.60 && Math.abs(slope) < 0.12) {
      phase = "持续困惑中";
    } else if (slope >= 0.12 && rAvg >= 0.35) {
      phase = "困惑上升 ↑";
    } else if (slope <= -0.12 && eAvg >= 0.40) {
      phase = "正在缓解 ↓";
    }
  }
  mTrend.textContent = `${phase} · 均 ${avg.toFixed(2)} / 峰 ${peak.toFixed(2)}`;
  if (trendLine && typeof trendLine.setAttribute === "function") {
    const pts = trendSamples
      .map((item, idx) => {
        const x = trendSamples.length === 1 ? 60 : (idx / (trendSamples.length - 1)) * 120;
        const y = 26 - Math.max(0, Math.min(1, item.v)) * 24;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
    trendLine.setAttribute("points", pts);
  }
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
      files: ["review.js", "content.js"]
    });
  } catch {
    // 受保护内部页面不可注入，正常忽略
  }
}

async function queryActiveTabPlayer() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tabs || tabs.length === 0) {
    mBehCounts.textContent = "暂无数据";
    mRate.textContent = "暂无数据";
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
          mBehCounts.textContent = "暂无数据";
          mRate.textContent = "暂无数据";
          resolve();
          return;
        }
        if (resp.mounted) {
          currentSessionId = resp.sessionId || currentSessionId;
          currentVideoTime = resp.currentTime || 0;
          currentDurationSec = resp.duration > 0 ? resp.duration : currentDurationSec;
          mVideo.textContent = formatMMSS(resp.currentTime);
          const pCnt = typeof resp.pauseCount === "number" ? resp.pauseCount : 0;
          const rCnt = typeof resp.rewindCount === "number" ? resp.rewindCount : 0;
          mBehCounts.textContent = `${pCnt} 次 / ${rCnt} 次`;
          mRate.textContent = typeof resp.playbackRate === "number" ? `${resp.playbackRate.toFixed(2).replace(/\.00$/, ".0")}x` : "暂无数据";
          if (!autoTogglePending) {
            autoExplainToggle.checked = Boolean(resp.autoExplain);
          }
          if (resp.autoExplain && resp.explainReceiver) {
            autoExplainDesc.textContent = `已授权本节 → ${resp.explainReceiver} (${resp.explainModel})`;
          } else {
            autoExplainDesc.textContent = "默认关闭；仅授权本节课程与当前模型自动发字幕";
          }
        } else {
          mVideo.textContent = "暂无数据";
          mBehCounts.textContent = "暂无数据";
          mRate.textContent = "暂无数据";
          if (!autoTogglePending) autoExplainToggle.checked = false;
        }
        resolve();
      });
    } catch {
      mVideo.textContent = "暂无数据";
      mBehCounts.textContent = "暂无数据";
      mRate.textContent = "暂无数据";
      resolve();
    }
  });
}

function clearLiveScore(label) {
  mScv.textContent = "暂无数据";
  mScv.style.color = "#94a3b8";
  mFlowAu.textContent = "暂无数据";
  mMouth.textContent = "暂无数据";
  mSaccade.textContent = "暂无数据";
  mVis.textContent = "暂无数据";
  mFps.textContent = "暂无数据";
  mAway.textContent = "暂无数据";
  if (scvBar) scvBar.style.width = "0%";
  if (scvState) {
    scvState.textContent = label;
    scvState.style.color = "#94a3b8";
  }
  trendSamples.length = 0;
  updateTrendDisplay();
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
      clearLiveScore("后端离线");
      calibLabel.textContent = "等待连接";
      calibPct.textContent = "暂无数据";
      calibBar.style.width = "0%";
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
    if (st.error && !st.running) {
      clearLiveScore("仅行为");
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
      clearLiveScore("未启动");
      return;
    }

    const prog = Math.round((st.calibration_progress || 0) * 100);
    calibBar.style.width = `${prog}%`;
    mFps.textContent = typeof st.fps === "number" && st.fps > 0 ? `${st.fps.toFixed(0)} FPS` : "暂无数据";
    if (st.calibrating) {
      calibLabel.textContent = "校准中，请自然看向视频（至少 15 秒）";
      calibPct.textContent = `${prog}%`;
      clearLiveScore("校准中");
      mFps.textContent = typeof st.fps === "number" && st.fps > 0 ? `${st.fps.toFixed(0)} FPS` : "暂无数据";
      return;
    } else {
      calibLabel.textContent = "个人中性基线已锁定";
      calibPct.textContent = "100%";
    }

    if (!st.latest_point) return clearLiveScore("等待采样");
    {
      const pt = st.latest_point;
      const scvVal = Number(pt.s_cv_calibrated || 0);
      mScv.textContent = scvVal.toFixed(2);
      const flowTxt = fmtMetric(pt.flow_micro_score);
      const auTxt = fmtMetric(pt.au_confusion_score);
      mFlowAu.textContent = flowTxt === "暂无数据" && auTxt === "暂无数据" ? "暂无数据" : `${flowTxt} / ${auTxt}`;
      mMouth.textContent = fmtMetric(pt.mouth_press_score);
      mSaccade.textContent = fmtMetric(pt.regressive_saccade_score);
      mVis.textContent = fmtMetric(pt.vis_confidence);
      mAway.textContent = pt.is_away ? "离席过滤" : (pt.is_zoning_out ? "疑似发呆(已解耦)" : "专注在席");

      if (!pt.is_away) {
        trendSamples.push({ ts: Date.now(), v: scvVal });
      }
      updateTrendDisplay();

      if (scvBar && scvState) {
        scvBar.style.width = `${Math.min(100, Math.round(scvVal * 100))}%`;
        if (scvVal >= 0.70) {
          scvBar.style.background = "#ef4444";
          scvState.textContent = "视觉信号偏高";
          scvState.style.color = "#f87171";
          mScv.style.color = "#f87171";
        } else if (scvVal >= 0.45) {
          scvBar.style.background = "#f59e0b";
          scvState.textContent = "信号中等波动";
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
    if (typeof setTimeout === "function") setTimeout(refreshStatus, 200);
  }
});

autoExplainToggle.addEventListener("change", () => {
  if (!activeTabId) {
    autoExplainToggle.checked = false;
    autoExplainDesc.textContent = "请先在当前标签页打开含视频的课程页面";
    return;
  }
  autoTogglePending = true;
  chrome.tabs.sendMessage(
    activeTabId,
    { type: "SET_AUTO_EXPLAIN", enabled: Boolean(autoExplainToggle.checked) },
    (resp) => {
      autoTogglePending = false;
      if (chrome.runtime.lastError || !resp || !resp.ok) {
        autoExplainToggle.checked = false;
        autoExplainDesc.textContent = (resp && resp.message) || "未能开启：请确认当前页面含课程视频且后端已配置模型";
        return;
      }
      if (resp.enabled) {
        autoExplainDesc.textContent = `已授权本节 → ${resp.receiver} (${resp.model})`;
      } else {
        autoExplainDesc.textContent = "已关闭课后自动讲解";
      }
    }
  );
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
    const badgeTxt = isPriorOnly ? `先验排序 ${pct}%` : `综合排序 ${pct}%`;
    const timeTxt = item.formatted_time || formatMMSS(item.start_sec);

    const top = document.createElement("div");
    top.className = "rec-top";
    const left = document.createElement("span");
    const badgeTime = document.createElement("span");
    badgeTime.className = "rec-time";
    badgeTime.textContent = timeTxt;
    left.appendChild(badgeTime);
    left.appendChild(document.createTextNode(String(item.title || "")));

    const right = document.createElement("span");
    right.style.color = "#fbbf24";
    right.style.fontSize = "11px";
    right.textContent = badgeTxt;

    top.appendChild(left);
    top.appendChild(right);

    const reason = document.createElement("div");
    reason.className = "rec-reason";
    reason.textContent = String(item.reason || "");

    btn.appendChild(top);
    btn.appendChild(reason);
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
  btnRecommend.textContent = "正在融合计算 Top-2 复习报告...";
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
        btnRecommend.textContent = "生成本节 Top-2 复习报告";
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
    btnRecommend.textContent = "生成本节 Top-2 复习报告";
    if (direct.ok && direct.data) {
      renderPopupRecommendations(direct.data);
    }
  }
});

refreshStatus();
setInterval(refreshStatus, 220);
