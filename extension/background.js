const API_BASE = "http://127.0.0.1:8765";

// 记录可选 tabCapture 音频流桥接状态（用于无字幕课程降级转写扩展）
const audioBridgeTabs = new Map();

async function forwardApiRequest(method, path, body) {
  const url = `${API_BASE}${path}`;
  const options = {
    method: method || "GET",
    headers: {
      "Content-Type": "application/json"
    }
  };
  if (body !== undefined && body !== null && method !== "GET") {
    options.body = JSON.stringify(body);
  }
  try {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    return {
      ok: resp.ok,
      status: resp.status,
      data
    };
  } catch (err) {
    return {
      ok: false,
      status: 0,
      error: err && err.message ? err.message : "本地端侧服务未启动 (127.0.0.1:8765)"
    };
  }
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || !message.type) {
    return false;
  }

  if (message.type === "API_REQUEST") {
    forwardApiRequest(message.method, message.path, message.body).then(sendResponse);
    return true;
  }

  if (message.type === "TAB_AUDIO_BRIDGE_STATUS") {
    const tabId = message.tabId || (sender.tab && sender.tab.id);
    sendResponse({
      ok: true,
      supported: Boolean(chrome.tabCapture),
      capturing: tabId ? Boolean(audioBridgeTabs.get(tabId)) : false
    });
    return false;
  }

  if (message.type === "TOGGLE_TAB_AUDIO_BRIDGE") {
    const tabId = message.tabId || (sender.tab && sender.tab.id);
    const nextState = !audioBridgeTabs.get(tabId);
    if (tabId) {
      audioBridgeTabs.set(tabId, nextState);
    }
    sendResponse({
      ok: true,
      capturing: nextState,
      note: nextState ? "已就绪：无字幕课程音频流降级桥接通道开启" : "音频流桥接已关闭"
    });
    return false;
  }

  return false;
});

chrome.tabs.onRemoved.addListener((tabId) => {
  audioBridgeTabs.delete(tabId);
});
