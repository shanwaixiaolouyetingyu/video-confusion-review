const API_BASE = "http://127.0.0.1:8765";

async function forwardApiRequest(method, path, body, extraHeaders) {
  const url = `${API_BASE}${path}`;
  const headers = {
    "Content-Type": "application/json"
  };
  if (extraHeaders && typeof extraHeaders === "object") {
    for (const [k, v] of Object.entries(extraHeaders)) {
      if (typeof v === "string" && v) {
        headers[k] = v;
      }
    }
  }
  const options = {
    method: method || "GET",
    headers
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

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type !== "API_REQUEST") return false;
  forwardApiRequest(message.method, message.path, message.body, message.headers).then(sendResponse);
  return true;
});
