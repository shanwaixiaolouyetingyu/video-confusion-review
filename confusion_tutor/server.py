#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
困惑解答 · 本地服务
------------------------------------------------
1) 把当前目录作为静态站点（./index.html 与 ./assets）
2) 提供 /api/chat 代理，把请求转发到任意 OpenAI 兼容接口
   —— 这样可以绕开浏览器的 CORS 限制，也不会把 Key 暴露在网页源码里
启动：python3 server.py（或双击 启动脚本）
"""

import json
import mimetypes
import os
import socket
import sys
import threading
import urllib.error
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".mjs")

PREFERRED_PORTS = [8765, 8766, 8767, 8800, 8899]


def trim(text, limit=600):
    text = (text or "").replace("\n", " ")
    return text[:limit] + ("…" if len(text) > limit else "")


class Handler(SimpleHTTPRequestHandler):
    server_version = "ConfusionTutor/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    # 只打印关键日志，静态请求静默
    def log_message(self, fmt, *args):
        try:
            line = fmt % args
        except Exception:
            line = str(fmt)
        if "/api/chat" in line:
            sys.stderr.write("  [AI] " + line + "\n")

    def end_headers(self):
        if self.path.endswith((".html", "/")) or self.path == "":
            self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def _json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        if self.path.split("?")[0] != "/api/chat":
            return self.send_error(404, "Not Found")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except Exception as exc:
            return self._json(400, {"ok": False, "error": "请求体解析失败：%s" % exc})

        base = (payload.get("baseUrl") or "").strip().rstrip("/")
        key = (payload.get("apiKey") or "").strip()
        model = (payload.get("model") or "").strip()
        messages = payload.get("messages") or []

        if not base or not model:
            return self._json(400, {"ok": False, "error": "请先填写接口地址和模型 ID"})
        if not key:
            return self._json(400, {"ok": False, "error": "请先填写 API Key"})

        url = base if base.endswith("/chat/completions") else base + "/chat/completions"
        body = {"model": model, "messages": messages, "stream": False}
        if payload.get("thinkingDisabled"):
            body["thinking"] = {"type": "disabled"}

        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + key,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=150) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            return self._json(502, {"ok": False, "error": "接口返回 %s：%s" % (exc.code, trim(raw))})
        except urllib.error.URLError as exc:
            return self._json(502, {"ok": False, "error": "连接接口失败：%s（检查网络或接口地址）" % exc.reason})
        except Exception as exc:
            return self._json(502, {"ok": False, "error": "调用失败：%s" % exc})

        try:
            obj = json.loads(raw)
            content = obj["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            if not content:
                raise ValueError("空回复")
        except Exception:
            return self._json(502, {"ok": False, "error": "回复解析失败：%s" % trim(raw)})

        return self._json(200, {"ok": True, "content": content, "model": model})


def pick_port():
    for port in PREFERRED_PORTS:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


def main():
    port = pick_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = "http://localhost:%d/" % port
    print("=" * 46)
    print("  困惑解答 · 学习视频智能助教")
    print("  已在浏览器打开：" + url)
    print("  关闭本窗口即停止服务")
    print("=" * 46)
    threading.Timer(0.9, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")


if __name__ == "__main__":
    main()
