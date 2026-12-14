(() => {
  // Stateless helpers plus one signal tracker per video. Never mix visual samples with course requests.
  class HintTracker {
    constructor() {
      this.seen = new Set();
      this.rewinds = [];
      this.lastHint = -Infinity;
      this.resetContinuity();
    }

    resetContinuity() {
      this.since = null;
      this.lastSample = -Infinity;
    }

    offer(view, reason) {
      if (!view.playing || view.now - this.lastHint < 90000 || this.seen.has(view.segmentKey)) return null;
      this.lastHint = view.now;
      this.seen.add(view.segmentKey);
      this.rewinds = [];
      this.resetContinuity();
      return {time: view.time, segmentKey: view.segmentKey, reason};
    }

    sample(view, status) {
      const point = status?.latest_point;
      if (!view.playing || !status?.running || status.session_id !== view.sessionId ||
          status.calibrating !== false || !point || point.is_away ||
          !(point.vis_confidence >= 0.6 && point.s_cv_calibrated >= 0.70)) {
        this.resetContinuity();
        return null;
      }
      if (view.now - this.lastSample > 1500) this.since = null;
      this.since ??= view.now;
      this.lastSample = view.now;
      if (view.now - this.since >= 5000) return this.offer(view, "视觉信号持续偏高 5 秒");
      return null;
    }

    rewind(view) {
      this.resetContinuity();
      if (!view.playing) return null;
      this.rewinds = this.rewinds.filter(previous => view.now - previous.now <= 30000);
      const repeated = this.rewinds.some(previous => Math.abs(previous.time - view.time) <= 10);
      this.rewinds.push({time: view.time, now: view.now});
      return repeated ? this.offer(view, "30 秒内两次回退到附近") : null;
    }
  }

  function formatTime(value) {
    const seconds = Math.max(0, Math.floor(value || 0));
    const h = Math.floor(seconds / 3600);
    const parts = [Math.floor(seconds / 60) % 60, seconds % 60];
    if (h) parts.unshift(h);
    return parts.map(n => String(n).padStart(2, "0")).join(":");
  }

  function liveRange(time, duration) {
    return {start: Math.max(0, time - 30), end: Math.min(duration || Infinity, time + 10)};
  }

  function cleanText(text) {
    return String(text || "").replace(/(?:https?|blob|file|chrome-extension):\/\/\S+|www\.\S+/gi, "")
      .replace(/<[^>]*>/g, "").trim();
  }

  function materialFor(cues, range) {
    const selected = (cues || []).filter(c => c.start_sec < range.end && c.end_sec > range.start);
    const lines = [];
    for (const cue of selected.sort((a, b) => a.start_sec - b.start_sec)) {
      const line = cleanText(cue.text);
      if (line && line !== lines.at(-1)) lines.push(line);
    }
    return Array.from(lines.join("\n")).slice(0, 3000).join("");
  }

  function relatedEntries(entries, item) {
    return entries.filter(entry => entry.kind === "live"
      ? item.start_sec <= entry.time && entry.time <= item.end_sec
      : entry.segmentKey === item.segment_id && entry.range?.start === item.start_sec &&
        entry.range?.end === item.end_sec);
  }

  function courseRequest(draft) {
    const material = draft.material.trim();
    if (!material && !draft.screenshot) return null;
    const body = {
      session_id: draft.sessionId, segment_key: draft.segmentKey,
      course_title: cleanText(draft.title).slice(0, 160),
      start_sec: draft.range.start, end_sec: draft.range.end,
      material, question: (draft.question || "").trim()
    };
    if (draft.kind === "live") {
      body.trigger_sec = draft.time;
      if (draft.screenshot) {
        body.screenshot = draft.screenshot;
        body.screenshot_sec = draft.screenshotSec;
      }
    }
    return body;
  }

  globalThis.VCRReview = {HintTracker, formatTime, liveRange, cleanText, materialFor, relatedEntries, courseRequest};
})();
