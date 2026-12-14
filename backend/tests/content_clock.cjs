const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");

const video = Object.assign(new EventTarget(), {
  paused: true, ended: false, duration: 600, currentTime: 25, playbackRate: 1.25,
  getBoundingClientRect: () => ({ width: 800, height: 450 })
});
const document = Object.assign(new EventTarget(), {
  hidden: false, documentElement: {dataset: {}}, contains: () => true,
  querySelector: () => null, getElementById: () => null,
  querySelectorAll: selector => selector === "video" ? [video] : []
});
const window = Object.assign(new EventTarget(), { getComputedStyle: () => ({}) });
const batches = [];
let scan;
const chrome = { runtime: {
  onMessage: { addListener() {} },
  sendMessage(message, reply) {
    if (message.path === "/api/events") batches.push(message.body);
    reply({ok: true, data: {segments: []}});
  }
}};
vm.runInNewContext(fs.readFileSync("extension/content.js", "utf8"), {
  document, window, chrome, location: {href: "https://course.test/1"},
  performance, URL, CustomEvent, MutationObserver: class { observe() {} },
  setInterval(fn, ms) { if (ms === 2500) scan = fn; }
});
scan();
assert.equal(batches.length, 0, "no empty heartbeats for paused videos");
video.paused = false;
scan();
assert.equal(batches.length, 1);
assert.equal(batches[0].is_foreground, true);
assert.equal(batches[0].playback_rate, 1.25);
document.hidden = true;
document.dispatchEvent(new Event("visibilitychange"));
scan();
assert.equal(batches.length, 2, "hidden tabs forward only their queued events");
assert.equal(batches[1].is_foreground, false);
assert.equal(batches[1].events[0].event_type, "tab_hidden");
document.hidden = false;
video.ended = true;
scan();
assert.equal(batches.length, 2);
