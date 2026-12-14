const assert = require("node:assert/strict");
require("../../extension/review.js");
const {HintTracker, materialFor, liveRange, relatedEntries, courseRequest} = globalThis.VCRReview;
const good = {running:true, session_id:"one", calibrating:false, latest_point:{
  s_cv_calibrated:.70, vis_confidence:.60, is_away:false
}};
const view = (ms, changes = {}) => ({
  now: ms, playing: true, sessionId: "one", segmentKey: "a", time: 42, ...changes
});
const tracker = new HintTracker();
for (let t = 0; t < 5000; t += 500) assert.equal(tracker.sample(view(t), good), null);
const first = tracker.sample(view(5000), good);
assert.equal(first.time, 42);
assert.match(first.reason, /视觉/);
for (let t = 5500; t <= 95000; t += 500) {
  assert.equal(tracker.sample(view(t), good), null, "no repeat for same segment");
}
tracker.resetContinuity();
for (let t = 96000; t <= 101000; t += 500) {
  const hint = tracker.sample(view(t, {segmentKey:"b"}), good);
  assert.equal(Boolean(hint), t === 101000);
}

for (const drop of [
  null, {...good, running:false}, {...good, session_id:"other"}, {...good, calibrating:true},
  {...good, latest_point:{...good.latest_point, is_away:true}},
  {...good, latest_point:{...good.latest_point, s_cv_calibrated:.699}},
  {...good, latest_point:{...good.latest_point, vis_confidence:.59}},
]) {
  const hints = new HintTracker();
  for (let t = 0; t <= 7000; t += 500) {
    assert.equal(hints.sample(view(t), t === 3500 ? drop : good), null);
  }
}
for (const interrupt of ["pause","seek","gap"]) {
  const hints = new HintTracker();
  for (let t = 0; t <= 7000; t += 500) {
    if (interrupt === "gap" && t >= 3000 && t <= 5000) continue;
    if (interrupt === "seek" && t === 3500) hints.resetContinuity();
    assert.equal(hints.sample(view(t, {playing:interrupt !== "pause" || t !== 3500}), good), null);
  }
}
const rewinds = new HintTracker();
assert.equal(rewinds.rewind(view(0)), null);
assert.equal(rewinds.rewind(view(30001)), null);
assert.equal(rewinds.rewind(view(30500,{time:53})), null);
assert.match(rewinds.rewind(view(31000,{time:63})).reason, /回退/);
assert.equal(rewinds.rewind(view(32000,{segmentKey:"b"})), null);
assert.equal(rewinds.rewind(view(33000,{segmentKey:"b"})), null, "90s cooldown");
assert.equal(rewinds.rewind(view(121000,{segmentKey:"b"})), null);
assert.ok(rewinds.rewind(view(151000,{segmentKey:"b"})), "inclusive 30s limit");

const clip = liveRange(42, 180);
assert.deepEqual(clip, {start:12,end:52});
assert.deepEqual(liveRange(3, 8), {start:0,end:8});
const cues = [
  {start_sec:1,end_sec:12,text:"too early"}, {start_sec:11,end_sec:15,text:"start"},
  {start_sec:34,end_sec:43,text:"center"}, {start_sec:52,end_sec:90,text:"too late"},
];
assert.equal(materialFor(cues,clip), "start\ncenter");
assert.equal(materialFor(null,clip), "");
assert.equal(materialFor([{start_sec:20,end_sec:22,text:"文".repeat(3200)}],clip).length, 3000);
const entries = [
  {kind:"live", time:42, status:"done", personal:true, key:"question"},
  {kind:"live", time:60, status:"pending", key:"pending"},
  {kind:"live", time:9, status:"done"},
  {kind:"report", segmentKey:"other", time:44, status:"done"},
];
assert.deepEqual(relatedEntries(entries,{segment_id:"kp1",start_sec:42,end_sec:60}),entries.slice(0,2));
const body = courseRequest({
  sessionId:"course", title:"lecture", segmentKey:"live-42", kind:"live", time:42,
  range:clip, material:"subtitles", question:"why", screenshot:"data:image/jpeg;base64,AA==",
  screenshotSec:43, video_url:"https://example.test", yaw:10, s_cv_calibrated:.7,
});
assert.deepEqual(Object.keys(body).sort(),["session_id","course_title","start_sec","end_sec","material",
  "question","segment_key","screenshot","screenshot_sec","trigger_sec"].sort());
assert.equal(courseRequest({material:"",question:"why",range:clip}),null);
console.log("review_logic passed");
