const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const elements = {};
const get = id => elements[id] ??= {style:{}, addEventListener(){}};
let response = {ok:true, data:{running:true,calibrating:true,latest_point:{s_cv_calibrated:.91}}};
let refresh;
vm.runInNewContext(fs.readFileSync('extension/popup/popup.js','utf8'), {
  document:{getElementById:get,createElement:()=>({addEventListener(){}})},
  chrome:{tabs:{query:async()=>[]},runtime:{sendMessage:(_,cb)=>cb(response)}},
  setInterval:fn=>{refresh=fn}
});
setImmediate(async()=>{
  assert.notEqual(get('m-scv').textContent,'0.91');
  assert.doesNotMatch(get('scv-state').textContent,/高度困惑/);
  response.data.calibrating=false;
  await refresh();
  assert.equal(get('m-scv').textContent,'0.91');
  response={ok:false};
  await refresh();
  assert.notEqual(get('m-scv').textContent,'0.91');
});
