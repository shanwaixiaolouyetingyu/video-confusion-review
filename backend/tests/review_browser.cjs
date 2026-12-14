// Optional extension integration test. Run while port 8765 is free. No camera or paid API.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");

const media = fs.readFileSync("test_lecture.webm");
const base = "http://127.0.0.1:8765";
const extension = path.resolve("extension");
const answer = {summary:"局部平均", explanation:"把相邻数相加再除以个数。", example:"1 和 3 的平均数是 2。",
  prerequisites:"加法与除法", self_test:"请用自己的话讲一讲平均数。"};
const recommendations = [
  {segment_id:"kp_01", title:"图像卷积", start_sec:138, end_sec:245, reason:"两次局部回拖", score:.85},
  {segment_id:"kp_03", title:"阈值分割", start_sec:402, end_sec:555, reason:"短暂停留", score:.68}
].map(item => ({...item, s_beh:.43, s_cv:.72, prior_difficulty:.58, gate_alpha:.64}));
const requests = [];
let sid, signal = false, delayAnswer, provider = "mock-v1", noCaptions = false, failNext = false;
const explanations = () => requests.filter(r => r.path === "/api/explain");

const server = http.createServer(async (req,res) => {
  const url = new URL(req.url, base);
  const send = (data, status=200) => {
    res.writeHead(status, {"Content-Type":"application/json"});
    res.end(JSON.stringify(data));
  };
  if (url.pathname === "/player") {
    const cues = noCaptions ? [] : [
      {start_sec:10,end_sec:50,text:"前文不应上送"}, {start_sec:148,end_sec:173,text:"局部窗口计算平均值。"},
      {start_sec:410,end_sec:500,text:"利用阈值分组。"},
    ];
    const embedded = '<script id="vcr-course-subtitles" type="application/json">' + JSON.stringify(cues) + "</script>";
    res.writeHead(200, {"Content-Type":"text/html; charset=utf-8"});
    return res.end(fs.readFileSync("test_player.html","utf8").replace("</head>",embedded + "</head>"));
  }
  if (url.pathname === "/extension/overlay.css") {
    res.writeHead(200, {"Content-Type":"text/css"});
    return res.end(fs.readFileSync("extension/overlay.css"));
  }
  if (url.pathname === "/test_lecture.webm") {
    const start = Number(req.headers.range?.match(/bytes=(\d+)-/)?.[1] || 0);
    res.writeHead(206,{"Content-Type":"video/webm","Accept-Ranges":"bytes",
      "Content-Length":media.length-start,"Content-Range":"bytes "+start+"-"+(media.length-1)+"/"+media.length});
    return res.end(media.subarray(start));
  }
  let raw="";
  for await (const part of req) raw+=part;
  const body = raw ? JSON.parse(raw) : {};
  requests.push({path:url.pathname,body,origin:req.headers.origin,token:req.headers["x-vcr-session-token"]});
  switch (url.pathname) {
    case "/api/session/start":
      sid=body.session_id;
      return send({session_id:sid,segments:recommendations.map(s=>({...s,id:s.segment_id}))});
    case "/api/cv/status":
      return send({running:signal, session_id:sid, points_count:requests.length, calibrating:false,
        calibration_progress:1, fps:30, latest_point:{s_cv_calibrated:.78,vis_confidence:.68,is_away:false}});
    case "/api/explain/session":
      return send({configured:true, token:"bound-"+body.session_id, provider_id:provider,
        receiver:"https://model.test", model:provider, vision:true});
    case "/api/recommend": return send({session_id:body.session_id, mode:"multimodal", recommendations});
    case "/api/explain":
      if (delayAnswer) await delayAnswer;
      if (failNext) { failNext=false; return send({detail:{message:"讲解失败，请重试。"}},502); }
      return send(answer);
    default: return send({ok:true});
  }
});

async function until(fn, message, timeout=6000) {
  const deadline=Date.now()+timeout;
  while (Date.now()<deadline) {
    const value=await fn();
    if (value) return value;
    await new Promise(resolve=>setTimeout(resolve,100));
  }
  throw new Error(message);
}

(async () => {
  await new Promise((resolve,reject) => server.once("error",reject).listen(8765,"127.0.0.1",resolve));
  const edge="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
  const browser=await chromium.launchPersistentContext("", {
    headless:true, executablePath:process.env.VCR_BROWSER_PATH || (fs.existsSync(edge)?edge:undefined),
    args:["--headless=new","--disable-background-networking","--no-first-run","--disable-extensions-except="+extension,
          "--load-extension="+extension, "--autoplay-policy=no-user-gesture-required"],
    viewport:{width:1280,height:850}
  });
  try {
    const worker=browser.serviceWorkers()[0]||await browser.waitForEvent("serviceworker");
    const page=browser.pages()[0]||await browser.newPage();
    const errors=[];
    page.on("pageerror", error=>errors.push(error.message));
    const ui=async(selector="", action="text", value="")=>worker.evaluate(async ({selector,action,value})=>{
      const [tab]=await chrome.tabs.query({url:"http://127.0.0.1:8765/player*"});
      const result=await chrome.scripting.executeScript({target:{tabId:tab.id},args:[selector,action,value],
        func:(selector,action,value)=>{
          const host=document.getElementById("vcr-study-tools");
          if (!host) return null;
          const root=chrome.dom.openOrClosedShadowRoot(host);
          const node=selector?root.querySelector(selector):root;
          if (!node) return null;
          if (action==="position") {
            const r=node.getBoundingClientRect();
            return r.width&&r.height&&!node.disabled ? {x:r.left+r.width/2,y:r.top+r.height/2} : null;
          }
          if (action==="value") return node.value;
          if (action==="set") {
            node.value=value; node.dispatchEvent(new Event("input"));return true;
          }
          return node.textContent;
        }});
      return result[0].result;
    },{selector,action,value});
    const click=async selector=>{
      const pt=await until(()=>ui(selector,"position"),"Button not available "+selector);
      await page.mouse.click(pt.x,pt.y);
    };
    const screenshot=async name=>{
      if (process.env.VCR_SCREEN_DIR) await page.screenshot({path:path.join(process.env.VCR_SCREEN_DIR,name+".png")});
    };
    const load=async name=>{
      const last=sid;
      await page.goto(base+"/player?lesson="+name);
      await until(()=>sid && sid!==last && sid!=="sess_test_player_local","extension not mounted");
      await page.waitForFunction(()=>document.querySelector("video").readyState>=2);
    };
    const seek=async time=>{
      await page.evaluate(async t=>{
        const v=document.querySelector("video");
        if(v.paused) await v.play();
        await new Promise(resolve=>{
          v.addEventListener("seeked",resolve,{once:true});
          v.currentTime=t;
        });
      },time);
    };
    await load("one");
    signal=true;
    await seek(154);
    await until(()=>ui(".vcr-hint"),"No hint for sustained visual signal",10000);
    assert.equal(explanations().length,0);
    assert.equal(await page.locator("video").evaluate(v=>v.paused),false);
    await screenshot("hint");
    await click(".vcr-hint-main");
    await until(async()=> (await ui(".vcr-panel"))?.includes(provider),"receiver not shown");
    assert.equal(explanations().length,0);
    assert.equal(await ui(".vcr-material","value"),"局部窗口计算平均值。");
    await screenshot("preview");
    await ui(".vcr-question","set","为什么？");
    let release;
    delayAnswer=new Promise(resolve=>{release=resolve});
    await click(".vcr-send");
    await until(()=>explanations().length===1,"no paid request");
    const first=explanations()[0];
    assert.equal(first.origin,new URL(worker.url()).protocol+"//"+new URL(worker.url()).host);
    assert.equal(first.token,"bound-"+sid);
    assert.equal(first.body.question,"为什么？");
    assert.equal(first.body.material,"局部窗口计算平均值。");
    assert.doesNotMatch(JSON.stringify(first.body),/s_cv|yaw|metrics|https?:|video_url|face_frame/);
    await click(".vcr-panel .vcr-close");
    await seek(719.5);
    await until(async()=> (await ui(".vcr-report"))?.includes("阈值分割"),"end report");
    release();
    delayAnswer=null;
    await until(async()=> (await ui(".vcr-report"))?.includes(answer.summary),"in-flight answer not reused");
    assert.equal(explanations().length,1);
    assert.match(await ui(".vcr-report"),/课中问答/);
    await screenshot("report");
    await click(".vcr-jump");
    await until(()=>requests.some(r=>r.body.events?.some(e=>e.event_type==="click_rec")),"no feedback");
    assert.ok(Math.abs(await page.locator("video").evaluate(v=>v.currentTime)-138)<4);
    await click(".vcr-all");
    await until(()=>explanations().length===2,"batch did not fill missing segment");
    assert.equal(explanations()[1].body.segment_key,"kp_03");
    assert.equal(explanations()[1].body.question,"");
    await click(".vcr-report .vcr-close");
    await until(()=>requests.some(r=>r.path==="/api/explain/close"),"close not propagated");
    assert.equal(await ui(".vcr-report"),null);

    // Lesson two: cross-video isolation, behavior-only rewind trigger, missing-caption guard & error retry
    signal=false;
    noCaptions=true;
    failNext=true;
    provider="mock-v2";
    await load("two");
    await seek(180);
    await seek(160);
    await seek(182);
    await seek(162);
    await until(()=>ui(".vcr-hint"),"No hint for repeated rewind without camera");
    await click(".vcr-hint-main");
    await until(async()=> (await ui(".vcr-panel"))?.includes("mock-v2"),"updated provider not shown");
    assert.equal(await ui(".vcr-material","value"),"");
    assert.equal(await ui(".vcr-send","position"),null,"send must stay disabled without material");
    assert.equal(explanations().length,2);
    await ui(".vcr-material","set","手动补充课堂笔记");
    await click(".vcr-send");
    await until(async()=> (await ui(".vcr-panel"))?.includes("讲解失败，请重试。"),"error not surfaced");
    await click(".vcr-retry");
    await until(async()=> (await ui(".vcr-panel"))?.includes(answer.summary),"retry did not recover");
    assert.equal(explanations().length,4);

    assert.deepEqual(errors,[]);
    console.log("Browser review passed");
  } finally {
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1}).finally(()=>server.close());
