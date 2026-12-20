"""Measure the real Retina Insight upload-to-overview workflow on localhost.

From C:/CP2, in its usual virtual environment: python experiments/browser_timing/cp2_ui_timer.py
Open http://127.0.0.1:7861 in one foreground desktop tab. Choose one original
image once, press Run, then download the CSV. No extra packages or changes to
the project are needed. Stop other Gradio copies before starting.

The test panel submits the same File object through the production upload
control for every trial. The clock excludes the native picker and app startup.
The production backend label includes its own input preparation plus selected
model/explanation/rendering work; do not add it to a browser interval.
The upload check runs while the image is prepared, so it falls inside
upload_to_ready_ms. The backend label does not include it.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import uuid


BROWSER = r"""
(() => {
  if (window.__cp2T12Timer || window !== window.top ||
      !['127.0.0.1', 'localhost'].includes(location.hostname)) return;
  window.__cp2T12Timer = true;
  const cfg = __T12_CONFIG__;
  const q = (s, root=document) => root.querySelector(s);
  const stage = () => q('#ri-content [data-stage]');
  const note = () => q('#ri-status strong')?.textContent.trim();
  const enabled = (b) => b && !b.disabled && !b.closest('[inert]') && b.getAttribute('aria-disabled') !== 'true';
  const idle = () => q('#ri-busy')?.hidden === true && !q('#ri-body')?.inert && q('#ri-body')?.getAttribute('aria-busy') !== 'true';
  const clock = () => performance.now();
  let active = false, hiddenDuring = false;
  document.addEventListener('visibilitychange', () => { if (active && document.hidden) hiddenDuring = true; });
  const check = () => {
    if (hiddenDuring || document.hidden) throw Error('The tab was hidden. Keep it in front for the whole series.');
    if (['error','failed','interrupted'].includes(stage()?.dataset.stage))
      throw Error(q('h2',stage())?.textContent || 'The app reported a failure.');
  };
  function until(label, predicate, frameMode=false) {
    // No fixed polling/sleep inside a measured interval.
    return new Promise((yes,no) => {
      let mo, deadline, raf1=0, raf2=0, closed=false;
      function finish(v,err) {
        if (closed) return;
        closed=true; mo?.disconnect(); clearTimeout(deadline);
        cancelAnimationFrame(raf1);cancelAnimationFrame(raf2);
        document.removeEventListener('visibilitychange',inspect);
        if (err) no(err); else yes(v);
      }
      function inspect() {
        try { check(); if (!frameMode) { const v=predicate(); if(v) finish(v); } }
        catch(e) { finish(null,e); }
      }
      deadline=setTimeout(()=>finish(null,Error('Timed out: '+label)),120000);
      document.addEventListener('visibilitychange',inspect);
      if (frameMode) {
        raf1=requestAnimationFrame(()=>{raf2=requestAnimationFrame(()=>{
          try {check(); finish(true);} catch(e) {finish(null,e);}
        });});
      } else {
        mo=new MutationObserver(inspect);
        mo.observe(document.body,{subtree:true,childList:true,characterData:true,attributes:true,
          attributeFilter:['hidden','disabled','class','aria-busy','aria-disabled','inert','data-receipt','data-stage','aria-selected']});
      }
      inspect();
    });
  }
  const frames = () => until('foreground paint opportunity',null,true);
  function safeVisible(n) {
    if (!n || !n.getClientRects().length) return false;
    const r=n.getBoundingClientRect(),x=r.left+r.width/2,y=r.top+r.height/2;
    return r.width>0 && r.height>0 && x>=0 && x<innerWidth && y>=0 && y<innerHeight &&
      n.contains(document.elementFromPoint(x,y));
  }
  function labels(s) {
    const o=q('#rp-overview',s);
    if(!o || o.hidden || q('#rt-overview',s)?.getAttribute('aria-selected')!=='true') return null;
    const g=q('.ri-grade',o), p=Array.from(o.querySelectorAll('.ri-prob .ri-unit'));
    if(!g || !/^Grade [0-4]$/.test(g.textContent.trim()) || p.length!==5 ||
       p.some(n=>!/^(\d{1,3})\.\d{2}%$/.test(n.textContent.trim()))) return null;
    return [g,...p];
  }
  function completed(exclude) {
    const s=stage();
    return s?.dataset.stage==='result' && s.dataset.receipt && !exclude.has(s.dataset.receipt) &&
      idle() && note()==='Analysis complete' && labels(s) ? s : null;
  }
  const used=new Set();
  async function trial(file,idx) {
    const inp=q('#ri-side input[type=file]'), initial=stage(), upload=q('#ri-upload');
    if(!inp || !enabled(upload) || !idle() || !['empty','cleared'].includes(initial?.dataset.stage))
      throw Error('A fresh upload control was expected.');
    const dt=new DataTransfer(); dt.items.add(file); inp.value=''; inp.files=dt.files;
    if (inp.files.length!==1 || inp.files[0].size!==file.size) throw Error('Could not set the test file.');
    const stamp=new Date().toISOString();
    const t0=clock(); // File already chosen: hand it to the same two native-control event handlers every time.
    inp.dispatchEvent(new Event('input',{bubbles:true,composed:true}));
    inp.dispatchEvent(new Event('change',{bubbles:true,composed:true}));
    const ready=await until('this upload to become ready',()=>{
      const s=stage();
      return s?.dataset.stage==='ready' && s.dataset.receipt && !used.has(s.dataset.receipt) &&
        enabled(q('#ri-analyse')) && idle() && note()==='Image ready' &&
        q('#ri-preview .ri-name')?.textContent.trim()===file.name ? s : null;
    });
    const tReady=clock(), readyId=ready.dataset.receipt;
    used.add(readyId);
    const button=q('#ri-analyse'), tClick=clock(); button.click();
    const result=await until('a new complete overview',()=>completed(used));
    const tDom=clock(), receipt=result.dataset.receipt, list=labels(result);
    const scrollNeeded=!list.every(safeVisible);
    if(scrollNeeded) q('#rp-overview .ri-two',result).scrollIntoView({block:'center',behavior:'instant'});
    await frames();
    if(completed(used)?.dataset.receipt!==receipt || !labels(result).every(safeVisible))
      throw Error('The grade and five probabilities were not all visible. Maximise the desktop window before retrying.');
    const tEnd=clock(); // A paint opportunity has elapsed; this does not timestamp physical pixels.
    used.add(receipt);
    const m=q('.ri-meta',result)?.textContent.match(/(\d+) regions\s*·\s*analysed in\s*([\d.]+) s/);
    if(!m) throw Error('Missing backend timing for this result.');
    return {
      run:idx===0?'Cold':'Warm '+idx,run_started_utc:stamp,
      upload_to_ready_ms:+(tReady-t0).toFixed(2),ready_to_auto_click_ms:+(tClick-tReady).toFixed(2),
      analyse_to_visible_ms:+(tEnd-tClick).toFixed(2),file_to_visible_ms:+(tEnd-t0).toFixed(2),
      result_dom_to_visible_ms:+(tEnd-tDom).toFixed(2),backend_s_displayed:m[2],
      result_grade:list[0].textContent.trim(),p0_to_p4_percent:list.slice(1).map(e=>e.textContent.trim()).join('|'),
      regions:m[1],ready_receipt:readyId,result_receipt:receipt,auto_scroll:scrollNeeded
    };
  }
  async function clearLast(){
    const b=q('#ri-clear');
    if(!enabled(b)) throw Error('Clear is unavailable.');
    b.click();
    const cleared=await until('clear to finish',()=>{
      const s=stage();
      return s?.dataset.stage==='cleared' && s.dataset.receipt && !used.has(s.dataset.receipt) &&
        idle() && note()==='Workspace cleared' && enabled(q('#ri-upload')) && q('#ri-analyse')?.disabled ? s : null;
    });
    used.add(cleared.dataset.receipt);
  }
  function exportCsv(rows) {
    const keys=Object.keys(rows[0]);
    const esc=v=>{const s=String(v??'');return '"'+(/^[=\-+@\t\r]/.test(s)?"'":"")+s.replaceAll('"','""')+'"';};
    const csv=[keys.map(esc).join(','),...rows.map(r=>keys.map(k=>esc(r[k])).join(','))].join('\r\n')+'\r\n';
    const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
    const a=document.createElement('a');a.href=url;a.download='cp2_browser_timing_'+cfg.process_id.slice(0,10)+'.csv';
    a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
  }
  function panel(){
    const d=document.createElement('dialog');d.id='cp2-timer';
    d.setAttribute('aria-labelledby','cp2-timer-title');
    d.innerHTML='<h2 id="cp2-timer-title">Retina Insight · Browser timing</h2>'+
      '<p id="timer-instructions">Choose the same original JPG or PNG used for the manual check. The real app will upload and analyse it six times. Keep this tab visible and do not interact during the run.</p>'+
      '<label id="timer-choose">Test photograph <input id="timer-file" type="file" accept=".jpg,.jpeg,.png"></label>'+
      '<p><button id="timer-run" disabled>Run 1 cold + 5 warm</button> <button id="timer-save" hidden>Save timing CSV</button></p>'+
      '<pre id="timer-output" aria-live="polite"></pre>';
    d.style.cssText='position:fixed;inset:0;margin:auto;box-sizing:border-box;height:max-content;max-height:90vh;width:min(510px,94vw);padding:22px;border:1px solid #72958b;border-radius:12px;background:white;color:#173c37;font:16px/1.45 Arial;z-index:2147483640';
    d.querySelectorAll('button').forEach(b=>{b.style.cssText='padding:8px 14px;background:#05675c;color:white;border:0;border-radius:6px;cursor:pointer';});
    q('#timer-output',d).style.cssText='white-space:pre-wrap;color:#173c37;background:white;font:14px/1.45 monospace';
    document.body.append(d);d.addEventListener('cancel',e=>e.preventDefault());
    const pick=q('#timer-file',d),go=q('#timer-run',d),save=q('#timer-save',d),out=q('#timer-output',d);
    const key='cp2_t12_last_timed_process';
    const show=msg=>{out.textContent=msg;if(!d.open)d.showModal();};
    let locked=false;
    try{locked=localStorage.getItem(key)===cfg.process_id;}catch(_){locked=true;}
    if(locked || stage()?.dataset.stage!=='empty'){
      pick.disabled=true;show('A fresh server process and local browser storage are required. Stop the timer in the terminal and relaunch it.');return;
    }
    pick.onchange=()=>{go.disabled=!pick.files?.length;};
    const fresh=()=>{if(localStorage.getItem(key)===cfg.process_id || stage()?.dataset.stage!=='empty')
      throw Error('Start a fresh server for a new cold run.');};
    go.onclick=async()=>{
      if(go.disabled)return;const file=pick.files?.[0];if(!file)return;
      if(!/\.(jpe?g|png)$/i.test(file.name)||!file.size||file.size>20*1024*1024){
        show('Choose a non-empty original JPEG or PNG up to 20 MiB.');return;
      }
      go.disabled=true;pick.disabled=true;
      const rows=[];
      try{
        fresh();localStorage.setItem(key,cfg.process_id);
        d.close();active=true;check();await frames();
        const size=[innerWidth,innerHeight,devicePixelRatio].join('x');
        for(let i=0;i<6;i++){
          if([innerWidth,innerHeight,devicePixelRatio].join('x')!==size) throw Error('Window size or zoom changed.');
          if(i>0)await clearLast(); // Deliberately outside both neighbouring timing intervals.
          rows.push(await trial(file,i));
          if([innerWidth,innerHeight,devicePixelRatio].join('x')!==size) throw Error('Window size or zoom changed.');
        }
        active=false; // Hash and CSV construction take place after the last timing.
        const buf=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
        const fileHash=Array.from(new Uint8Array(buf),u=>u.toString(16).padStart(2,'0')).join('');
        const info={protocol:'cp2-browser-timing-v2',process_id:cfg.process_id,input_name:file.name,input_bytes:file.size,
          input_sha256:fileHash,ui_sha256_lf:cfg.ui_sha256,checkpoint_sha256:cfg.checkpoint_sha256,epoch:cfg.epoch,
          device:cfg.device,viewport_css_px_and_dpr:size,user_agent:navigator.userAgent};
        const exported=rows.map(r=>Object.assign({},r,info));
        const warm=rows.slice(1).map(r=>r.file_to_visible_ms/1000).sort((a,b)=>a-b);
        const summary=rows.map(r=>r.run+': '+(r.file_to_visible_ms/1000).toFixed(3)+' s (backend '+r.backend_s_displayed+' s)').join('\n');
        q('#timer-instructions',d).textContent='Six runs completed. Save the CSV as the original timing record.';
        q('#timer-choose',d).hidden=true;go.hidden=true;save.hidden=false;save.onclick=()=>exportCsv(exported);
        show(summary+'\nWarm median '+warm[2].toFixed(3)+' s; range '+warm[0].toFixed(3)+'–'+warm[4].toFixed(3)+' s.');
      }catch(e){
        active=false;save.hidden=true;
        show('Timing stopped; no complete series was exported.\n'+String(e?.message||e)+'\nRestart the timer process before retrying.');
      }
    };
    show('Ready. App startup, choosing the file and the Run button are outside the timer.');
  }
  let started=false, attempts=0;
  function boot(){
    if(started)return;
    if(window.__retinaUIv2 && stage() && q('#ri-side input[type=file]') && q('#ri-status strong') && q('#ri-busy')){
      started=true;panel();return;
    }
    if(++attempts<1200)setTimeout(boot,100);
    else if(document.body){const p=document.createElement('p');p.textContent='Timing panel could not attach to the expected Retina Insight v2 workspace; do not use this page for timings.';document.body.prepend(p);}
  }
  boot();
})();
"""

def timing_head(project, startup):
    ui = project / "retina_ui_v2"
    digest = hashlib.sha256()
    for name in ("app.py", "interface.js", "views.py", "design.css", "evidence.py", "fundus_gate.py", "_baseline/prototype_core_v1.py"):
        digest.update(name.encode() + b"\0" + (ui / name).read_text(encoding="utf-8-sig").encode() + b"\0")
    cfg = dict(process_id=uuid.uuid4().hex, ui_sha256=digest.hexdigest(),
               checkpoint_sha256=str(startup["checkpoint_sha256"]), epoch=int(startup["best_epoch"]),
               device=str(startup["device"]))
    # Only app-owned strings go into this script; never include an upload or a path.
    return "<script>" + BROWSER.replace("__T12_CONFIG__", json.dumps(cfg).replace("<", "\\u003c")) + "</script>"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd(), help="CP2 project root (default: current directory)")
    cli.add_argument("--port", type=int, default=7861)
    args = cli.parse_args()
    root = args.root.resolve()
    ui = root / "retina_ui_v2"
    if not (ui / "app.py").is_file() or not (root / "train_v1.py").is_file():
        cli.exit(2, "Run this launcher from C:/CP2 in its active virtual environment, or pass --root C:/CP2.\n")
    sys.path.insert(0, str(ui))
    spec = importlib.util.spec_from_file_location("_cp2_retina_t12_app", ui / "app.py")
    app = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = app
    spec.loader.exec_module(app)
    serve = app.serve
    def timed(engine, root, port, cache):
        if engine.startup.get("model_forwards") != 0:
            raise RuntimeError("A fresh, unanalysed engine is required for the process-cold run.")
        return serve(engine, root, port, cache, head=timing_head(root, engine.startup))
    # Only this process adds the page instrumentation. Use the original main,
    # checkpoint checks, preprocessing, callbacks, queue and shutdown handler.
    app.serve = timed
    sys.argv = [str(ui / "app.py"), "--root", str(root), "--port", str(args.port)]
    print("Browser timing mode. Once the local URL appears, open it in one maximised, foreground browser tab.", flush=True)
    return app.main()


if __name__ == "__main__":
    raise SystemExit(main())
