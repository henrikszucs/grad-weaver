import{e as r}from"./app.js";import{c as l,D as w,l as v,b,d as g,e as f,f as m,g as k,s as x,S as $,h as T}from"./pictures.js";let y=e=>(100*e).toFixed(1)+"%";function e(t,{name:d,kind:e,ready:a}){t.innerHTML=`<article class="round border demo-status"><i>info</i><span data-status>Loading GradWeaver…</span></article>
        <div class="grid">
            <div class="s12 m6" data-trial></div>
            <div class="s12 m6">
                <h2 class="h6">What the network thinks</h2>
                <div data-bars></div>
            </div>
        </div>
        <h2 class="h6">Train your own network</h2>
        <p>
            A new network starts with random weights and learns from ${e}, right here in your
            browser. An epoch is one pass over all of them. The loss says how wrong the network
            still is: it falls as the network learns. When it is done, it is tested on 1,000
            pictures it has never seen, and the pictures above use it.
        </p>
        <nav class="wrap demo-controls">
            <div class="field label suffix border small">
                <select data-epochs><option value="1">1</option><option value="2" selected>2</option><option value="3">3</option><option value="5">5</option></select>
                <label>Epochs</label>
                <i>arrow_drop_down</i>
            </div>
            <button data-train disabled><i>play_arrow</i><span>Train</span></button>
            <button class="border" data-stop hidden><i>stop</i><span>Stop</span></button>
            <button class="border" data-shipped hidden><i>undo</i><span>Use the shipped network</span></button>
        </nav>
        <progress data-progress value="0" max="1" hidden></progress>
        <p data-log></p>
        <p class="small-text demo-credit">Data: ${r(w[d].credit)}.</p>`;let p=e=>t.querySelector(`[data-${e}]`),s=p("status"),o=l(w[d].classes),c=(p("bars").append(o),{shipped:null,trained:null,model:null,last:null,controller:null,closed:!1}),n=e=>{s.innerHTML=e};async function h(e,t){var a=await b(d,"test"),t=(await t.evaluate(f(e,a,a.count))).metrics;return t[0]}async function i(e,t=null){if(c.last={pixels:e,truth:t},null===e||null===c.model)x(o,null);else{var a=(await v()).gw,s=c.model,a=new a.data.Tensor(e,[1,$,$,1]);try{var n=await s.predict(a),i=await n.data();n.dispose(),c.closed||c.last?.pixels!==e||c.model!==s||x(o,T(i),t)}finally{a.dispose()}}}function u(e,t){c.model=e,n(t),null!==c.last&&i(c.last.pixels,c.last.truth)}return p("train").addEventListener("click",()=>{(async()=>{var{gw:e,resource:t}=await v();let a=Number(p("epochs").value),[s,n]=[p("progress"),p("log")];p("train").disabled=!0,p("stop").hidden=!1,s.hidden=!1,s.value=0,n.textContent="Loading the training pictures…";var i=await b(d,"train"),t=await g(e,[t]);let o=Math.ceil(i.count/64),r=0;c.controller=new AbortController;var l=await t.fit(f(e,i,i.count,{shuffle:!0}),{epochs:a,signal:c.controller.signal,callbacks:{onBatchEnd:(e,t)=>{s.value=(r*o+e+1)/(a*o),n.textContent=`Epoch ${r+1} of ${a} · loss ${t.losses[0].toFixed(3)} · right on ${y(t.metrics[0])} of the pictures so far`},onEpochEnd:()=>{r++}}});p("stop").hidden=!0,p("train").disabled=!1,c.closed||0===l.length?(n.textContent=c.closed?"":"Stopped before the first epoch ended: the network was not kept.",await t.dispose()):(n.textContent="Testing it on 1,000 pictures it has not seen…",e=await h(e,t),n.textContent=`Done: ${l.length} ${1===l.length?"epoch":"epochs"} over ${i.count.toLocaleString("en")} pictures.`,await c.trained?.dispose(),u(c.trained=t,`Your network, trained in this page on ${i.count.toLocaleString("en")} pictures, is right on <b>${y(e)}</b> of 1,000 test pictures.`),p("shipped").hidden=!1)})().catch(e=>{p("log").textContent="Training failed: "+e.message,p("train").disabled=!1,p("stop").hidden=!0})}),p("stop").addEventListener("click",()=>c.controller?.abort()),p("shipped").addEventListener("click",()=>{p("shipped").hidden=!0,u(c.shipped,c.shippedText)}),(async()=>{var{gw:e,backend:t}=await v(),e=(n("Loading the network…"),c.shipped=await m(d),await h(e,c.shipped));c.closed||(c.shippedText=`The shipped network, trained on 60,000 pictures, is right on <b>${y(e)}</b> of 1,000 test pictures. It runs on ${r(k(t))}.`,u(c.shipped,c.shippedText),p("train").disabled=!1,await a(p("trial"),i))})().catch(e=>{n("The demo could not start: "+r(e.message))}),()=>{c.closed=!0,c.controller?.abort(),c.shipped?.dispose(),c.trained?.dispose()}}export{e as c};
