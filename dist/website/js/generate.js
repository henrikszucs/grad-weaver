import{e as a}from"./app.js";import{p as o,D as e,l as k,A as y,P as b,S as M,f as n,g as r,C as x,a as s}from"./pictures.js";let A=1e3,F=(()=>{var t=new Float64Array(A);let a=1;for(let e=0;e<A;e++)a*=1-(1e-4+.0199*e/(A-1)),t[e]=a;return t})();let C=2.5;let E=16,T=e["fashion-mnist"].classes,l=`<article class="round border demo-status"><i>info</i><span data-status>Loading GradWeaver…</span></article>
    <p>
        Each picture starts as pure noise. At every step, the network estimates the noise in it,
        and part of that noise is taken away, until clothing appears. The network learned this
        from Fashion-MNIST's 60,000 photos, each with noise of some strength added, and told what
        kind of clothing each was: it learned to see noise, not to copy photos, so every picture
        it makes is new. Each step it also guesses without the kind, and the difference between
        its two guesses is made larger, which makes the kind clearer.
    </p>
    <nav class="wrap demo-controls">
        <div class="field label suffix border small">
            <select data-kind><option value="all" selected>Every kind</option>${T.map((e,t)=>`<option value="${t}">${a(e)}</option>`).join("")}</select>
            <label>Kind</label>
            <i>arrow_drop_down</i>
        </div>
        <div class="field label suffix border small">
            <select data-steps><option>10</option><option selected>25</option><option>50</option><option>100</option></select>
            <label>Steps</label>
            <i>arrow_drop_down</i>
        </div>
        <button data-generate disabled><i>auto_awesome</i><span>Make new pictures</span></button>
        <label class="checkbox"><input type="checkbox" data-guess><span>Show the network's guess of the end</span></label>
    </nav>
    <progress data-progress value="0" max="1"></progress>
    <p data-log>More steps take longer, and give cleaner pictures.</p>
    <div class="demo-generated"></div>
    <p class="small-text demo-credit">Trained on ${a(e["fashion-mnist"].credit)}.</p>`;function t(t){t.innerHTML=l;let g=e=>t.querySelector(`[data-${e}]`),f=Array.from({length:E},()=>{var e=document.createElement("figure"),t=o(),a=document.createElement("figcaption");return a.className="small-text",e.append(t,a),{figure:e,canvas:t,caption:a}}),w=(t.querySelector(".demo-generated").append(...f.map(e=>e.figure)),{model:null,run:0,closed:!1});function v(a){f.forEach((e,t)=>s(e.canvas,a,t*b,-1,1))}async function a(){var e,a,t=(await k()).gw,o=++w.run,n=(e=>{let t=e>>>0;return()=>{var e=t=t+1831565813>>>0,e=Math.imul(e^e>>>15,1|e);return(((e^=e+Math.imul(e^e>>>7,61|e))^e>>>14)>>>0)/4294967296}})(Math.floor(Math.random()*2**32)),r=(e=n,()=>Math.sqrt(-2*Math.log(1-e()))*Math.cos(2*Math.PI*e())),s=(a=Number(g("steps").value),Array.from({length:a},(e,t)=>Math.round((A-1)*(1-t/a))));let l=((a,e)=>{let o=Math.floor(e()*x);return Array.from({length:E},(e,t)=>"all"===a?(o+t)%x:Number(a))})(g("kind").value,n);f.forEach((e,t)=>{e.caption.textContent=T[l[t]]});var i=new Float32Array([...l,...l.map(()=>y)]);let d=Float32Array.from({length:E*b},r);v(d),g("log").textContent="Step 0 of "+s.length,g("progress").value=0;n=performance.now();for(let e=0;e<s.length;e++){var c=new Float32Array(32*b),c=(c.set(d),c.set(d,E*b),new t.data.Tensor(c,[32,M,M,1])),p=new t.data.Tensor(new Float32Array(32).fill(s[e]/A),[32,1]),h=new t.data.Tensor(i,[32,1]),[u]=await w.model.predict([c,p,h]),m=await u.data();if([c,p,h,u].forEach(e=>e.dispose()),w.closed||o!==w.run)return;c=((t,a,e,o)=>{var n=Math.sqrt(F[e]),r=Math.sqrt(1-F[e]),s=o<0?1:Math.sqrt(F[o]),l=o<0?0:Math.sqrt(1-F[o]),i=new Float32Array(t.length),d=new Float32Array(t.length);for(let e=0;e<t.length;e++){i[e]=Math.min(1,Math.max(-1,(t[e]-r*a[e])/n));var c=(t[e]-n*i[e])/r;d[e]=s*i[e]+l*c}return{images:d,guess:i}})(d,(t=>{var a=t.length/2,o=new Float32Array(a);for(let e=0;e<a;e++){var n=t[a+e];o[e]=n+C*(t[e]-n)}return o})(m),s[e],e+1<s.length?s[e+1]:-1);d=c.images,v(g("guess").checked&&e+1<s.length?c.guess:d),g("progress").value=(e+1)/s.length,g("log").textContent=`Step ${e+1} of `+s.length}g("log").textContent=`16 new pictures in ${((performance.now()-n)/1e3).toFixed(1)} s. Make more, or try another kind or number of steps.`}return g("generate").addEventListener("click",()=>{a().catch(e=>{g("log").textContent="It failed: "+e.message})}),(async()=>{var e=(await k()).backend;g("status").textContent="Loading the network…",w.model=await n("diffusion"),w.closed?w.model.dispose():(g("status").textContent=`The network is ready. It runs on ${r(e)}.`,g("generate").disabled=!1,await a())})().catch(e=>{g("status").textContent="The demo could not start: "+e.message}),()=>{w.closed=!0,w.model?.dispose()}}export{t as mount};
