import{e as a}from"./app.js";import{DATASETS as e}from"./data.js";import{s as w,S as v,d as b,g as k,n as y,r as x}from"./diffusion.js";import{library as S,loadModel as o,placeOf as s}from"./library.js";import{p as n,A as T,P as A,S as E,C,a as r}from"./pictures.js";let M=16,$=e["fashion-mnist"].classes,i=`<article class="round border demo-status"><i>info</i><span data-status>Loading GradWeaver…</span></article>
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
            <select data-kind><option value="all" selected>Every kind</option>${$.map((e,t)=>`<option value="${t}">${a(e)}</option>`).join("")}</select>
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
    <p class="small-text demo-credit">Trained on ${a(e["fashion-mnist"].credit)}.</p>`;function t(t){t.innerHTML=i;let m=e=>t.querySelector(`[data-${e}]`),h=Array.from({length:M},()=>{var e=document.createElement("figure"),t=n(),a=document.createElement("figcaption");return a.className="small-text",e.append(t,a),{figure:e,canvas:t,caption:a}}),f=(t.querySelector(".demo-generated").append(...h.map(e=>e.figure)),{model:null,run:0,closed:!1});function g(a){h.forEach((e,t)=>r(e.canvas,a,t*A,-1,1))}async function a(){var t=(await S()).gw,a=++f.run,e=x(Math.floor(Math.random()*2**32)),o=y(e),s=w(Number(m("steps").value));let n=((a,e)=>{let o=Math.floor(e()*C);return Array.from({length:M},(e,t)=>"all"===a?(o+t)%C:Number(a))})(m("kind").value,e);h.forEach((e,t)=>{e.caption.textContent=$[n[t]]});var r=new Float32Array([...n,...n.map(()=>T)]);let i=Float32Array.from({length:M*A},o);g(i),m("log").textContent="Step 0 of "+s.length,m("progress").value=0;e=performance.now();for(let e=0;e<s.length;e++){var l=new Float32Array(32*A),l=(l.set(i),l.set(i,M*A),new t.data.Tensor(l,[32,E,E,1])),d=new t.data.Tensor(new Float32Array(32).fill(s[e]/v),[32,1]),p=new t.data.Tensor(r,[32,1]),[c]=await f.model.predict([l,d,p]),u=await c.data();if([l,d,p,c].forEach(e=>e.dispose()),f.closed||a!==f.run)return;l=b(i,k(u),s[e],e+1<s.length?s[e+1]:-1);i=l.images,g(m("guess").checked&&e+1<s.length?l.guess:i),m("progress").value=(e+1)/s.length,m("log").textContent=`Step ${e+1} of `+s.length}m("log").textContent=`16 new pictures in ${((performance.now()-e)/1e3).toFixed(1)} s. Make more, or try another kind or number of steps.`}return m("generate").addEventListener("click",()=>{a().catch(e=>{m("log").textContent="It failed: "+e.message})}),(async()=>{var e=(await S()).backend;m("status").textContent="Loading the network…",f.model=await o("diffusion"),f.closed?f.model.dispose():(m("status").textContent=`The network is ready. It runs on ${s(e)}.`,m("generate").disabled=!1,await a())})().catch(e=>{m("status").textContent="The demo could not start: "+e.message}),async()=>{f.closed=!0,await f.model?.dispose().catch(()=>{})}}export{t as mount};
