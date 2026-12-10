import{e as a}from"./app.js";import{p as s,D as e,l as w,A as v,P as k,S as b,f as o,g as n,C as y,a as r}from"./pictures.js";import{s as x,S as C,d as E,g as S,n as T,r as A}from"./diffusion.js";let M=16,$=e["fashion-mnist"].classes,i=`<article class="round border demo-status"><i>info</i><span data-status>Loading GradWeaver…</span></article>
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
    <p class="small-text demo-credit">Trained on ${a(e["fashion-mnist"].credit)}.</p>`;function t(t){t.innerHTML=i;let m=e=>t.querySelector(`[data-${e}]`),h=Array.from({length:M},()=>{var e=document.createElement("figure"),t=s(),a=document.createElement("figcaption");return a.className="small-text",e.append(t,a),{figure:e,canvas:t,caption:a}}),f=(t.querySelector(".demo-generated").append(...h.map(e=>e.figure)),{model:null,run:0,closed:!1});function g(a){h.forEach((e,t)=>r(e.canvas,a,t*k,-1,1))}async function a(){var t=(await w()).gw,a=++f.run,e=A(Math.floor(Math.random()*2**32)),s=T(e),o=x(Number(m("steps").value));let n=((a,e)=>{let s=Math.floor(e()*y);return Array.from({length:M},(e,t)=>"all"===a?(s+t)%y:Number(a))})(m("kind").value,e);h.forEach((e,t)=>{e.caption.textContent=$[n[t]]});var r=new Float32Array([...n,...n.map(()=>v)]);let i=Float32Array.from({length:M*k},s);g(i),m("log").textContent="Step 0 of "+o.length,m("progress").value=0;e=performance.now();for(let e=0;e<o.length;e++){var l=new Float32Array(32*k),l=(l.set(i),l.set(i,M*k),new t.data.Tensor(l,[32,b,b,1])),d=new t.data.Tensor(new Float32Array(32).fill(o[e]/C),[32,1]),p=new t.data.Tensor(r,[32,1]),[c]=await f.model.predict([l,d,p]),u=await c.data();if([l,d,p,c].forEach(e=>e.dispose()),f.closed||a!==f.run)return;l=E(i,S(u),o[e],e+1<o.length?o[e+1]:-1);i=l.images,g(m("guess").checked&&e+1<o.length?l.guess:i),m("progress").value=(e+1)/o.length,m("log").textContent=`Step ${e+1} of `+o.length}m("log").textContent=`16 new pictures in ${((performance.now()-e)/1e3).toFixed(1)} s. Make more, or try another kind or number of steps.`}return m("generate").addEventListener("click",()=>{a().catch(e=>{m("log").textContent="It failed: "+e.message})}),(async()=>{var e=(await w()).backend;m("status").textContent="Loading the network…",f.model=await o("diffusion"),f.closed?f.model.dispose():(m("status").textContent=`The network is ready. It runs on ${n(e)}.`,m("generate").disabled=!1,await a())})().catch(e=>{m("status").textContent="The demo could not start: "+e.message}),()=>{f.closed=!0,f.model?.dispose()}}export{t as mount};
