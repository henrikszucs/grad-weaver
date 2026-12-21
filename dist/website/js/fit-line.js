import{e as t}from"./app.js";import{library as w}from"./library.js";import{P as e,l as m,s as u,p as v}from"./live.js";let s=(e,n)=>e.reduce((e,[a,t])=>e+n(a,t),0)/e.length,g=(e,{w:t,b:n})=>s(e,(e,a)=>(t*e+n-a)**2);function y(e){let[t,n]=[s(e,e=>e),s(e,(e,a)=>a)];var a=s(e,e=>(e-t)**2);return 1e-9<a?{w:e=s(e,(e,a)=>(e-t)*(a-n))/a,b:n-e*t}:null}async function b(e,a,{w:t,b:n}){t={"line/kernel":new e.data.Tensor(new Float32Array([t]),[1,1]),"line/bias":new e.data.Tensor(new Float32Array([n]),[1])};await a.setWeights(t),Object.values(t).forEach(e=>e.dispose())}let[f,$,a]=[4,3,60],x=e=>(e+f)*a,T=e=>($-e)*a,n=(n,s)=>Array.from({length:n},(e,a)=>{var t=6.8*a/(n-1)-3.4;return[t,s(t,a)]}),k={near:{title:"Points near a line",points:()=>n(14,(e,a)=>.6*e+.4+.5*Math.sin(37.7*(a+1)**1.3))},odd:{title:"One odd point",points:()=>[...n(9,e=>.5*e-.8),[3,-2.8]]},curve:{title:"Points on a curve",points:()=>n(15,e=>.4*e*e-2.2)},none:{title:"Empty: place your own",points:()=>[]}};let M=`<p>
        Click in the picture to add a point. Drag a point to move it, and click it to take it away.
        Then press <b>Play</b>. The learning rate says how long each step is.
    </p>
    <nav class="wrap demo-controls">
        <div class="field label suffix border small">
            <select data-example>${Object.entries(k).map(([e,{title:a}])=>`<option value="${e}">${t(a)}</option>`).join("")}</select>
            <label>Points</label><i>arrow_drop_down</i>
        </div>
        <div class="field label suffix border small">
            <select data-rate>${[.003,.01,.03,.1,.3].map(e=>`<option${.03===e?" selected":""}>${e}</option>`).join("")}</select>
            <label>Learning rate</label><i>arrow_drop_down</i>
        </div>
    </nav>
    ${e}
    <div class="grid live-line">
        <div class="s12 l8">
            <svg class="live-plot" viewBox="0 0 ${x(f)} ${T(-$)}" role="application"
                aria-label="The points and the line. The arrow keys move a mark, and Enter adds or removes a point there."></svg>
        </div>
        <div class="s12 l4">
            <p class="live-formula" data-formula></p>
            <p data-loss></p>
            <h2 class="h6 small">The loss, step by step</h2>
            <svg class="live-chart" role="img" aria-label="The loss after each step"></svg>
        </div>
    </div>
    <p class="note"><i>info</i><span data-note aria-live="polite">Loading GradWeaver…</span></p>
    <div class="try-it">
        <p><strong>Try it</strong></p>
        <ul>
            <li>Take "One odd point" and press Play. The one point far away pulls the whole line towards it. Drag it back to the others, and the line follows.</li>
            <li>Take "Points on a curve". The line does its best, but a straight line cannot bend. For that you need a <a class="link" href="#/demos/network">network</a>.</li>
            <li>Set the learning rate to 0.3 and start again. The steps are too long: the line swings more and more, and is lost.</li>
        </ul>
    </div>
    <p>The lesson <a class="link" href="#/learn/first-model">A first model</a> explains what happens here, and <a class="link" href="#/learn/learning">How a model learns</a> how the steps are found.</p>`;function l(a){a.innerHTML=M;let o=e=>a.querySelector(`[data-${e}]`),r=a.querySelector(".live-plot"),d=m(a.querySelector(".live-chart"),["line"]),p={points:k.near.points(),line:{w:-.8,b:1.5},step:0,model:null,gw:null,held:null,mark:null},s=e=>{o("note").textContent=e};function t(){let{points:e,line:t,mark:a}=p,n=([e,a])=>`cx="${x(e)}" cy="${T(a)}"`;var s=`<path class="grid-line" d="${[-3,-2,-1,1,2,3].map(e=>`M${x(e)},0V`+T(-$)).join("")}${[-2,-1,1,2].map(e=>`M0,${T(e)}H`+x(f)).join("")}"/>`+`<path class="axis" d="M0,${T(0)}H${x(f)}M${x(0)},0V${T(-$)}"/>`+`<text x="${x(f)-6}" y="${T(0)-6}" text-anchor="end">x</text><text x="${x(0)+6}" y="14">y</text>`,l=e.map(([e,a])=>`<line class="miss" x1="${x(e)}" x2="${x(e)}" y1="${T(a)}" y2="${T(t.w*e+t.b)}"/>`).join(""),i=[-f,f].map(e=>T(t.w*e+t.b)),l=(r.innerHTML=s+l+`<line class="line" x1="0" x2="${x(f)}" y1="${i[0]}" y2="${i[1]}"/>`+e.map(e=>`<circle class="dot" ${n(e)} r="6"/>`).join("")+(null===a?"":`<circle class="mark" ${n(a)} r="10"/>`),o("formula").textContent=`y = ${t.w.toFixed(2).replace("-","−")} · x `+`${(s=t.b)<0?"−":"+"} `+Math.abs(s).toFixed(2),0<e.length?y(e):null);o("loss").innerHTML=0===e.length?"No points yet.":`Step ${p.step} · loss <b>${g(e,t).toFixed(3)}</b>`+(null===l?"":`<br>The best line there is has a loss of ${Math.abs(g(e,l)).toFixed(3)}.`),d.draw()}function n(){var{points:e,line:a,step:t}=p,n=1<e.length?y(e):null;e.length<2?s("Place at least two points, then press Play."):0===t?s("The line starts anywhere. The dashed lines show how far each point is from it."):null!==n&&g(e,a)-g(e,n)<5e-4?s("The line has arrived: there is no better one for these points. Move a point, and it follows."):s("Each step turns and moves the line a little, so that the loss gets smaller.")}function l(){n(),t()}async function i(){p.line={w:2.4*Math.random()-1.2,b:4*Math.random()-2},p.step=0,d.clear(),await b(p.gw,p.model,p.line),0<p.points.length&&d.add(0,[g(p.points,p.line)]),l()}let h=u(a,{pace:()=>70,failed:e=>s("The training stopped: "+e.message),tick:async()=>{var e,a=[...p.points];a.length<2?(h.pause(),n()):(e=await(async(t,e,a)=>{(n=new t.data.Dataset(async([e,a])=>({x:new t.data.Tensor(new Float32Array([e]),[1]),y:new t.data.Tensor(new Float32Array([a]),[1])}),{batch:a.length})).add(...a),await e.fit(n,{epochs:1});var{"line/kernel":a,"line/bias":n}=await e.getWeights(),e={w:(await a.data())[0],b:(await n.data())[0]};return a.dispose(),n.dispose(),e})(p.gw,p.model,a),(a=g(a,e))<1e6?(p.line=e,p.step++,d.add(p.step,[a]),l()):(h.pause(),await i(),s("The steps were too long: each one jumped over the best line and landed further away. Choose a smaller learning rate. The line is back at a new start.")))}}),c=([e,a])=>[(2*e-1)*f,(1-2*a)*$];return v(r,{press:e=>{var a,t,e=c(e),n=([a,t]=[e][0],p.points.findIndex(e=>Math.hypot(x(e[0])-x(a),T(e[1])-T(t))<14));p.held={point:n<0?e:p.points[n],added:n<0,moved:!1},n<0&&p.points.push(e),l()},drag:e=>{var a=p.held,[e,t]=c(e);null!==a&&(a.moved||5<Math.hypot(x(e)-x(a.point[0]),T(t)-T(a.point[1])))&&(a.moved=!0,a.point.splice(0,2,e,t),l())},release:()=>{let a=p.held;(p.held=null)===a||a.added||a.moved||(p.points=p.points.filter(e=>e!==a.point),l())},move:e=>{r.matches(":focus-visible")&&(p.mark=c(e),t())},leave:()=>{p.mark=null,t()}}),o("example").addEventListener("change",()=>{p.points=k[o("example").value].points(),h.run(i)}),o("again").addEventListener("click",()=>h.run(i)),t(),h.run(async()=>{var{gw:e,resource:a}=await w("wasm");p.gw=e,p.model=await((e,a,t)=>{var n=new e.layers.Input({shape:[1]}),s=new e.layers.Dense({units:1,name:"line"}).connect(n);return e.model.create({inputs:[n],outputs:[s],losses:[new e.losses.MeanSquaredError],optimizer:new e.optimizers.SGD({learningRate:()=>t()}),resources:[a]})})(e,a,()=>Number(o("rate").value)),await b(e,p.model,p.line),d.add(0,[g(p.points,p.line)]),l()}),async()=>{await h.close(),await p.model?.dispose()}}export{l as mount};
