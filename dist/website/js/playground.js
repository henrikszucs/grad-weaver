import{h as m,P as g}from"./app.js";var e=`// Random numbers from a seed: the same seed gives the same numbers.
function randomFrom(seed) {
    return () => {
        seed = (seed + 0x6d2b79f5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
const random = randomFrom(1);`;let h=[{title:"A first model: a line through points",code:`import gw from "gradweaver";

${e}

// 100 points near the line y = 2x + 1.
const points = Array.from({ "length": 100 }, () => {
    const x = random() * 4 - 2;
    return [x, 2 * x + 1 + (random() - 0.5) * 0.6];
});

// One number in, one number out: y = w·x + b.
const input = new gw.layers.Input({ "shape": [1] });
const output = new gw.layers.Dense({ "units": 1 }).connect(input);
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05 })
});

const dataset = new gw.data.Dataset(async ([x, y]) => ({
    "x": new gw.data.Tensor([x], [1]),
    "y": new gw.data.Tensor([y], [1])
}), { "batch": 10, "shuffle": true, "seed": 1 });
dataset.add(...points);

await model.fit(dataset, {
    "epochs": 20,
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            if (epoch % 5 === 4) {
                console.log(\`epoch \${epoch + 1}: loss \${logs.losses.train[0].toFixed(4)}\`);
            }
        }
    }
});

// At x = 0 the model answers b, at x = 1 it answers w + b.
const answers = await model.predict(new gw.data.Tensor([0, 1], [2, 1]));
const [atZero, atOne] = await answers.data();
console.log(\`w = \${(atOne - atZero).toFixed(3)}, b = \${atZero.toFixed(3)}\`);
await model.dispose();
`},{title:"Classes: inside or outside a circle",code:`import gw from "gradweaver";

${e}

// Points in a square; the class is 1 inside the circle of radius 0.7, else 0.
const points = Array.from({ "length": 1000 }, () => [random() * 2 - 1, random() * 2 - 1]);
const inside = ([x, y]) => (x * x + y * y < 0.49 ? 1 : 0);

const input = new gw.layers.Input({ "shape": [2] });
const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu" }).connect(input);
const score = new gw.layers.Dense({ "units": 1 }).connect(hidden);
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [score],
    "losses": [new gw.losses.BinaryCrossEntropy()],
    "metrics": [new gw.metrics.BinaryAccuracy({ "name": "accuracy" })],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 })
});

const samples = (list) => {
    const dataset = new gw.data.Dataset(async (point) => ({
        "x": new gw.data.Tensor(point, [2]),
        "y": new gw.data.Tensor([inside(point)], [1])
    }), { "batch": 32, "shuffle": true, "seed": 1 });
    dataset.add(...list);
    return dataset;
};

await model.fit(samples(points.slice(0, 800)), { "epochs": 30 });
const { metrics } = await model.evaluate(samples(points.slice(800)));
console.log(\`right on \${(100 * metrics[0]).toFixed(1)}% of 200 new points\`);

// The chance that (0, 0) and (0.9, 0.9) are inside: a sigmoid of the score.
const scores = await (await model.predict(new gw.data.Tensor([0, 0, 0.9, 0.9], [2, 2]))).data();
for (const [index, value] of scores.entries()) {
    console.log(\`point \${index}: \${(100 / (1 + Math.exp(-value))).toFixed(1)}% inside\`);
}
await model.dispose();
`},{title:"Backends: where a model runs",code:`import gw from "gradweaver";

// What this browser offers.
for (const backend of ["webgpu", "webgl2", "webgl", "wasm", "js"]) {
    console.log(backend.padEnd(7), (await gw.backend.isAvailable(backend)) ? "available" : "not here");
}

// "auto" picks the fastest of them; a model runs on the resources it names.
const resource = await gw.backend.addResource({ "backend": "auto" });
console.log("auto chose:", gw.backend.listResources().find((info) => info.id === resource));

const input = new gw.layers.Input({ "shape": [256] });
const hidden = new gw.layers.Dense({ "units": 256, "activation": "relu" }).connect(input);
const output = new gw.layers.Dense({ "units": 10 }).connect(hidden);
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
    "optimizer": new gw.optimizers.Adam(),
    "resources": [resource]
});

const batch = new gw.data.Tensor(new Float32Array(64 * 256).fill(0.5), [64, 256]);
const started = performance.now();
for (let i = 0; i < 20; i++) {
    (await model.predict(batch)).dispose();
}
console.log(\`20 predictions of 64 rows: \${(performance.now() - started).toFixed(0)} ms\`);
await model.dispose();
await gw.backend.removeResource(resource);
`},{title:"Saving and loading, in memory",code:`import gw from "gradweaver";

const input = new gw.layers.Input({ "shape": [3] });
const output = new gw.layers.Dense({ "units": 2, "name": "scores" }).connect(input);
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.Adam()
});
console.log(String(model.summary()));

// export() gives the file in chunks: here they are kept in memory.
const chunks = [];
await model.export((chunk) => {
    chunks.push(chunk);
});
const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
chunks.reduce((at, chunk) => (bytes.set(chunk, at), at + chunk.length), 0);
console.log(\`model.gw: \${bytes.length} bytes\`);

// Loaded back, it predicts what the original does.
const loaded = await gw.model.import(bytes);
const x = new gw.data.Tensor([1, 2, 3], [1, 3]);
console.log("original:", await (await model.predict(x)).data());
console.log("loaded:  ", await (await loaded.predict(x)).data());
await Promise.all([model.dispose(), loaded.dispose()]);
`},{title:"Writing text with generate()",code:`import gw from "gradweaver";

// A tiny LSTM learns a short rhyme, character by character, and writes it on.
const text = "twinkle, twinkle, little star, how I wonder what you are. ".repeat(12);
const characters = [...new Set(text)].sort();
const numberOf = Object.fromEntries(characters.map((c, i) => [c, i]));
const encoded = Array.from(text, (c) => numberOf[c]);
const CONTEXT = 24;

const input = new gw.layers.Input({ "shape": [CONTEXT], "dtype": "int32" });
const embedded = new gw.layers.Embedding({ "inputDim": characters.length, "outputDim": 16 }).connect(input);
const memory = new gw.layers.LSTM({ "units": 64, "returnSequences": true }).connect(embedded);
const scores = new gw.layers.Dense({ "units": characters.length }).connect(memory);
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
    // A model that writes: one step through its layers per character.
    "generation": true
});

const windows = new gw.data.Dataset(async (start) => ({
    "x": new gw.data.Tensor(encoded.slice(start, start + CONTEXT), [CONTEXT], { "dtype": "int32" }),
    "y": new gw.data.Tensor(encoded.slice(start + 1, start + CONTEXT + 1), [CONTEXT], { "dtype": "int32" })
}), { "batch": 32, "shuffle": true, "seed": 1 });
windows.add(...Array.from({ "length": text.length - CONTEXT - 1 }, (_, start) => start));
await model.fit(windows, {
    "epochs": 5,
    "callbacks": { "onEpochEnd": (epoch, logs) => console.log(\`epoch \${epoch + 1}: loss \${logs.losses.train[0].toFixed(3)}\`) }
});

const written = await model.generate(Array.from("twinkle", (c) => numberOf[c]), { "length": 80, "temperature": 0.5, "seed": 1 });
console.log("twinkle" + written.map((token) => characters[token]).join(""));
await model.dispose();
`}],y="gradweaver-playground-code",f=new URL("lib/gradweaver.mjs",document.baseURI).href,b=new URL("./playground-worker.js",import.meta.url),v=`<div class="playground">
    <nav class="wrap playground-bar">
        <div class="field border small suffix">
            <select data-example aria-label="Examples">
                <option value="" selected>Start from an example…</option>
                ${h.map(({title:e},t)=>`<option value="${t}">${e.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")}</option>`).join("")}
            </select>
            <i>arrow_drop_down</i>
        </div>
        <div class="max"></div>
        <label class="checkbox"><input type="checkbox" data-auto><span>Run as I type</span></label>
        <button class="border" data-stop hidden><i>stop</i><span>Stop</span></button>
        <button data-run><i>play_arrow</i><span>Run</span></button>
    </nav>
    <div class="playground-editor">
        <pre aria-hidden="true"><code></code></pre>
        <textarea data-code wrap="off" spellcheck="false" autocomplete="off" autocapitalize="off" aria-label="The program" aria-describedby="playground-keys"></textarea>
    </div>
    <nav class="playground-under">
        <span class="small-text" data-status>Ready.</span>
        <div class="max"></div>
        <span class="small-text" id="playground-keys">Ctrl + Enter runs it; Escape, then Tab, leaves the editor.</span>
        <button class="transparent small" data-clear><i>clear_all</i><span>Clear</span></button>
    </nav>
    <pre class="playground-output" data-output aria-live="polite" aria-label="Output"></pre>
</div>`;function t(t){t.innerHTML=v;let n=e=>t.querySelector(`[data-${e}]`),[o,a,s,r]=[n("code"),t.querySelector(".playground-editor code"),n("output"),n("status")],i=null,e=0,d=!1,l=()=>{a.innerHTML=m(o.value)+`

`},c=e=>{o.value=e,l()},p=(e,t)=>{var a=document.createElement("span");for(a.className="out-"+t,a.textContent=e+`
`,s.append(a);2e3<s.childElementCount;)s.firstElementChild.remove();s.scrollTop=s.scrollHeight},u=e=>{i?.terminate(),i=null,n("stop").hidden=!0,void 0!==e&&(r.textContent=e)};function w(){u(),s.replaceChildren();let a=new Worker(b,{type:"module"});i=a,n("stop").hidden=!1,r.textContent="Running…",a.addEventListener("message",({data:{kind:e,text:t}})=>{a===i&&("done"===e?u(`Done in ${t} s.`):"failed"===e?(p(t,"error"),u("Stopped by the error above.")):p(t,e))}),a.addEventListener("error",e=>{e.preventDefault(),a===i&&p(e.message||"The program could not be started.","error")}),a.postMessage({code:o.value,library:f})}return o.addEventListener("input",()=>{l(),localStorage.setItem(y,o.value),clearTimeout(e),n("auto").checked&&(e=setTimeout(w,1e3))}),o.addEventListener("scroll",()=>{var e=a.parentElement;e.scrollTop=o.scrollTop,e.scrollLeft=o.scrollLeft}),o.addEventListener("keydown",e=>{(e.ctrlKey||e.metaKey)&&"Enter"===e.key?(e.preventDefault(),w()):"Escape"===e.key?d=!0:"Tab"!==e.key||d||e.shiftKey?d=!1:(e.preventDefault(),document.execCommand("insertText",!1,"    ")||(o.setRangeText("    ",o.selectionStart,o.selectionEnd,"end"),o.dispatchEvent(new Event("input"))))}),n("example").addEventListener("change",e=>{var t=h[Number(e.target.value)];t&&(c(t.code),localStorage.setItem(y,t.code),r.textContent=`"${t.title}": press Run.`),e.target.value=""}),n("run").addEventListener("click",w),n("stop").addEventListener("click",()=>{u("Stopped."),p("Stopped: the program and everything it made were ended.","note")}),n("clear").addEventListener("click",()=>s.replaceChildren()),c((()=>{var e=sessionStorage.getItem(g);return sessionStorage.removeItem(g),e??localStorage.getItem(y)??h[0].code})()),()=>{clearTimeout(e),u()}}export{t as mount};
