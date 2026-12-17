// Measures how fast GradWeaver predicts in browsers, as inference.mjs does in Node: model.predict()
// of the models of workloads.mjs, untrained, at batch sizes of 1 and the benchmark's, a call being
// a batch from host memory to its scores in host memory, on each backend of each engine: Chromium
// (Playwright's, or else Microsoft Edge), Firefox and WebKit, Safari's engine (Playwright's).
// WARMUP calls and passes until two agree within 5% (at most 10) are not timed, then the median of
// `--runs` passes of `--calls` calls. The page is browser-inference-page.mjs.
//
//   npm run build, then:
//   node tests/bench/browser/browser-inference.mjs                        every benchmark, engine and backend
//   node tests/bench/browser/browser-inference.mjs cifar10 shakespeare    only these benchmarks
//   node tests/bench/browser/browser-inference.mjs --engines firefox --headed
//                       Firefox with a window: on Windows only then does it give WebGPU an adapter
//   node tests/bench/browser/browser-inference.mjs --backends webgpu,webgl2 --batches 1,32
//   node tests/bench/browser/browser-inference.mjs --threads 8 --calls 100 --runs 5 --json results.json
//
// It runs the built library (dist/). A benchmark whose dataset is missing is skipped. What the
// engines lack is said, not failed: Playwright's WebKit has no WebGPU on Windows and Linux, and
// in its Windows port every turn of the event loop to a following task takes 15 to 30 ms, which
// any wait for the GPU or for threads pays (docs/plans/done/2026-12-12-inference-speed.md).

import { writeFile } from "node:fs/promises";
import { isDownloaded } from "../../../datasets/index.mjs";
import { launchEngine, payloadOf, serve } from "./browser-server.mjs";
import { BENCHMARKS, samplesOf } from "../shared/workloads.mjs";

const ENGINES = ["chromium", "firefox", "webkit"];
const BACKENDS = ["webgpu", "webgl2", "webgl", "wasm"];
const SETTLE = { "tolerance": 0.05, "most": 10 };

function parseOptions(args) {
    const options = { "names": [], "engines": ENGINES, "backends": BACKENDS, "batches": null, "calls": 50, "runs": 3, "threads": 1, "headed": false, "json": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--engines" || arg === "--backends") {
            options[arg.slice(2)] = (args[++index] ?? "").split(",").filter((name) => name !== "");
        } else if (arg === "--batches") {
            options.batches = (args[++index] ?? "").split(",").map(Number);
        } else if (arg === "--calls" || arg === "--runs" || arg === "--threads") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--headed") {
            options.headed = true;
        } else if (arg === "--json") {
            options.json = args[++index];
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else if (!BENCHMARKS[arg]) {
            throw new Error(`There is no benchmark "${arg}". The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        } else {
            options.names.push(arg);
        }
    }
    const unknown = options.engines.find((engine) => !ENGINES.includes(engine));
    if (unknown) {
        throw new Error(`There is no engine "${unknown}": ${ENGINES.join(", ")}.`);
    }
    return options;
}

const options = parseOptions(process.argv.slice(2));
const names = options.names.length > 0 ? options.names : Object.keys(BENCHMARKS);
const payloads = new Map();
for (const name of names) {
    const benchmark = BENCHMARKS[name];
    if (await isDownloaded(benchmark.dataset)) {
        payloads.set(name, payloadOf(await samplesOf(benchmark), 1));
    } else {
        console.log(`${name}: no dataset ${benchmark.dataset}, skipped`);
    }
}
const server = await serve(payloads);
const results = [];
try {
    for (const engine of options.engines) {
        const browser = await launchEngine(engine, { "headed": options.headed });
        if (browser === null) {
            console.log(`\n${engine}: does not start here (npx playwright install ${engine}); skipped`);
            continue;
        }
        try {
            const page = await browser.newPage();
            await page.goto(`${server.url}/tests/bench/browser/browser-inference.html`);
            await page.waitForFunction(() => window.environment !== undefined, null, { "timeout": 120000 });
            const environment = await page.evaluate(() => window.environment);
            console.log(`\n${engine} ${browser.version()}${options.headed ? " (with a window)" : ""}: GradWeaver ${environment.library}; WebGL: ${environment.renderer}; ${environment.cores} cores`);
            console.log(`${"benchmark".padEnd(14)}${"backend".padEnd(10)}${"batch".padStart(6)}${"ms/call".padStart(10)}${"samples/s".padStart(12)}`);
            for (const name of names.filter((which) => payloads.has(which))) {
                for (const backend of options.backends) {
                    const settings = { "batches": options.batches, "calls": options.calls, "runs": options.runs, "settle": SETTLE, "threads": options.threads };
                    const result = await page.evaluate(([which, on, given]) => window.predictBenchmark(which, on, given), [name, backend, settings]);
                    const label = backend === "wasm" ? `wasm:${options.threads}` : backend;
                    if (result.skipped) {
                        console.log(`${name.padEnd(14)}${label.padEnd(10)}  ${result.skipped}`);
                        results.push({ engine, "version": browser.version(), "benchmark": name, backend, "threads": options.threads, "skipped": result.skipped });
                        continue;
                    }
                    for (const [batch, msPerCall] of Object.entries(result)) {
                        console.log(`${name.padEnd(14)}${label.padEnd(10)}${batch.padStart(6)}${msPerCall.toFixed(3).padStart(10)}${Math.round(Number(batch) / msPerCall * 1000).toLocaleString("en").padStart(12)}`);
                        results.push({ engine, "version": browser.version(), "benchmark": name, backend, "threads": options.threads, "batch": Number(batch), msPerCall });
                    }
                }
            }
        } finally {
            await browser.close();
        }
    }
} finally {
    server.close();
}
if (options.json) {
    await writeFile(options.json, `${JSON.stringify({ "date": new Date().toISOString(), "settle": SETTLE, "calls": options.calls, "runs": options.runs, results }, null, 4)}\n`);
    console.log(`\nThe results are in ${options.json}.`);
}
