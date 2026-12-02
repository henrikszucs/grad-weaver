// Measures how fast GradWeaver trains in a browser, on the backends a browser has: "webgl2",
// "webgl" (also with its values packed into bytes, "webgl:bytes", as on WebGL 1 that cannot
// render to float textures), "webgpu", "wasm" and "js". The models and samples are train.mjs's
// (workloads.mjs), timed the same way (gradweaver.mjs); the samples are loaded here and served to
// a page (browser-page.mjs), which trains them in headless Chromium through Playwright, or else
// Microsoft Edge, on the GPU.
//
//   npm run build, then:
//   node tests/bench/browser.mjs                            every benchmark on every backend
//   node tests/bench/browser.mjs mnist shakespeare          only these benchmarks
//   node tests/bench/browser.mjs --backend webgl2,wasm      only these backends
//   node tests/bench/browser.mjs --steps 50 --runs 3        steps per benchmark, timed passes
//   node tests/bench/browser.mjs --swiftshader              WebGL and WebGPU drawn on the CPU
//   node tests/bench/browser.mjs --json results.json        also writes the results as JSON
//
// It runs the built library (dist/). A benchmark whose dataset is missing is skipped. The models
// are measured afterwards on at most TEST_SAMPLES test samples (train.mjs: 2,000), which "webgl"
// predicts in one batch: its tensors hold at most 2^24 values, fewer than mnist-cnn's first
// convolution makes of 2,000 images.

import { readFile, writeFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";
import { isDownloaded } from "../../datasets/index.mjs";
import { BENCHMARKS, describeResult, samplesOf, WARMUP } from "./workloads.mjs";

const ROOT = path.resolve(import.meta.dirname, "../..");
const TEST_SAMPLES = 256;
const BACKENDS = ["webgl2", "webgl", "webgl:bytes", "webgpu", "wasm"];
const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".html": "text/html", ".json": "application/json", ".wasm": "application/wasm", ".map": "application/json" };

function parseOptions(args) {
    const options = { "names": [], "backends": BACKENDS, "steps": 100, "runs": 1, "swiftshader": false, "json": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--backend") {
            options.backends = (args[++index] ?? "").split(",").filter((name) => name !== "");
        } else if (arg === "--steps" || arg === "--runs") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--swiftshader") {
            options.swiftshader = true;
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
    if (!Number.isInteger(options.steps) || options.steps <= WARMUP || !Number.isInteger(options.runs) || options.runs < 1) {
        throw new Error(`--steps must be a whole number above ${WARMUP}, and --runs one of at least 1.`);
    }
    return options;
}

/**
 * A benchmark's samples as one binary file for the page: a 4-byte header length, the header
 * (JSON: shape, outputs, kind, counts, sizes and arrays), zeros up to a multiple of 4 bytes, then
 * the training samples' x and y, and the test samples' x and y.
 */
function payloadOf(samples, count) {
    const train = samples.train(count);
    const test = samples.test.slice(0, TEST_SAMPLES);
    const kindOf = (array) => (array instanceof Int32Array ? "int32" : "float32");
    const header = {
        "shape": samples.shape, "outputs": samples.outputs, "kind": samples.kind,
        "trainCount": train.length, "testCount": test.length,
        "xSize": train[0].x.length, "ySize": train[0].y.length, "x": kindOf(train[0].x), "y": kindOf(train[0].y)
    };
    const text = new TextEncoder().encode(JSON.stringify(header));
    const start = 4 + Math.ceil(text.length / 4) * 4;
    const parts = [train.map((sample) => sample.x), train.map((sample) => sample.y), test.map((sample) => sample.x), test.map((sample) => sample.y)];
    const bytes = new Uint8Array(start + parts.flat().reduce((sum, array) => sum + array.length * 4, 0));
    new DataView(bytes.buffer).setUint32(0, text.length, true);
    bytes.set(text, 4);
    let offset = start;
    for (const array of parts.flat()) {
        const typed = array instanceof Int32Array ? array : Float32Array.from(array);
        bytes.set(new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength), offset);
        offset += typed.byteLength;
    }
    return bytes;
}

// Serves the repository, the benchmarks' samples (/bench-samples/<name>) and, for the datasets'
// module, which reads files with Node, a stand-in: the page loads no dataset itself.
async function serve(payloads) {
    const server = http.createServer(async (request, response) => {
        const pathname = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
        // Cross-origin isolation, which threads (SharedArrayBuffer) need.
        const headers = { "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" };
        if (pathname.startsWith("/bench-samples/")) {
            response.writeHead(200, { ...headers, "content-type": "application/octet-stream" }).end(payloads.get(pathname.slice(15)));
            return;
        }
        if (pathname === "/datasets/index.mjs") {
            response.writeHead(200, { ...headers, "content-type": "text/javascript" }).end("export async function load() {\n    throw new Error(\"The page loads no dataset.\");\n}\n");
            return;
        }
        const file = path.resolve(ROOT, `.${pathname}`);
        try {
            const body = await readFile(file);
            response.writeHead(200, { ...headers, "content-type": TYPES[path.extname(file)] ?? "application/octet-stream" }).end(body);
        } catch {
            response.writeHead(404).end();
        }
    });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    return { "url": `http://localhost:${server.address().port}`, "close": () => server.close() };
}

// A headless browser: Playwright's Chromium, or else Microsoft Edge.
async function launch(args) {
    for (const channel of ["chromium", "msedge"]) {
        try {
            return await chromium.launch({ "headless": true, channel, args });
        } catch {
            // The next one.
        }
    }
    throw new Error("No browser starts: install Chromium with \"npx playwright install chromium\".");
}

const options = parseOptions(process.argv.slice(2));
const names = options.names.length > 0 ? options.names : Object.keys(BENCHMARKS);
const payloads = new Map();
for (const name of names) {
    const benchmark = BENCHMARKS[name];
    if (await isDownloaded(benchmark.dataset)) {
        payloads.set(name, payloadOf(await samplesOf(benchmark), options.steps * benchmark.batch));
    }
}

const server = await serve(payloads);
const browser = await launch(options.swiftshader ? ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] : []);
const results = [];
try {
    const page = await browser.newPage();
    await page.goto(`${server.url}/tests/bench/browser.html`);
    await page.waitForFunction(() => window.environment !== undefined);
    const environment = { ...await page.evaluate(() => window.environment), "date": new Date().toISOString() };
    console.log(`GradWeaver ${environment.library} in ${environment.browser}; WebGL: ${environment.renderer}`);
    console.log(`${options.steps} steps per benchmark, the first ${WARMUP} not timed${options.runs > 1 ? `, the median of ${options.runs} runs` : ""}\n`);
    const widths = [20, 12, 9, 11, 13, 22];
    const line = (values) => values.map((value, index) => (index < 2 ? String(value).padEnd(widths[index]) : String(value).padStart(widths[index]))).join("  ");
    console.log(line(["benchmark", "backend", "ms/step", "samples/s", "peak memory", "result"]));
    for (const name of names) {
        if (!payloads.has(name)) {
            console.log(line([name, "", "", "", "", `no dataset ${BENCHMARKS[name].dataset}`]));
            continue;
        }
        for (const backend of options.backends) {
            const measured = await page.evaluate(([benchmark, which, settings]) => window.runBenchmark(benchmark, which, settings), [name, backend, { "steps": options.steps, "runs": options.runs }]);
            if (measured.skipped) {
                console.log(line([name, backend, "", "", "", measured.skipped]));
                continue;
            }
            results.push({ "benchmark": name, backend, "steps": options.steps, ...measured });
            console.log(line([name, backend, measured.msPerStep.toFixed(2), Math.round(measured.samplesPerSecond).toLocaleString("en"), `${(measured.peakMemory / 1048576).toFixed(1)} MB`, describeResult(measured.result)]));
        }
    }
    if (options.json) {
        await writeFile(options.json, `${JSON.stringify({ environment, "steps": options.steps, "runs": options.runs, "warmup": WARMUP, results }, null, 4)}\n`);
        console.log(`\nThe results are in ${options.json}.`);
    }
} finally {
    await browser.close();
    server.close();
}
