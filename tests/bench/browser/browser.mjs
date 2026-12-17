// Measures how fast GradWeaver trains in a browser, on the backends a browser has: "webgl2",
// "webgl" (also with its values packed into bytes, "webgl:bytes", as on WebGL 1 that cannot
// render to float textures), "webgpu", "wasm" and "js"; on request, "webgl2:shared" and
// "webgl:shared", in a context made as an application makes its own. The models and samples are train.mjs's
// (workloads.mjs), timed the same way (gradweaver.mjs); the samples are loaded here and served to
// a page (browser-page.mjs), which trains them in headless Chromium through Playwright, or else
// Microsoft Edge, on the GPU.
//
//   npm run build, then:
//   node tests/bench/browser/browser.mjs                            every benchmark on every backend
//   node tests/bench/browser/browser.mjs mnist shakespeare          only these benchmarks
//   node tests/bench/browser/browser.mjs --backend webgl2,wasm      only these backends
//   node tests/bench/browser/browser.mjs --steps 50 --runs 3        steps per benchmark, timed passes
//   node tests/bench/browser/browser.mjs --swiftshader              WebGL and WebGPU drawn on the CPU
//   node tests/bench/browser/browser.mjs --json results.json        also writes the results as JSON
//
// It runs the built library (dist/). A benchmark whose dataset is missing is skipped. The models
// are measured afterwards on at most TEST_SAMPLES test samples (browser-server.mjs).

import { writeFile } from "node:fs/promises";
import { isDownloaded } from "../../../datasets/index.mjs";
import { launch, payloadOf, serve } from "./browser-server.mjs";
import { BENCHMARKS, describeResult, samplesOf, WARMUP } from "../shared/workloads.mjs";

const BACKENDS = ["webgl2", "webgl", "webgl:bytes", "webgpu", "wasm"];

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
    await page.goto(`${server.url}/tests/bench/browser/browser.html`);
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
