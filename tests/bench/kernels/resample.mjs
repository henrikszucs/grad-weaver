// Times resizing an image of 1024 x 1024 pixels to half its size and to double, with each filter
// (docs/plans/2026-12-07-ops-and-layers.md, step 8): resize is a resample along each spatial axis in
// turn, each result element a weighted sum of its taps, whose table the host builds. With and
// without antialiasing (which, when shrinking, widens the filter by the scale: twice the taps),
// and with the gradient (the transposed resample). The cases are resample-cases.mjs's; in Node on
// "js", "wasm" and WebGPU, and with --browser on WebGL and WebGPU in headless Chromium, or else
// Microsoft Edge (resample-page.mjs), timed by the clock as in Node.
//
//   node tests/bench/kernels/resample.mjs                      every filter, on "js" and "wasm", 1 thread and 8
//   node tests/bench/kernels/resample.mjs lanczos              only filters whose name has "lanczos"
//   node tests/bench/kernels/resample.mjs --threads 1,4        these numbers of threads
//   node tests/bench/kernels/resample.mjs --backends webgpu    these backends (js, wasm, webgpu; comma-separated)
//   node tests/bench/kernels/resample.mjs --browser            on "webgl2", "webgl" and "webgpu" in a browser
//   node tests/bench/kernels/resample.mjs --browser --swiftshader   WebGL and WebGPU drawn on the CPU (SwiftShader)
//   node tests/bench/kernels/resample.mjs --size 512           the image's height and width (default 1024)
//   node tests/bench/kernels/resample.mjs --channels 1         its channels (default 3)
//   node tests/bench/kernels/resample.mjs --runs 9             runs per case (default 5), the median
//
// It uses the sources (src/), not the build: it times ops, which users do not call.

import js from "../../../src/backend/js/index.js";
import wasm from "../../../src/backend/wasm/index.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { launch, serve } from "../browser/browser-server.mjs";
import { COLUMNS, FILTERS, timeFilter } from "./resample-cases.mjs";

const BACKENDS = { js, wasm, webgpu };
const CPU = new Set(["js", "wasm"]);

function parseOptions(args) {
    const options = { "filter": null, "runs": 5, "threads": [1, 8], "backends": null, "browser": false, "swiftshader": false, "size": 1024, "channels": 3, "batch": 1 };
    for (let index = 0; index < args.length; index++) {
        if (args[index] === "--runs" || args[index] === "--size" || args[index] === "--channels") {
            options[args[index].slice(2)] = Number(args[++index]);
        } else if (args[index] === "--threads") {
            options.threads = (args[++index] ?? "").split(",").map(Number);
        } else if (args[index] === "--backends") {
            options.backends = (args[++index] ?? "").split(",");
        } else if (args[index] === "--browser" || args[index] === "--swiftshader") {
            options[args[index].slice(2)] = true;
        } else {
            options.filter = args[index];
        }
    }
    options.backends ??= options.browser ? ["webgl2", "webgl", "webgpu"] : ["js", "wasm"];
    return options;
}

const options = parseOptions(process.argv.slice(2));
const filters = FILTERS.filter((name) => options.filter === null || name.includes(options.filter));
const settings = { "runs": options.runs, "size": options.size, "channels": options.channels, "batch": options.batch };
const row = (label, filter, columns) => console.log(`${label.padEnd(16)}${filter.padEnd(10)}${columns.map((ms) => (ms === null ? "-" : ms.toFixed(1)).padStart(15)).join("")}`);

const header = () => {
    console.log(`${options.size} x ${options.size} x ${options.channels} to ${Math.floor(options.size / 2)} and ${options.size * 2}; ${options.runs} runs per case, the median, in milliseconds; a step's own cost (a sum of a value of the result's shape) is taken off`);
    console.log("aa: antialiasing, which widens the filter when shrinking (nearest and area have none)\n");
    console.log(`${"".padEnd(16)}${"filter".padEnd(10)}${COLUMNS.map((name) => name.padStart(15)).join("")}`);
};

if (options.browser) {
    const server = await serve(new Map());
    const swiftshader = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"];
    const browser = await launch(options.swiftshader ? swiftshader : []);
    try {
        const page = await browser.newPage();
        await page.goto(`${server.url}/tests/bench/kernels/resample.html`);
        await page.waitForFunction(() => window.renderer !== undefined);
        console.log(`WebGL: ${await page.evaluate(() => window.renderer)}`);
        header();
        for (const backend of options.backends) {
            for (const filter of filters) {
                const timed = await page.evaluate(([each, name, values]) => window.timeResample(each, name, values), [backend, filter, settings]);
                if (timed.skipped) {
                    console.log(`${backend.padEnd(16)}${timed.skipped}`);
                    break;
                }
                row(backend, filter, timed.columns);
            }
        }
    } finally {
        await browser.close();
        server.close();
    }
} else {
    header();
    for (const backend of options.backends) {
        if (!(await BACKENDS[backend].isAvailable())) {
            console.log(`${backend.padEnd(16)}not available here`);
            continue;
        }
        for (const threads of CPU.has(backend) ? options.threads : [1]) {
            const device = await BACKENDS[backend].createDevice({ "resource": `resample-${backend}-${threads}`, "options": CPU.has(backend) ? { threads } : {} });
            // The workers start in the background.
            await new Promise((resolve) => setTimeout(resolve, 500));
            const label = CPU.has(backend) ? `${backend}, ${threads} thread${threads === 1 ? "" : "s"}` : backend;
            for (const filter of filters) {
                row(label, filter, await timeFilter(backend, device, filter, settings));
            }
            device.destroy();
        }
    }
}
