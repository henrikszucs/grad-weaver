// Times single WebGL kernels at the shapes of the large networks (step 3 of
// docs/plans/done/2026-12-15-webgl-review.md), as large-kernels.mjs and long-rows.mjs time WebGPU's:
// GPT-2 small's embedding and its gradient (gather, scatterAdd into 50,257 rows), the gradients of a
// pad or roll (indexAdd), softmax and logSoftmax of long rows (GPT-2's attention and scores,
// Stable Diffusion's largest attention), cumulativeSum of long rows, the reductions and argMax of
// GPT-2's scores, and a layer normalization. By the clock, as in Node: the time of a step that sums
// the result's first elements, less that of a step that sums a small variable; the first run
// (which compiles) apart. Each case gets a device and a page call of its own, with at most
// `--limit` minutes; a case that fails is reported with its error, since finding those is what
// this is for. The page is browser-large-kernels-page.mjs.
//
//   node tests/bench/browser/browser-large-kernels.mjs                 every case on "webgl2"
//   node tests/bench/browser/browser-large-kernels.mjs scatterAdd      only cases whose name has "scatterAdd"
//   node tests/bench/browser/browser-large-kernels.mjs --backend webgl --runs 5
//   node tests/bench/browser/browser-large-kernels.mjs --kernels softmax=webgl2.softmax
//                                             forces kernels (comma-separated op=kernel), to compare
//   node tests/bench/browser/browser-large-kernels.mjs --swiftshader   WebGL drawn on the CPU
//
// It uses the sources (src/), not the build, in headless Chromium (Playwright's, or else
// Microsoft Edge).

import { launch, serve } from "./browser-server.mjs";

function parseOptions(args) {
    const options = { "filter": null, "runs": 5, "backend": "webgl2", "kernels": {}, "limit": 5, "swiftshader": false };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--runs" || arg === "--limit") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--backend") {
            options.backend = args[++index];
        } else if (arg === "--kernels") {
            options.kernels = Object.fromEntries((args[++index] ?? "").split(",").map((pair) => pair.split("=")));
        } else if (arg === "--swiftshader") {
            options.swiftshader = true;
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}. See the comment at the top of this file.`);
        } else {
            options.filter = arg;
        }
    }
    return options;
}

// A case in a page of its own: its times, or why it has none.
async function timeIn(browser, url, name, options) {
    const page = await browser.newPage();
    const ended = new Promise((resolve) => {
        page.on("crash", () => resolve({ "failed": "the browser's page crashed" }));
        setTimeout(() => resolve({ "failed": `not done after ${options.limit} minutes` }), options.limit * 60 * 1000).unref();
    });
    try {
        await page.goto(`${url}/tests/bench/browser/browser-large-kernels.html`);
        await page.waitForFunction(() => window.timeLargeKernel !== undefined, null, { "timeout": 120000 });
        const settings = { "runs": options.runs, "kernels": options.kernels };
        const timed = page.evaluate(([each, backend, given]) => window.timeLargeKernel(each, backend, given), [name, options.backend, settings]).catch((error) => ({ "failed": error.message.split("\n")[0] }));
        return await Promise.race([timed, ended]);
    } finally {
        await page.close().catch(() => {});
    }
}

const options = parseOptions(process.argv.slice(2));
const server = await serve(new Map());
const browser = await launch(options.swiftshader ? ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] : []);
try {
    const page = await browser.newPage();
    await page.goto(`${server.url}/tests/bench/browser/browser-large-kernels.html`);
    await page.waitForFunction(() => window.largeKernelCases !== undefined);
    const cases = (await page.evaluate(() => window.largeKernelCases)).filter((name) => name !== "overhead" && (options.filter === null || name.includes(options.filter)));
    await page.close();
    const overhead = await timeIn(browser, server.url, "overhead", options);
    if (overhead.failed || overhead.skipped) {
        console.log(`A step that sums a small value: ${overhead.failed ?? overhead.skipped}`);
        process.exitCode = 1;
    } else {
        console.log(`${browser.version()}, "${options.backend}"${options.swiftshader ? " on SwiftShader" : ""}: ${options.runs} runs per case; a step's own cost of ${overhead.mean.toFixed(3)} ms is taken off\n`);
        console.log(`${"case".padEnd(42)}${"first".padStart(10)}${"ms".padStart(10)}${"least".padStart(10)}  kernel`);
        for (const name of cases) {
            const timed = await timeIn(browser, server.url, name, options);
            if (timed.failed || timed.skipped) {
                console.log(`${name.padEnd(42)}  ${timed.failed ? `failed: ${timed.failed}` : timed.skipped}`);
                continue;
            }
            console.log(`${name.padEnd(42)}${timed.first.toFixed(1).padStart(10)}${(timed.mean - overhead.mean).toFixed(3).padStart(10)}${(timed.least - overhead.least).toFixed(3).padStart(10)}  ${timed.kernels.join(", ")}`);
        }
    }
} finally {
    await browser.close();
    server.close();
}
