// Times single kernels on WebGL in a browser, on the GPU: the work of a training step of mnist-cnn,
// and shakespeare's products, one op at a time, at their shapes (browser-kernels-page.mjs), so
// that a faster kernel shows what it gains. Each draw is timed with a timer query
// (browser-timing.mjs), which Chromium has: this runs in headless Chromium, or else Microsoft
// Edge. Per case it prints the GPU time of each program a run draws, the final sum's among them.
//
//   node tests/bench/browser/browser-kernels.mjs              every case on "webgl2"
//   node tests/bench/browser/browser-kernels.mjs conv         only cases whose name has "conv"
//   node tests/bench/browser/browser-kernels.mjs --runs 50    runs per case (default 20)
//   node tests/bench/browser/browser-kernels.mjs --backend webgl
//   node tests/bench/browser/browser-kernels.mjs --kernels conv2dTranspose=webgl2.conv2dTranspose.direct
//                                             forces kernels (comma-separated op=kernel), to compare
//
// It uses the sources (src/), not the build: it times kernels, which users do not call.

import { launch, serve } from "./browser-server.mjs";

function parseOptions(args) {
    const options = { "filter": null, "runs": 20, "backend": "webgl2", "kernels": {} };
    for (let index = 0; index < args.length; index++) {
        if (args[index] === "--runs") {
            options.runs = Number(args[++index]);
        } else if (args[index] === "--backend") {
            options.backend = args[++index];
        } else if (args[index] === "--kernels") {
            options.kernels = Object.fromEntries((args[++index] ?? "").split(",").map((pair) => pair.split("=")));
        } else {
            options.filter = args[index];
        }
    }
    return options;
}

const { filter, runs, backend, kernels } = parseOptions(process.argv.slice(2));
const server = await serve(new Map());
const browser = await launch([]);
try {
    const page = await browser.newPage();
    await page.goto(`${server.url}/tests/bench/browser/browser-kernels.html`);
    await page.waitForFunction(() => window.timeKernel !== undefined);
    const cases = (await page.evaluate(() => window.kernelCases)).filter((name) => filter === null || name.includes(filter));
    console.log(`${runs} runs per case on "${backend}"; GPU milliseconds per run, of each program drawn\n`);
    for (const name of cases) {
        const timed = await page.evaluate(([each, settings]) => window.timeKernel(each, settings.backend, settings), [name, { runs, backend, kernels }]);
        if (timed.skipped) {
            console.log(`${name}: ${timed.skipped}`);
            continue;
        }
        console.log(`${name}${timed.disjoint ? " (the GPU's timer was disturbed: the times may be wrong)" : ""}`);
        for (const row of timed.programs) {
            console.log(`  ${row.gpu.toFixed(3).padStart(9)}  ${row.label}`);
        }
    }
} finally {
    await browser.close();
    server.close();
}
