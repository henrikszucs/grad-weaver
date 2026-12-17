// Times the networks of large.mjs (ResNet-50, GPT-2 small; large-networks.mjs) in a browser, on
// the backends that only a browser has, "webgl2" and "webgl", beside "webgpu" (step 3 of
// docs/plans/done/2026-12-15-webgl-review.md): how long each takes to build, its first training step
// and prediction (they compile), a later step and prediction (the median of `--runs`), the planned
// peak and what the resource holds after. A network that fails is reported with the stage and the
// error, since finding those is what this is for. Each network on each backend gets a page of its
// own, closed after it (a lost context or a crashed page ends only that one), and at most
// `--limit` minutes. The page is browser-large-page.mjs.
//
//   node tests/bench/browser/browser-large.mjs                            every network on webgl2, webgl, webgpu
//   node tests/bench/browser/browser-large.mjs --networks gpt2 --backends webgl2
//   node tests/bench/browser/browser-large.mjs --batch 2 --runs 3        samples per step, steps timed
//   node tests/bench/browser/browser-large.mjs --predict                 predictions only: no training step
//   node tests/bench/browser/browser-large.mjs --engines firefox,webkit --headed
//   node tests/bench/browser/browser-large.mjs --limit 30 --json results.json
//
// It uses the sources (src/), not the build, in headless Chromium (Playwright's, or else Microsoft
// Edge) unless --engines says otherwise.

import { writeFile } from "node:fs/promises";
import { launchEngine, serve } from "./browser-server.mjs";
import { NETWORKS } from "../large/large-networks.mjs";

const ENGINES = ["chromium", "firefox", "webkit"];

function parseOptions(args) {
    const options = { "networks": Object.keys(NETWORKS), "backends": ["webgl2", "webgl", "webgpu"], "engines": ["chromium"], "batch": null, "runs": 3, "predict": false, "threads": 8, "headed": false, "limit": 20, "json": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--predict" || arg === "--headed") {
            options[arg.slice(2)] = true;
        } else if (arg === "--networks" || arg === "--backends" || arg === "--engines") {
            options[arg.slice(2)] = (args[++index] ?? "").split(",").filter((name) => name !== "");
        } else if (arg === "--batch" || arg === "--runs" || arg === "--threads" || arg === "--limit") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--json") {
            options.json = args[++index];
        } else {
            throw new Error(`Unknown option ${arg}. See the comment at the top of this file.`);
        }
    }
    const network = options.networks.find((name) => !NETWORKS[name]);
    if (network) {
        throw new Error(`Unknown network "${network}". There are: ${Object.keys(NETWORKS).join(", ")}.`);
    }
    const engine = options.engines.find((name) => !ENGINES.includes(name));
    if (engine) {
        throw new Error(`There is no engine "${engine}": ${ENGINES.join(", ")}.`);
    }
    return options;
}

const megabytes = (bytes) => `${(bytes / 2 ** 20).toFixed(0)} MB`;
const seconds = (milliseconds) => `${(milliseconds / 1000).toFixed(2)} s`;

// The lines of a result's report.
function report(result) {
    if (result.skipped) {
        return [`  ${result.skipped}`];
    }
    const lines = [];
    if (result.parameters !== undefined) {
        lines.push(`  ${(result.parameters / 1e6).toFixed(1)} M parameters, ${result.layers} layers, batch ${result.batch}; built in ${seconds(result.build)}`);
    }
    if (result.firstStep !== undefined) {
        lines.push(`  training: first step ${seconds(result.firstStep)}${result.step === undefined ? "" : `, then ${result.step.toFixed(1)} ms a step (${(result.step / result.batch).toFixed(1)} ms a sample)`}; ${result.ops} ops, planned peak ${megabytes(result.peak)}`);
    }
    if (result.firstPrediction !== undefined) {
        lines.push(`  predicting: first ${seconds(result.firstPrediction)}${result.prediction === undefined ? "" : `, then ${result.prediction.toFixed(1)} ms a batch (${(result.prediction / result.batch).toFixed(1)} ms a sample)`}`);
    }
    if (result.held !== undefined) {
        lines.push(`  held after: ${megabytes(result.held)}`);
    }
    if (result.failed) {
        lines.push(`  failed at ${result.failed.stage}: ${result.failed.name}: ${result.failed.message}`);
    }
    return lines;
}

// One network on one backend in a page of its own: its result, or what ended the page.
async function measureIn(browser, url, name, backend, options) {
    const page = await browser.newPage();
    const ended = new Promise((resolve) => {
        page.on("crash", () => resolve({ "failed": { "stage": "the page", "name": "crash", "message": "the browser's page crashed" } }));
        setTimeout(() => resolve({ "failed": { "stage": "the page", "name": "time limit", "message": `not done after ${options.limit} minutes` } }), options.limit * 60 * 1000).unref();
    });
    try {
        await page.goto(`${url}/tests/bench/browser/browser-large.html`);
        await page.waitForFunction(() => window.environment !== undefined, null, { "timeout": 120000 });
        const environment = await page.evaluate(() => window.environment);
        const settings = { "batch": options.batch, "runs": options.runs, "predict": options.predict, "threads": options.threads };
        const measured = page.evaluate(([which, on, given]) => window.measureLarge(which, on, given), [name, backend, settings]).catch((error) => ({ "failed": { "stage": "the page", "name": "closed", "message": error.message.split("\n")[0] } }));
        return { environment, ...(await Promise.race([measured, ended])) };
    } finally {
        await page.close().catch(() => {});
    }
}

const options = parseOptions(process.argv.slice(2));
const server = await serve(new Map());
const results = [];
try {
    for (const engine of options.engines) {
        const browser = await launchEngine(engine, { "headed": options.headed });
        if (browser === null) {
            console.log(`${engine}: does not start here (npx playwright install ${engine}); skipped`);
            continue;
        }
        try {
            let named = false;
            for (const name of options.networks) {
                for (const backend of options.backends) {
                    const result = await measureIn(browser, server.url, name, backend, options);
                    if (!named && result.environment) {
                        console.log(`${engine} ${browser.version()}${options.headed ? " (with a window)" : ""}: GradWeaver ${result.environment.library}; WebGL: ${result.environment.renderer}\n`);
                        named = true;
                    }
                    console.log(`${name} on "${backend}"${backend === "wasm" ? `, ${options.threads} threads` : ""}:`);
                    report(result).forEach((line) => console.log(line));
                    delete result.environment;
                    results.push({ engine, "version": browser.version(), "network": name, backend, ...result });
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
    await writeFile(options.json, `${JSON.stringify({ "date": new Date().toISOString(), "runs": options.runs, results }, null, 4)}\n`);
    console.log(`\nThe results are in ${options.json}.`);
}
