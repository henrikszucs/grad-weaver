// The zoo's networks in a browser (docs/plans/done/2026-12-20-model-zoo.md, step 2): each network of
// networks.mjs on "webgpu" (or the backends named) in headless Chromium, timed as zoo.mjs times them
// in Node (timing.mjs), in float32: a training step as one fit() of many batches, and a prediction
// of a batch. Each network on each backend gets a page of its own (zoo-browser-page.mjs), closed
// after it, and at most `--limit` minutes.
//
//   node tests/bench/zoo/zoo-browser.mjs                        every network on "webgpu" in Chromium
//   node tests/bench/zoo/zoo-browser.mjs resnet18 --backends webgpu,wasm --engines chromium,firefox
//   --batches 20 (a timed fit's), --runs 3 (fits timed, the least), --warm-up 8 (seconds before),
//   --threads 8 (of "wasm"), --headed, --limit 20 (minutes a page), --json results.json
//
// It uses the sources (src/), served from the repository, in Playwright's Chromium (or else
// Microsoft Edge) unless --engines says otherwise; headless Chromium uses the machine's GPU.

import { writeFile } from "node:fs/promises";
import { launchEngine, serve } from "../browser/browser-server.mjs";
import { NETWORKS } from "./networks.mjs";

const ENGINES = ["chromium", "firefox", "webkit"];

function parse(argv) {
    const options = { "names": [], "backends": ["webgpu"], "engines": ["chromium"], "batches": 20, "runs": 3, "warmUp": 8, "threads": 8, "headed": false, "limit": 20, "json": null };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (arg === "--backends" || arg === "--engines") {
            options[arg.slice(2)] = (argv[++index] ?? "").split(",").filter((each) => each !== "");
        } else if (["--batches", "--runs", "--threads", "--limit"].includes(arg)) {
            options[arg.slice(2)] = Number(argv[++index]);
        } else if (arg === "--warm-up") {
            options.warmUp = Number(argv[++index]);
        } else if (arg === "--headed") {
            options.headed = true;
        } else if (arg === "--json") {
            options.json = argv[++index];
        } else if (Object.hasOwn(NETWORKS, arg)) {
            options.names.push(arg);
        } else {
            throw new Error(`Unknown option or network ${arg} (the networks: ${Object.keys(NETWORKS).join(", ")}). See the comment at the top of this file.`);
        }
    }
    const engine = options.engines.find((name) => !ENGINES.includes(name));
    if (engine) {
        throw new Error(`There is no engine "${engine}": ${ENGINES.join(", ")}.`);
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

// One network on one backend in a page of its own: its result, or what ended the page.
async function measureIn(browser, url, name, backend, options) {
    const page = await browser.newPage();
    const ended = new Promise((resolve) => {
        page.on("crash", () => resolve({ "failed": { "stage": "the page", "name": "crash", "message": "the browser's page crashed" } }));
        setTimeout(() => resolve({ "failed": { "stage": "the page", "name": "time limit", "message": `not done after ${options.limit} minutes` } }), options.limit * 60 * 1000).unref();
    });
    try {
        await page.goto(`${url}/tests/bench/zoo/zoo-browser.html`);
        await page.waitForFunction(() => window.environment !== undefined, null, { "timeout": 120000 });
        const environment = await page.evaluate(() => window.environment);
        const settings = { "batches": options.batches, "runs": options.runs, "warmUp": options.warmUp * 1000, "threads": options.threads };
        const measured = page.evaluate(([which, on, given]) => window.measureZoo(which, on, given), [name, backend, settings])
            .catch((error) => ({ "failed": { "stage": "the page", "name": "closed", "message": error.message.split("\n")[0] } }));
        return { environment, ...(await Promise.race([measured, ended])) };
    } finally {
        await page.close().catch(() => {});
    }
}

const lineOf = (name, backend, result) => {
    if (result.skipped) {
        return `  ${name} on "${backend}": ${result.skipped}`;
    }
    if (result.failed) {
        return `  ${name} on "${backend}": failed at ${result.failed.stage}: ${result.failed.name}: ${result.failed.message}`;
    }
    return `  ${name} float32  "${backend}" batch ${result.batch}: a step ${result.step.toFixed(2)} ms (${Math.round(result.batch / result.step * 1000).toLocaleString("en")} samples/s), a prediction ${result.prediction.toFixed(2)} ms`;
};

const options = parse(process.argv.slice(2));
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
            for (const name of options.names) {
                for (const backend of options.backends) {
                    const result = await measureIn(browser, server.url, name, backend, options);
                    if (!named && result.environment) {
                        console.log(`${engine} ${browser.version()}${options.headed ? " (with a window)" : ""}: GradWeaver ${result.environment.library}; WebGL: ${result.environment.renderer}`);
                        named = true;
                    }
                    console.log(lineOf(name, backend, result));
                    delete result.environment;
                    results.push({ engine, "version": browser.version(), "network": name, backend, "precision": "float32", ...result });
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
    await writeFile(options.json, `${JSON.stringify({ "date": new Date().toISOString(), "options": { ...options, "json": undefined }, results }, null, 4)}\n`);
    console.log(`\nThe results are in ${options.json}.`);
}
