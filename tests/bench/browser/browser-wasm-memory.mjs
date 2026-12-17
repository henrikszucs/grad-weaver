// The "wasm" backend beyond one WebAssembly memory (4 GiB) in browsers, with memories of their
// real size (the browser tests make them small: tests/browser/pages/memories.js): in Chromium
// (Playwright's, or else Microsoft Edge), Firefox and WebKit, from the sources,
// - what the engine gives: the largest ArrayBuffer, SharedArrayBuffer and typed array, a
//   WebAssembly memory grown to 4 GiB, shared and not;
// - "large": wasm-memory.mjs's network of `--weights` GiB of weights (Dense layers of 16,384
//   units, 1 GiB each) predicts, its values in several memories;
// - "value": wasm-value.mjs's network, whose one weight (`--inputs` x 16,384) is larger than a
//   memory, predicts.
// For each it prints what was measured, or the error the page got: the library's, which a user
// would see, or that the page itself ended (a crash, which is what must not happen).
//
//   node tests/bench/browser/browser-wasm-memory.mjs                      every engine, 1 thread and 4
//   node tests/bench/browser/browser-wasm-memory.mjs --engines firefox    these engines (comma-separated)
//   node tests/bench/browser/browser-wasm-memory.mjs --threads 1          these numbers of threads
//   node tests/bench/browser/browser-wasm-memory.mjs --weights 5          "large": GiB of weights (default 5)
//   node tests/bench/browser/browser-wasm-memory.mjs --inputs 70000       "value": the layer's inputs (default 70,000: 4.6 GB)
//   node tests/bench/browser/browser-wasm-memory.mjs --only large         one of "limits", "large", "value"
//
// Each case runs in a page of its own, one after another. A browser takes about twice the
// weights of memory, so it asks for 16 GB free first. It uses the sources (src/), not the build.

import os from "node:os";
import { launchEngine, serve } from "./browser-server.mjs";

const ENGINES = ["chromium", "firefox", "webkit"];
const MINUTES = 20;

function parse(argv) {
    const options = { "engines": ENGINES.join(","), "threads": "1,4", "weights": 5, "inputs": 70000, "only": null };
    for (let index = 0; index < argv.length; index += 2) {
        const name = argv[index].replace(/^--/, "");
        if (!(name in options) || argv[index + 1] === undefined) {
            throw new Error(`Unknown option ${argv[index]}. See the comment at the top of this file.`);
        }
        options[name] = typeof options[name] === "number" ? Number(argv[index + 1]) : argv[index + 1];
    }
    return options;
}

// What `call` (a function of the page, by name, with `argument`) returns in a page of its own, or
// { error } where the page ended, or took longer than MINUTES.
async function inPage(browser, url, call, argument) {
    const page = await browser.newPage();
    try {
        const crashed = new Promise((resolve) => {
            page.on("crash", () => resolve({ "error": "THE PAGE CRASHED" }));
            page.on("close", () => resolve({ "error": "THE PAGE CLOSED" }));
        });
        await page.goto(`${url}/tests/bench/browser/browser-wasm-memory.html`);
        await page.waitForFunction(() => window.ready === true, null, { "timeout": 120000 });
        const result = page.evaluate(([name, given]) => window[name](given), [call, argument]).catch((error) => ({ "error": `the page's call ended: ${error.message.split("\n")[0]}` }));
        const late = new Promise((resolve) => setTimeout(() => resolve({ "error": `no result in ${MINUTES} minutes` }), MINUTES * 60000).unref());
        return await Promise.race([result, crashed, late]);
    } finally {
        await page.close().catch(() => {});
    }
}

const describe = (result) => (result.error
    ? `FAILED with ${result.error}`
    : `first ${result.first.toFixed(1)} s, then ${result.later.toFixed(2)} s; holds ${result.heldMB} MB in ${result.memories} memories; the second copied ${result.copiedMB} MB between them and ran ${result.inJavaScript} kernels in JavaScript; ${result.sum === undefined ? `scores ${result.scores}` : `sum ${result.sum}`}`);

const options = parse(process.argv.slice(2));
if (os.freemem() < 16 * 2 ** 30) {
    throw new Error(`Only ${(os.freemem() / 2 ** 30).toFixed(1)} GB of memory are free: the cases take up to 16.`);
}
const server = await serve(new Map());
try {
    for (const engine of options.engines.split(",")) {
        const browser = await launchEngine(engine);
        if (browser === null) {
            console.log(`\n${engine}: does not start here (npx playwright install ${engine}); skipped`);
            continue;
        }
        try {
            console.log(`\n${engine} ${browser.version()}:`);
            if (options.only === null || options.only === "limits") {
                const limits = await inPage(browser, server.url, "limits");
                for (const [name, value] of Object.entries(limits)) {
                    console.log(`  ${name}: ${value}`);
                }
            }
            for (const threads of options.threads.split(",").map(Number)) {
                if (options.only === null || options.only === "large") {
                    console.log(`  large, ${options.weights} GiB of weights, ${threads} thread${threads === 1 ? "" : "s"}: ${describe(await inPage(browser, server.url, "large", { "weights": options.weights, threads }))}`);
                }
                if (options.only === null || options.only === "value") {
                    console.log(`  value, ${options.inputs} x 16,384 weights, ${threads} thread${threads === 1 ? "" : "s"}: ${describe(await inPage(browser, server.url, "value", { "inputs": options.inputs, threads }))}`);
                }
            }
        } finally {
            await browser.close().catch(() => {});
        }
    }
} finally {
    server.close();
}
