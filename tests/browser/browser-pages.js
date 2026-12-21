// What the browser tests share (browser*.test.js): a server of the repository on localhost, a
// headless browser of an engine (Chromium: Playwright's, or else Microsoft Edge; Firefox and
// WebKit: Playwright's), opening a page of tests/browser/pages/ that runs cases or checks something,
// and the pages, which pageTest() registers as tests. Each test file opens its own browser, so
// that the test runner runs them side by side. Under GRADWEAVER_STRICT (strict.js), as on CI, a page that
// cannot run fails where it would skip, but for the pages registered as `optional`.

import { readFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { test } from "node:test";
import { skipOrFail, STRICT } from "../helpers/strict.js";

const ROOT = path.resolve(import.meta.dirname, "..", "..");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".map": "application/json" };

let playwright = null;
try {
    playwright = await import("playwright");
} catch {
    // Not installed: the tests below are skipped.
}

// The engines, by Playwright's name.
const ENGINES = { "chromium": "Chromium", "firefox": "Firefox", "webkit": "WebKit" };

// How long a page may take to load its modules and start, in milliseconds: Playwright's default,
// 30 seconds, is too short for Firefox while the other browser tests run beside it; each test has
// a limit of its own.
const LOADING = 10 * 60 * 1000;

// Serves the repository's files on a free port of localhost.
async function serve() {
    const server = http.createServer(async (request, response) => {
        const pathname = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
        const file = path.resolve(ROOT, `.${pathname}`);
        if (!file.startsWith(ROOT + path.sep)) {
            response.writeHead(403).end();
            return;
        }
        try {
            const body = await readFile(file);
            response.writeHead(200, {
                "content-type": TYPES[path.extname(file)] ?? "application/octet-stream",
                // Cross-origin isolation, which SharedArrayBuffer (threads) needs.
                "cross-origin-opener-policy": "same-origin",
                "cross-origin-embedder-policy": "require-corp"
            });
            response.end(request.method === "HEAD" ? undefined : body);
        } catch {
            response.writeHead(404).end();
        }
    });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    return { "url": `http://localhost:${server.address().port}`, "close": () => server.close() };
}

// What Firefox is started with: its WebGPU, which it keeps behind this preference on Linux (on by
// default on Windows and macOS), so that the WebGPU pages use it wherever it finds an adapter.
// Playwright's WebKit on Linux has no WebGPU to turn on (navigator.gpu is undefined; 27.2).
const FIREFOX_PREFERENCES = { "dom.webgpu.enabled": true };

// A headless browser of an engine with `args` (Chromium's command line): for Chromium,
// Playwright's, or else Microsoft Edge; for Firefox and WebKit, Playwright's. Null, having skipped
// the test (or, under GRADWEAVER_STRICT, failed it), where none starts.
export async function launch(context, args = [], engine = "chromium") {
    if (!playwright) {
        skipOrFail(context, "Playwright is not installed");
        return null;
    }
    if (engine !== "chromium") {
        try {
            return await playwright[engine].launch({ "headless": true, args, ...(engine === "firefox" ? { "firefoxUserPrefs": FIREFOX_PREFERENCES } : {}) });
        } catch (error) {
            skipOrFail(context, `Playwright's ${ENGINES[engine]} does not start here; install it with "npx playwright install ${engine}" (${error.message.split("\n")[0]})`);
            return null;
        }
    }
    const failures = [];
    for (const channel of ["chromium", "msedge"]) {
        try {
            const browser = await playwright.chromium.launch({ "headless": true, channel, args });
            if (channel !== "chromium") {
                context.diagnostic(`Playwright's Chromium does not start here; this runs in ${channel}`);
            }
            return browser;
        } catch (error) {
            failures.push(`${channel}: ${error.message.split("\n")[0]}`);
        }
    }
    skipOrFail(context, `No browser starts; install Chromium with "npx playwright install chromium" (${failures.join("; ")})`);
    return null;
}

// How long a browser may take to close: one that stopped answering (WebKit did, under the load of a
// whole run) would hold its test to the test's limit and hide the error that ended it. A browser
// left open ends with the test's process (the runner's --test-force-exit; Playwright kills the
// browsers it started as the process exits).
const CLOSING = 30 * 1000;

/** Closes `browser`, waiting CLOSING for it at most, and then `server` (anything with close()). */
export async function closeAll(browser, server) {
    let timer;
    const late = new Promise((resolve) => {
        timer = setTimeout(resolve, CLOSING);
    });
    try {
        await Promise.race([browser.close(), late]);
    } finally {
        clearTimeout(timer);
        server.close();
    }
}

/**
 * Opens a page of tests/browser/pages/ that runs cases and reads its window.outcome: { results, ... },
 * { skipped } or { error }. Each result becomes a subtest; `describe(outcome)` says what ran them.
 * Under GRADWEAVER_STRICT a page that skips, or whose every result does (no backend of it is available),
 * fails, unless it is `optional`.
 */
export async function runCases(context, file, args, describe, engine = "chromium", optional = false) {
    const browser = await launch(context, args, engine);
    if (!browser) {
        return;
    }
    const server = await serve();
    try {
        const page = await browser.newPage();
        await page.goto(`${server.url}/tests/browser/pages/${file}`, { "timeout": LOADING });
        await page.waitForFunction(() => window.outcome !== undefined, null, { "timeout": LOADING });
        const outcome = await page.evaluate(() => window.outcome);
        if (outcome.error) {
            throw new Error(outcome.error);
        }
        if (outcome.skipped) {
            skipOrFail(context, outcome.skipped, optional);
            return;
        }
        if (STRICT && !optional && outcome.results.every((result) => result.skipped)) {
            throw new Error(`Every case was skipped (${outcome.results[0]?.skipped ?? "the page ran none"}), and GRADWEAVER_STRICT is set.`);
        }
        context.diagnostic(describe(outcome));
        for (const result of outcome.results) {
            await context.test(result.name, { "skip": result.skipped ?? false }, () => {
                if (!result.ok) {
                    throw new Error(result.error);
                }
            });
        }
    } finally {
        await closeAll(browser, server);
    }
}

// Opens a page of tests/browser/pages/ and reads its window.outcome: { ok, losses }, { skipped } or
// { error }. Skips the test without a browser or the page's needs; fails it with `failure` where
// the page's results disagree.
export async function checkPage(context, file, failure, engine = "chromium") {
    const browser = await launch(context, [], engine);
    if (!browser) {
        return;
    }
    const server = await serve();
    try {
        const page = await browser.newPage();
        await page.goto(`${server.url}/tests/browser/pages/${file}`, { "timeout": LOADING });
        const outcome = await page.evaluate(() => window.outcome);
        if (outcome.error) {
            throw new Error(outcome.error);
        }
        if (outcome.skipped) {
            skipOrFail(context, outcome.skipped);
            return;
        }
        context.diagnostic(`training losses: ${Object.entries(outcome.losses).map(([name, losses]) => `${name}: ${losses.join(", ")}`).join("; ")}`);
        if (!outcome.ok) {
            throw new Error(failure);
        }
    } finally {
        await closeAll(browser, server);
    }
}

// What the conformance pages ran on: each configuration's adapter or renderer.
const ranOn = (outcome) => `ran on: ${Object.entries(outcome.ran).map(([label, renderer]) => `${label} ${renderer}`).join(", ") || "nothing"}`;

// The pages of tests/browser/pages/, each a test: the CPU backends (threads.html, remote.html,
// memories.html: "wasm" beyond one memory, from the sources), and the
// cases of the GPU backends (webgpu.html, webgl.html) and their conformance sweep
// (conformance.html), which say what they ran on. A page is `file` where it is not its key's, and
// has `minutes` where it needs more than the limit of its kind.
const PAGES = {
    "threads": {
        "name": "the CPU backends, \"js\" and \"wasm\", on one thread and several in a browser train alike",
        "failure": "The backends or numbers of threads trained differently."
    },
    "remote": {
        "name": "a page trains on a resource that a Web Worker offers, as on its own, in a browser",
        "failure": "The worker's resource trained differently from the page's."
    },
    "memories": {
        "name": "a \"wasm\" resource of several WebAssembly memories trains as one of one memory, on one thread and several in a browser",
        "failure": "The resources of several memories trained differently from that of one."
    },
    "webgpu": {
        "name": "the WebGPU cases in a browser",
        "describe": (outcome) => `adapter: ${outcome.adapter || "unknown"}; float16 stored in 16 bits: ${outcome.f16}`
    },
    "webgl": {
        "name": "the WebGL cases in a browser, on \"webgl2\" and \"webgl\"",
        "describe": (outcome) => `renderers: ${Object.entries(outcome.renderers).map(([backend, kind]) => `${backend} ${kind}`).join(", ")}`
    },
    "conformance-webgpu": {
        "name": "the conformance sweep on \"webgpu\" in a browser",
        "file": "conformance.html?on=webgpu",
        "describe": ranOn,
        "minutes": 30
    },
    "conformance-webgl": {
        "name": "the conformance sweep on \"webgl2\" and \"webgl\" in a browser",
        "file": "conformance.html?on=webgl2,webgl,webgl%20bytes",
        "describe": ranOn,
        "minutes": 30
    }
};

/**
 * Registers the test of a page (a key of PAGES: "threads", "remote", "memories", "webgpu", "webgl",
 * "conformance-webgpu", "conformance-webgl") in an
 * engine ("chromium", "firefox", "webkit"), with Chromium's `args`; `label` (say "SwiftShader")
 * follows its name, and the engine's name where it is not Chromium. `optional` is true for a
 * page that CI's runner cannot run either (it needs a GPU): it skips under GRADWEAVER_STRICT too.
 */
export function pageTest(key, { label = null, engine = "chromium", args = [], optional = false } = {}) {
    const page = PAGES[key];
    const labels = [label, engine === "chromium" ? null : ENGINES[engine]].filter(Boolean);
    const name = labels.length > 0 ? `${page.name} (${labels.join(", ")})` : page.name;
    const file = page.file ?? `${key}.html`;
    test(name, { "timeout": (page.minutes ?? (page.describe ? 15 : 5)) * 60 * 1000 }, (context) => (page.describe
        ? runCases(context, file, args, page.describe, engine, optional)
        : checkPage(context, file, page.failure, engine)));
}
