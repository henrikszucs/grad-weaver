// The "webgpu" backend in a browser, driven by Playwright: the cases of webgpu-cases.js (and a
// check of the built bundle) run in Chromium, from this repository served over HTTP (WebGPU needs
// a secure context, which localhost is). Each case becomes a subtest. Two configurations:
// - GPU:         Chromium's new headless mode, which uses the machine's GPU. Skipped without one.
// - SwiftShader: Chromium's software GPU. It needs no GPU, so it also runs on CI, and it has no
//                "shader-f16", so it also covers the path that stores everything in 32 bits.
// And the CPU backends, "js" and "wasm", on one thread and several in a page (browser/threads.js),
// which needs the page to be cross-origin isolated: the server sends the two headers that make it so;
// and a page that trains on a resource of a Web Worker, another instance (browser/remote.js).
// Needs Playwright's Chromium (npx playwright install chromium); skipped without it.

import { readFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { test } from "node:test";

const ROOT = path.resolve(import.meta.dirname, "..");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".map": "application/json" };

let chromium = null;
try {
    ({ chromium } = await import("playwright"));
} catch {
    // Not installed: the tests below are skipped.
}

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

const CONFIGURATIONS = [
    ["GPU", { "channel": "chromium" }],
    ["SwiftShader", { "channel": "chromium", "args": ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader", "--use-webgpu-adapter=swiftshader"] }]
];

for (const [label, options] of CONFIGURATIONS) {
    test(`the WebGPU cases in Chromium (${label})`, { "timeout": 15 * 60 * 1000 }, async (context) => {
        if (!chromium) {
            context.skip("Playwright is not installed");
            return;
        }
        let browser;
        try {
            browser = await chromium.launch({ "headless": true, ...options });
        } catch (error) {
            context.skip(`Chromium does not start; install it with "npx playwright install chromium" (${error.message.split("\n")[0]})`);
            return;
        }
        const server = await serve();
        try {
            const page = await browser.newPage();
            await page.goto(`${server.url}/tests/browser/webgpu.html`);
            await page.waitForFunction(() => window.outcome !== undefined);
            const outcome = await page.evaluate(() => window.outcome);
            if (outcome.error) {
                throw new Error(outcome.error);
            }
            if (outcome.skipped) {
                context.skip(outcome.skipped);
                return;
            }
            context.diagnostic(`adapter: ${outcome.adapter || "unknown"}; float16 stored in 16 bits: ${outcome.f16}`);
            for (const result of outcome.results) {
                await context.test(result.name, { "skip": result.skipped ?? false }, () => {
                    if (!result.ok) {
                        throw new Error(result.error);
                    }
                });
            }
        } finally {
            await browser.close();
            server.close();
        }
    });
}

// Opens a page of tests/browser/ in Chromium and reads its window.outcome: { ok, losses },
// { skipped } or { error }. Skips the test without Chromium or the page's needs; fails it with
// `failure` where the page's results disagree.
async function checkPage(context, file, failure) {
    if (!chromium) {
        context.skip("Playwright is not installed");
        return;
    }
    let browser;
    try {
        browser = await chromium.launch({ "headless": true, "channel": "chromium" });
    } catch (error) {
        context.skip(`Chromium does not start; install it with "npx playwright install chromium" (${error.message.split("\n")[0]})`);
        return;
    }
    const server = await serve();
    try {
        const page = await browser.newPage();
        await page.goto(`${server.url}/tests/browser/${file}`);
        const outcome = await page.evaluate(() => window.outcome);
        if (outcome.error) {
            throw new Error(outcome.error);
        }
        if (outcome.skipped) {
            context.skip(outcome.skipped);
            return;
        }
        context.diagnostic(`training losses: ${Object.entries(outcome.losses).map(([name, losses]) => `${name}: ${losses.join(", ")}`).join("; ")}`);
        if (!outcome.ok) {
            throw new Error(failure);
        }
    } finally {
        await browser.close();
        server.close();
    }
}

test("the CPU backends, \"js\" and \"wasm\", on one thread and several in Chromium train alike", { "timeout": 5 * 60 * 1000 }, (context) => checkPage(context, "threads.html", "The backends or numbers of threads trained differently."));

test("a page trains on a resource that a Web Worker offers, as on its own, in Chromium", { "timeout": 5 * 60 * 1000 }, (context) => checkPage(context, "remote.html", "The worker's resource trained differently from the page's."));
