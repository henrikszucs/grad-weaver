// What the browser tests share (browser*.test.js): a server of the repository on localhost, a
// headless browser (Playwright's Chromium, or else Microsoft Edge), and opening a page of
// tests/browser/ that runs cases or checks something. Each test file opens its own browser, so
// that the test runner runs them side by side.

import { readFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";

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

// A headless browser with `args`: Playwright's Chromium, or else Microsoft Edge; or null, having
// skipped the test, where neither starts.
export async function launch(context, args = []) {
    if (!chromium) {
        context.skip("Playwright is not installed");
        return null;
    }
    const failures = [];
    for (const channel of ["chromium", "msedge"]) {
        try {
            const browser = await chromium.launch({ "headless": true, channel, args });
            if (channel !== "chromium") {
                context.diagnostic(`Playwright's Chromium does not start here; this runs in ${channel}`);
            }
            return browser;
        } catch (error) {
            failures.push(`${channel}: ${error.message.split("\n")[0]}`);
        }
    }
    context.skip(`No browser starts; install Chromium with "npx playwright install chromium" (${failures.join("; ")})`);
    return null;
}

/**
 * Opens a page of tests/browser/ that runs cases and reads its window.outcome: { results, ... },
 * { skipped } or { error }. Each result becomes a subtest; `describe(outcome)` says what ran them.
 */
export async function runCases(context, file, args, describe) {
    const browser = await launch(context, args);
    if (!browser) {
        return;
    }
    const server = await serve();
    try {
        const page = await browser.newPage();
        await page.goto(`${server.url}/tests/browser/${file}`);
        await page.waitForFunction(() => window.outcome !== undefined);
        const outcome = await page.evaluate(() => window.outcome);
        if (outcome.error) {
            throw new Error(outcome.error);
        }
        if (outcome.skipped) {
            context.skip(outcome.skipped);
            return;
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
        await browser.close();
        server.close();
    }
}

// Opens a page of tests/browser/ and reads its window.outcome: { ok, losses }, { skipped } or
// { error }. Skips the test without a browser or the page's needs; fails it with `failure` where
// the page's results disagree.
export async function checkPage(context, file, failure) {
    const browser = await launch(context);
    if (!browser) {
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
