// The browsers of the browser tests (browser*.test.js): a headless browser of an engine (Chromium:
// Playwright's, or else Microsoft Edge; Firefox and WebKit: Playwright's) launched for a test, and
// ended at its end within half a minute: closed, but WebKit on Windows, which is killed.

import { skipOrFail } from "../helpers/strict.js";

let playwright = null;
try {
    playwright = await import("playwright");
} catch {
    // Not installed: the tests that launch a browser are skipped.
}

/** The engines, by Playwright's name. */
export const ENGINES = { "chromium": "Chromium", "firefox": "Firefox", "webkit": "WebKit" };

// What Firefox is started with: its WebGPU, which it keeps behind this preference on Linux (on by
// default on Windows and macOS), so that the WebGPU pages use it wherever it finds an adapter.
// Playwright's WebKit on Linux has no WebGPU to turn on (navigator.gpu is undefined; 27.2).
const FIREFOX_PREFERENCES = { "dom.webgpu.enabled": true };

// The engines whose browser is killed at the end of its test, not closed: WebKit on Windows. Its
// network process can deadlock in its own exit: the exit ends the process's other threads first,
// and the destructors of its thread's data (WebCore's ThreadGlobalData, WTF's AtomStringTable)
// then wait for bmalloc's lock, which one of those threads may have held (WebKit's bugs 204192,
// 210955 and 222682 are of this kind). Such a process cannot be ended: it holds 250 MB until
// Windows restarts, and the browser's stdio pipes, which WebKit's processes inherit, so that
// Playwright, which waits for them to close, never returns from close(). Playwright's kill() ends
// the browser with taskkill /T /F, each helper before the browser, so that none runs its exit.
const KILLED = new Set(process.platform === "win32" ? ["webkit"] : []);

// How each browser launched to be killed ends: its server's kill().
const KILLS = new WeakMap();

// A browser of `engine` with `options` that its test kills (launchServer()), connected to.
async function killable(engine, options) {
    const server = await playwright[engine].launchServer(options);
    try {
        const browser = await playwright[engine].connect(server.wsEndpoint());
        KILLS.set(browser, () => server.kill());
        return browser;
    } catch (error) {
        await server.kill();
        throw error;
    }
}

/**
 * A headless browser of an engine with `args` (Chromium's command line): for Chromium,
 * Playwright's, or else Microsoft Edge; for Firefox and WebKit, Playwright's. Null, having skipped
 * the test (or, under GRADWEAVER_STRICT, failed it), where none starts. closeAll() ends it.
 */
export async function launch(context, args = [], engine = "chromium") {
    if (!playwright) {
        skipOrFail(context, "Playwright is not installed");
        return null;
    }
    if (engine !== "chromium") {
        const options = { "headless": true, args, ...(engine === "firefox" ? { "firefoxUserPrefs": FIREFOX_PREFERENCES } : {}) };
        try {
            return await (KILLED.has(engine) ? killable(engine, options) : playwright[engine].launch(options));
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

// How long a browser may take to end: a close that never returns (WebKit's on Windows did, before
// it was killed instead) would hold its test to the test's limit. A browser left open ends with
// the test's process (the runner's --test-force-exit; Playwright kills the browsers it started as
// the process exits).
const CLOSING = 30 * 1000;

/**
 * Ends `browser` (killed or closed, as launch() made it), waiting CLOSING for it at most, and then
 * stops `server` (anything with close()).
 */
export async function closeAll(browser, server) {
    let timer;
    const late = new Promise((resolve) => {
        timer = setTimeout(resolve, CLOSING);
    });
    try {
        await Promise.race([KILLS.has(browser) ? KILLS.get(browser)() : browser.close(), late]);
    } finally {
        clearTimeout(timer);
        server.close();
    }
}
