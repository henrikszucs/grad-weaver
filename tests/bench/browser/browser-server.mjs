// What the browser benchmarks share in Node (browser.mjs, browser-profile.mjs, browser-inference.mjs):
// the samples of a benchmark as one file for a page, a server of the repository that also serves
// them, and a browser. The page reads the samples with browser-samples.mjs.

import { readFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { chromium, firefox, webkit } from "playwright";

const ROOT = path.resolve(import.meta.dirname, "../../..");
const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".html": "text/html", ".json": "application/json", ".wasm": "application/wasm", ".map": "application/json" };

// Test samples a page measures a model on (train.mjs: 2,000), which "webgl" predicts in one
// batch: its tensors hold at most 2^24 values, fewer than mnist-cnn's first convolution makes of
// 2,000 images.
export const TEST_SAMPLES = 256;

/**
 * A benchmark's samples as one binary file for the page: a 4-byte header length, the header
 * (JSON: shape, outputs, kind, counts, sizes and arrays), zeros up to a multiple of 4 bytes, then
 * `count` training samples' x and y, and the test samples' x and y.
 */
export function payloadOf(samples, count) {
    const train = samples.train(count);
    const test = samples.test.slice(0, TEST_SAMPLES);
    const kindOf = (array) => (array instanceof Int32Array ? "int32" : "float32");
    const header = {
        "shape": samples.shape, "outputs": samples.outputs, "kind": samples.kind,
        "trainCount": train.length, "testCount": test.length,
        "xSize": train[0].x.length, "ySize": train[0].y.length, "x": kindOf(train[0].x), "y": kindOf(train[0].y)
    };
    const text = new TextEncoder().encode(JSON.stringify(header));
    const start = 4 + Math.ceil(text.length / 4) * 4;
    const parts = [train.map((sample) => sample.x), train.map((sample) => sample.y), test.map((sample) => sample.x), test.map((sample) => sample.y)];
    const bytes = new Uint8Array(start + parts.flat().reduce((sum, array) => sum + array.length * 4, 0));
    new DataView(bytes.buffer).setUint32(0, text.length, true);
    bytes.set(text, 4);
    let offset = start;
    for (const array of parts.flat()) {
        const typed = array instanceof Int32Array ? array : Float32Array.from(array);
        bytes.set(new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength), offset);
        offset += typed.byteLength;
    }
    return bytes;
}

// Serves the repository, the benchmarks' samples (/bench-samples/<name>, from `payloads`) and,
// for the datasets' module, which reads files with Node, a stand-in: the page loads no dataset.
export async function serve(payloads) {
    const server = http.createServer(async (request, response) => {
        const pathname = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
        // Cross-origin isolation, which threads (SharedArrayBuffer) need.
        const headers = { "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" };
        if (pathname.startsWith("/bench-samples/")) {
            response.writeHead(200, { ...headers, "content-type": "application/octet-stream" }).end(payloads.get(pathname.slice(15)));
            return;
        }
        if (pathname === "/datasets/index.mjs") {
            response.writeHead(200, { ...headers, "content-type": "text/javascript" }).end("export async function load() {\n    throw new Error(\"The page loads no dataset.\");\n}\n");
            return;
        }
        const file = path.resolve(ROOT, `.${pathname}`);
        try {
            const body = await readFile(file);
            response.writeHead(200, { ...headers, "content-type": TYPES[path.extname(file)] ?? "application/octet-stream" }).end(body);
        } catch {
            response.writeHead(404).end();
        }
    });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    return { "url": `http://localhost:${server.address().port}`, "close": () => server.close() };
}

// A headless browser: Playwright's Chromium, or else Microsoft Edge.
export async function launch(args) {
    for (const channel of ["chromium", "msedge"]) {
        try {
            return await chromium.launch({ "headless": true, channel, args });
        } catch {
            // The next one.
        }
    }
    throw new Error("No browser starts: install Chromium with \"npx playwright install chromium\".");
}

// A browser of an engine ("chromium": Playwright's, or else Microsoft Edge; "firefox", "webkit":
// Playwright's), headless unless `headed` (Firefox gives WebGPU an adapter on Windows only with a
// window). Null where it does not start.
export async function launchEngine(engine, { headed = false, args = [] } = {}) {
    if (engine === "chromium") {
        return headed ? chromium.launch({ "headless": false, args }).catch(() => chromium.launch({ "headless": false, "channel": "msedge", args })).catch(() => null) : launch(args).catch(() => null);
    }
    // Firefox keeps its WebGPU behind this preference on Linux.
    const extra = engine === "firefox" ? { "firefoxUserPrefs": { "dom.webgpu.enabled": true } } : {};
    return ({ firefox, webkit })[engine].launch({ "headless": !headed, ...extra }).catch(() => null);
}
