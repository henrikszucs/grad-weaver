// The built website's demos and tools as a reader uses them, in a browser of each engine
// (Chromium, Firefox, WebKit; each skipped without its browser): a demo asks before it loads
// anything, and frees its resource when its page is left; the digits demo reads a digit drawn on
// its pad; the speed demo times GradWeaver without fetching the other libraries from their CDN;
// the code playground runs its examples, a lesson's program, an error with its line, and Stop.
// Run alone, nothing is built: it tests dist/website/ as it is, or skips.

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { createWebsiteServer } from "../../src/website/index.js";
import { closeAll, launch } from "./browser-launch.js";

const BUILT = join(resolve(import.meta.dirname, "..", ".."), "dist", "website");
const built = existsSync(join(BUILT, "index.html")) && existsSync(join(BUILT, "sw.js"));
const skip = built ? false : "dist/website/ is missing; run \"npm run build\"";
const ENGINES = ["chromium", "firefox", "webkit"];

// Opens the built site in `engine` and gives `use` a page of it and its address.
async function onSite(context, engine, use) {
    const browser = await launch(context, [], engine);
    if (!browser) {
        return;
    }
    const server = createWebsiteServer({ "root": BUILT });
    const port = await new Promise((done) => server.listen(0, "127.0.0.1", () => done(server.address().port)));
    try {
        const page = await browser.newPage({ "viewport": { "width": 1280, "height": 800 } });
        const errors = [];
        page.on("pageerror", (error) => errors.push(error.message));
        await use(page, `http://127.0.0.1:${port}/`);
        assert.deepEqual(errors, [], "no errors on the pages");
    } finally {
        await closeAll(browser, server);
    }
}

const go = (page, hash) => page.evaluate((hash) => {
    window.location.hash = hash;
}, hash);

for (const engine of ENGINES) {
    test(`a demo asks before it loads, reads a drawn digit, and frees its resource when left, in ${engine}`, { skip }, (context) => onSite(context, engine, async (page, base) => {
        const fetched = [];
        page.on("request", (request) => fetched.push(new URL(request.url()).pathname));
        const heavy = () => fetched.filter((path) => path.endsWith("/gradweaver.mjs") || path.startsWith("/demos/"));
        const resources = () => page.evaluate(async (url) => (await import(url)).default.backend.listResources().length, `${base}lib/gradweaver.mjs`);

        await page.goto(`${base}#/demos/digits`);
        await page.waitForSelector(".gate-front [data-load]");
        await page.waitForTimeout(300);
        assert.deepEqual(heavy(), [], "nothing is fetched before the reader asks");
        await page.click(".gate-front [data-load]");
        await page.waitForFunction(() => /right on/.test(document.querySelector(".tool-body").textContent), null, { "timeout": 60000 });
        assert.ok(heavy().some((path) => path.startsWith("/demos/models/")), "the demo loads its network once asked to");
        assert.equal(await resources(), 1, "the demo runs on a resource");

        // A digit drawn on the pad is read: a stroke down its middle, and the network's chances.
        await page.locator(".demo-pad").scrollIntoViewIfNeeded();
        const pad = await page.locator(".demo-pad").boundingBox();
        await page.mouse.move(pad.x + pad.width / 2, pad.y + pad.height * 0.2);
        await page.mouse.down();
        await page.mouse.move(pad.x + pad.width / 2, pad.y + pad.height * 0.8, { "steps": 8 });
        await page.mouse.up();
        await page.waitForFunction(() => document.querySelector("[data-bars] li.best") !== null, null, { "timeout": 10000 });

        await go(page, "#/docs/getting-started");
        await page.waitForFunction(async (url) => (await import(url)).default.backend.listResources().length === 0, `${base}lib/gradweaver.mjs`, { "timeout": 10000 });

        // Left before loading: nothing is loaded.
        await go(page, "#/demos/diffusion");
        await page.waitForSelector(".gate-front [data-load]");
        const before = heavy().length;
        await go(page, "#/demos");
        await page.waitForSelector(".gate", { "state": "detached" });
        await page.waitForTimeout(300);
        assert.equal(heavy().length, before, "a page left before loading loads nothing");
    }));
}

for (const engine of ENGINES) {
    test(`the line demo and the network builder train as one watches in ${engine}`, { skip }, (context) => onSite(context, engine, async (page, base) => {
        const text = (key) => page.textContent(`[data-${key}]`);
        const noted = (words) => page.waitForFunction((words) => document.querySelector("[data-note]")?.textContent.includes(words), words, { "timeout": 60000 });
        const epochs = (count) => page.waitForFunction((count) => Number(document.querySelector("[data-numbers] b")?.textContent) >= count, count, { "timeout": 60000 });

        // The line arrives at the best one; a click adds a point, and another takes it away.
        await page.goto(`${base}#/demos/line`);
        await page.click(".gate-front [data-load]");
        await noted("starts anywhere");
        const dots = page.locator(".live-plot .dot");
        const count = await dots.count();
        await page.locator(".live-plot").click({ "position": { "x": 40, "y": 40 } });
        assert.equal(await dots.count(), count + 1);
        await page.locator(".live-plot").click({ "position": { "x": 40, "y": 40 } });
        assert.equal(await dots.count(), count);
        await page.click("[data-play]");
        await noted("has arrived");

        // The builder: a network of the reader's own layers learns the circle.
        await go(page, "#/demos/network");
        await page.click(".gate-front [data-load]");
        await noted("random");
        assert.equal(await page.locator(".net-node:not(.net-input)").count(), 6, "4 neurons and 2");
        await page.click("[data-more=\"1\"]");
        await page.waitForFunction(() => document.querySelectorAll(".net-node:not(.net-input)").length === 7);
        assert.equal(await page.locator(".net-edges > path").count(), 2 * 4 + 4 * 3 + 3);
        await page.selectOption("[data-optimizer]", "adam", { "force": true });
        await page.selectOption("[data-speed]", "0");
        await page.click("[data-play]");
        await epochs(150);
        await page.click("[data-play]");
        assert.ok(Number(/Right on (\d+) %/.exec(await text("numbers"))[1]) >= 90, await text("numbers"));
        await page.hover("[data-node=\"1:0\"]");
        assert.match(await text("note"), /^Neuron 1 of layer 1\. Its weights: x: /);
        await page.hover(".net-map");
        assert.match(await text("note"), /the network says (blue|orange)/);
    }));
}

for (const engine of ENGINES) {
    test(`the code playground runs programs in ${engine}`, { skip }, (context) => onSite(context, engine, async (page, base) => {
        const status = () => page.textContent("[data-status]");
        const output = () => page.textContent("[data-output]");
        const ended = () => page.waitForFunction(() => /Done in|Stopped/.test(document.querySelector("[data-status]").textContent), null, { "timeout": 120000 });
        const run = async (code) => {
            await page.fill("[data-code]", code);
            await page.click("[data-run]");
            await ended();
        };

        // A lesson's program run in its place prints what stood there, and says that it is done.
        await page.goto(`${base}#/learn/first-model`);
        const own = () => page.locator(".run-bar + .code-block.output code").first().textContent();
        const printed = await own();
        await page.locator(".run-bar button").first().click();
        await page.waitForFunction(() => /Done in|Stopped/.test(document.querySelector(".run-bar span[aria-live]").textContent), null, { "timeout": 120000 });
        assert.equal((await own()).trim(), printed.trim(), "the output in the lesson");

        // The program, opened from its page, prints what the lesson shows.
        const link = page.locator(".code-block .playground").first();
        const shown = await link.evaluate((element) => {
            let next = element.closest(".code-block").nextElementSibling;
            while (next !== null && !next.matches(".code-block.output")) {
                next = next.nextElementSibling;
            }
            return next.textContent;
        });
        await link.click();
        await page.waitForSelector("[data-code]");
        await page.click("[data-run]");
        await ended();
        assert.match(await status(), /Done in/);
        assert.equal((await output()).trim(), shown.trim(), "the lesson's output");

        // The examples run to their end.
        const examples = await page.locator("[data-example] option[value]:not([value=''])").count();
        for (let index = 0; index < examples; index++) {
            await page.selectOption("[data-example]", String(index));
            await page.click("[data-run]");
            await ended();
            assert.match(await status(), /Done in/, `example ${index}: ${await output()}`);
        }

        // An error says its line; Node's modules are refused; Stop ends a program that never does.
        await run("import gw from \"gradweaver\";\nconsole.log(gw.version);\nnull.y;\n");
        assert.match(await output(), /^\d+\.\d+\.\d+\n.*\(line 3\)/s);
        await run("import { readFile } from \"node:fs/promises\";\n");
        assert.match(await output(), /only Node\.js has/);
        await page.fill("[data-code]", "console.log(\"started\");\nwhile (true) {}\n");
        await page.click("[data-run]");
        await page.waitForFunction(() => /started/.test(document.querySelector("[data-output]").textContent));
        await page.click("[data-stop]");
        assert.equal(await status(), "Stopped.");
    }));
}

for (const engine of ENGINES) {
    test(`the speed demo times GradWeaver alone without the CDN, and frees what it made, in ${engine}`, { skip }, (context) => onSite(context, engine, async (page, base) => {
        const outside = [];
        page.on("request", (request) => {
            if (/^https?:/.test(request.url()) && !request.url().startsWith(base)) {
                outside.push(request.url());
            }
        });
        await page.goto(`${base}#/demos/speed`);
        await page.click(".gate-front [data-load]");
        await page.waitForSelector("[data-run]:not([disabled])", { "timeout": 60000 });
        await page.$$eval("[data-choice]", (boxes) => boxes.forEach((box) => {
            box.checked = box.dataset.choice === "gradweaver:wasm";
        }));
        await page.selectOption("[data-model]", "mnist");
        await page.selectOption("[data-batch]", "16");
        await page.click("[data-run]");
        await page.waitForFunction(() => /^(Done|Stopped|The run)/.test(document.querySelector("[data-status]").textContent), null, { "timeout": 120000 });
        assert.match(await page.textContent("[data-status]"), /^Done/);

        // Library, backend, training ms and samples/s, evaluation ms and samples/s, difference.
        const cells = await page.$$eval(".speed-table tbody td", (tds) => tds.map((td) => td.textContent.trim()));
        assert.deepEqual(cells.slice(0, 2), ["GradWeaver", "WebAssembly, float32 sums"]);
        cells.slice(2, 6).forEach((cell) => assert.match(cell, /^[\d,.]+$/));
        assert.ok(Number(cells[6]) < 1e-5, `scores as the reference's: ${cells[6]}`);
        assert.equal(await page.locator(".speed-chart").count(), 2, "a chart for training and one for evaluation");
        assert.deepEqual(outside, [], "nothing is fetched from outside the site");

        await go(page, "#/demos");
        await page.waitForFunction(async (url) => (await import(url)).default.backend.listResources().length === 0, `${base}lib/gradweaver.mjs`, { "timeout": 10000 });
    }));
}
