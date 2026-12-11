// The built website (dist/website/, which tests/website/website-build.test.js checks file by file),
// served as a static host would, in a browser of each engine (Chromium, Firefox, WebKit; each
// skipped without its browser). Run alone ("node --test tests/browser/browser-website.test.js"),
// nothing is built: it tests dist/website/ as it is, or skips. The player of the lessons'
// animations is tested here too; what they draw, in tests/website/website-animations.test.js.

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { createWebsiteServer } from "../../src/website/index.js";
import { launch } from "./browser-pages.js";

const BUILT = join(resolve(import.meta.dirname, "..", ".."), "dist", "website");
const built = existsSync(join(BUILT, "index.html")) && existsSync(join(BUILT, "sw.js"));
const skip = built ? false : "dist/website/ is missing; run \"npm run build\"";

// The built site, served as a static host would, in each engine: its pages show, the home page's
// drawing moves, and a demo, once asked to, loads the library from its place.
for (const engine of ["chromium", "firefox", "webkit"]) {
    test(`the built site works in ${engine}`, { skip }, async (context) => {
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
            await page.goto(`http://127.0.0.1:${port}/#/`);
            await page.waitForSelector(".hero svg.art .float");
            const box = await page.locator(".hero svg.art").boundingBox();
            await page.mouse.move(box.x + box.width / 2 + 80, box.y + 60, { "steps": 6 });
            await page.waitForFunction(() => document.querySelector(".hero .float[transform]") !== null);
            for (const [hash, title] of [["#/docs/getting-started", "Getting started"], ["#/learn/what-is-machine-learning", "What machine learning is"], ["#/news", "News"]]) {
                await page.evaluate((hash) => {
                    window.location.hash = hash;
                }, hash);
                await page.waitForFunction((title) => document.querySelector("#page h1")?.textContent.trim() === title, title);
            }
            assert.deepEqual(errors, [], "no errors on the pages");
            await page.evaluate(() => {
                window.location.hash = "#/demos/digits";
            });
            // A demo asks first (browser-website-tools.test.js has the rest of it).
            const library = page.waitForResponse((response) => response.url().endsWith("/lib/gradweaver.mjs"));
            await page.click(".gate-front [data-load]");
            assert.equal((await library).status(), 200, "the demo loads the library");
        } finally {
            await browser.close();
            server.close();
        }
    });
}

// The player of a lesson's animation, as a reader uses it: the button, the bar dragged by hand and
// by the arrow keys, the end, and leaving the page while it plays.
for (const engine of ["chromium", "firefox", "webkit"]) {
    test(`a lesson's animation plays and is dragged in ${engine}`, { skip }, async (context) => {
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
            await page.goto(`http://127.0.0.1:${port}/#/learn/first-model`);
            const figure = page.locator("figure[data-animation=line]");
            const button = figure.locator(".player > button");
            const bar = figure.locator(".player > input");
            const position = async () => Number(await bar.inputValue());
            const picture = () => figure.locator("svg").innerHTML();
            const named = (label) => figure.locator(`.player > button[aria-label="${label}"]`).waitFor();
            const passes = (least) => page.waitForFunction((least) => Number(document.querySelector("figure[data-animation=line] input").value) > least, least);
            await figure.locator(".player > input:enabled").waitFor();
            await bar.scrollIntoViewIfNeeded();

            const first = await picture();
            await page.waitForTimeout(200);
            assert.equal(await position(), 0, "nothing moves before the reader starts it");
            await button.click();
            await named("Pause");
            await passes(20);
            assert.notEqual(await picture(), first, "playing changes the picture");
            await button.click();
            await named("Play");
            const paused = await position();
            await page.waitForTimeout(200);
            assert.equal(await position(), paused, "paused, the bar stands still");

            // Dragged while it plays: it pauses, and the picture follows the bar, both ways.
            await button.click();
            await named("Pause");
            const box = await bar.boundingBox();
            const to = (part) => page.mouse.move(box.x + part * box.width, box.y + box.height / 2, { "steps": 5 });
            await to(0.3);
            await page.mouse.down();
            await named("Play");
            await to(0.8);
            const [far, farPicture] = [await position(), await picture()];
            assert.ok(far > 750 && far < 850, `dragged to 80%, the bar is at ${far} of 1000`);
            await to(0.5);
            const middle = await position();
            assert.ok(middle > 450 && middle < 550, `dragged back to 50%, the bar is at ${middle} of 1000`);
            assert.notEqual(await picture(), farPicture, "the picture follows the bar");
            await page.mouse.up();
            await page.waitForTimeout(200);
            assert.equal(await position(), middle, "let go, the bar stays where it is");

            // The arrow keys go to the next of the 40 steps, 25 positions each; End to the end.
            await bar.press("ArrowRight");
            const step = await position();
            assert.ok(step > middle && step % 25 === 0, `from ${middle} to a whole step, not ${step}`);
            await bar.press("ArrowLeft");
            assert.equal(await position(), step - 25);
            await bar.press("End");
            await named("Play again");
            assert.equal(await position(), 1000);
            await button.click();
            await named("Pause");
            assert.ok(await position() < 500, "played again, it starts from the beginning");

            // Left while it plays, it stops.
            const svg = await figure.locator("svg").elementHandle();
            await page.evaluate(() => {
                window.location.hash = "#/news";
            });
            await page.waitForFunction(() => document.querySelector("#page h1")?.textContent.trim() === "News");
            const left = await svg.innerHTML();
            await page.waitForTimeout(300);
            assert.equal(await svg.innerHTML(), left, "an animation whose page was left stops");
            assert.deepEqual(errors, [], "no errors on the page");
        } finally {
            await browser.close();
            server.close();
        }
    });
}
