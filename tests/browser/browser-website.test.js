// The built website (dist/website/, which tests/website/website-build.test.js checks file by file),
// served as a static host would, in a browser of each engine (Chromium, Firefox, WebKit; each
// skipped without its browser). Run alone ("node --test tests/browser/browser-website.test.js"),
// nothing is built: it tests dist/website/ as it is, or skips.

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
// drawing moves, and a demo loads the library from its place.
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
            const library = page.waitForResponse((response) => response.url().endsWith("/lib/gradweaver.mjs"));
            await page.evaluate(() => {
                window.location.hash = "#/demos/digits";
            });
            assert.equal((await library).status(), 200, "the demo loads the library");
        } finally {
            await browser.close();
            server.close();
        }
    });
}
