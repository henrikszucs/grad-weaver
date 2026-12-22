// The lessons' animations (docs/website/js/animations/): every one is shown by a lesson, every frame
// of it can be drawn, and what they show are the numbers of their lessons. Their player, which needs
// a page, is tested in tests/browser/browser-website.test.js.

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join, resolve, sep } from "node:path";
import { test } from "node:test";
import { ANIMATIONS } from "../../docs/website/js/animations/index.js";

const LESSONS = join(resolve(import.meta.dirname, "..", ".."), "docs", "website", "pages", "learn");
const pages = new Map(readdirSync(LESSONS, { "recursive": true }).filter((file) => file.endsWith(".html")).map((file) => [file.split(sep).join("/"), readFileSync(join(LESSONS, file), "utf8")]));
const load = async (name) => (await ANIMATIONS[name]()).default;

test("every animation has its figure in a lesson, described and empty until it is drawn", () => {
    const shown = [];
    for (const [file, html] of pages) {
        for (const [, name, figure] of html.matchAll(/<figure class="figure" data-animation="([^"]+)">([\s\S]*?)<\/figure>/g)) {
            shown.push(name);
            assert.match(figure, /<svg viewBox="0 0 \d+ \d+" role="img" aria-label="[^"]+"><\/svg>\s*<figcaption>/, `${file}: ${name}`);
        }
    }
    assert.deepEqual(shown.sort(), Object.keys(ANIMATIONS).sort());
});

for (const name of Object.keys(ANIMATIONS)) {
    test(`the animation "${name}" can be drawn at every position, whatever was shown before`, async () => {
        const { seconds, steps, frame } = await load(name);
        assert.ok(seconds >= 5 && seconds <= 30 && Number.isInteger(steps) && steps > 1);
        const positions = Array.from({ "length": 1001 }, (_, index) => index / 1000);
        const forwards = positions.map((t) => frame(t));
        for (const { picture, text } of forwards) {
            assert.doesNotMatch(picture + text, /NaN|undefined|Infinity|null/);
            assert.match(text, /^[A-Z].*\.$/);
            // Elements and their ends match: what is not closed at once is closed later.
            const open = [];
            for (const [, end, tag, closed] of picture.matchAll(/<(\/?)([a-zA-Z]+)[^>]*?(\/?)>/g)) {
                if (end) {
                    assert.equal(open.pop(), tag);
                } else if (!closed) {
                    open.push(tag);
                }
            }
            assert.deepEqual(open, []);
        }
        positions.toReversed().forEach((t, index) => assert.deepEqual(frame(t), forwards[1000 - index]));
        assert.notEqual(forwards[0].picture, forwards[1000].picture);
    });
}

test("the animations show their lessons' numbers", async () => {
    const at = async (name, t) => {
        const { picture, text } = (await load(name)).frame(t);
        return `${[...picture.matchAll(/>([^<>]+)<\/text>/g)].map((match) => match[1]).join(" | ")} | ${text}`;
    };
    // The outputs of the programs, printed in the lessons, to their digits.
    assert.ok(pages.get("learning.html").includes("step 10: loss 0.0770") && pages.get("learning.html").includes("at w = 0, b = 0: loss 5.6763"));
    assert.match(await at("descent", 0), /loss 5\.676 .*loss 5\.676 .*loss 5\.676/);
    assert.match(await at("descent", 10 / 30), /loss 0\.077 /);
    assert.ok(pages.get("attention.html").includes("token 2: scores 0.000 4.243 2.121, weights 0.013 0.882 0.106, answer 0.118 0.987"));
    const last = await at("attention", 1);
    ["0.000", "4.243", "2.121", "0.013", "0.882", "0.106", "[0.118, 0.987]"].forEach((shown) => assert.ok(last.includes(shown), shown));
    assert.ok(pages.get("classification.html").includes("0.659, 0.242 and 0.099"));
    const scores = await at("softmax", 0.6);
    ["2.0", "0.659", "0.242", "0.099"].forEach((shown) => assert.ok(scores.includes(shown), shown));
    assert.match(await at("convolution", 1), /−4 \| 10 \| −4 \| −4 \| 10 \| −4 \| −7 \| 11 \| −4/);
    assert.ok(pages.get("diffusion.html").includes("0.722 at step 250, 0.279 at step 500"));
    assert.match(await at("noise", 250 / 999), /Step 250: 0\.722 of the picture/);
    assert.match(await at("noise", 500 / 999), /Step 500: 0\.279 of the picture/);
    assert.ok(pages.get("cleaning-data.html").includes("clean rows: 1, 3, 5, 7"));
    assert.match(await at("cleaning", 1), /4 of 8 rows are left/);
    assert.ok(pages.get("exploring-data.html").includes("average 274, middle 207.5"));
    assert.match(await at("average", 1), /The average is 274, .* stays at 207\.5\./);
    assert.ok(pages.get("network-from-scratch.html").includes("1 and 0: 1.00 (should be 1)"));
    assert.match(await at("scratch", 1), /1 and 0: 1\.00, should be 1 .*After round 1000: all four/);
    assert.match(pages.get("validation.html"), /  1   0\.000            0\.144\n  3   0\.050            0\.106/);
    assert.match(await at("neighbours", 0), /seen points 0\.000, on new points 0\.144/);
    assert.match(await at("neighbours", 2 / 47), /seen points 0\.050, on new points 0\.106/);
    assert.ok(pages.get("reviews/words.html").includes("2 3 4 5 0 0"));
    assert.match(await at("tokens", 1), /the \| 2 \| music \| 3 \| was \| 4 \| weak \| 5/);
});
