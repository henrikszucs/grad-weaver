// The website's demos (docs/website/js/demos/): the copy of the library they load (lib/, which
// the build writes), the data they ship (demos/data/, src/website/demos/data.js) and the weights
// (demos/models/, src/website/demos/train.js), which must still load into the library as it is
// now and still be right.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { gunzipSync } from "node:zlib";
import gw from "../../src/index.js";
import { DATASETS, filesOf } from "../../docs/website/js/demos/data.js";
import { noised, normalFrom, randomFrom } from "../../docs/website/js/demos/diffusion.js";
import { classifiedImages, PIXELS, SIZE } from "../../docs/website/js/demos/networks.js";
import { CPU } from "../helpers/helpers.js";
import { skipOrFail } from "../helpers/strict.js";

const ROOT = resolve(import.meta.dirname, "..", "..");
const SITE = join(ROOT, "docs", "website");

// How often each shipped classifier must be right on the shipped test images.
const ACCURACY = { "mnist": 0.97, "fashion-mnist": 0.88 };

// An IDX file of bytes, as the page reads it: { shape, values }.
function idx(path) {
    const bytes = gunzipSync(readFileSync(join(SITE, path)));
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = view.getUint32(0);
    assert.equal(magic >>> 8, 0x08, `${path} is an IDX file of bytes`);
    const shape = Array.from({ "length": magic & 0xff }, (_, i) => view.getUint32(4 + 4 * i));
    return { shape, "values": bytes.subarray(4 + 4 * shape.length) };
}

function partOf(name, part) {
    const [images, labels] = filesOf(name, part).map(idx);
    assert.deepEqual(images.shape, [labels.shape[0], SIZE, SIZE], `${name} ${part}`);
    assert.equal(images.values.length, labels.shape[0] * PIXELS);
    assert.ok(labels.values.every((label) => label < DATASETS[name].classes.length));
    return { "images": images.values, "labels": labels.values, "count": labels.shape[0] };
}

async function loaded(name, resource) {
    return gw.model.import(new Uint8Array(readFileSync(join(SITE, "demos", "models", `${name}.gw`))), { "resources": [resource] });
}

test("the website's copy of the library is the browser bundle, dist/gradweaver.browser.mjs, without its source map", (t) => {
    const bundle = join(ROOT, "dist", "gradweaver.browser.mjs");
    if (!existsSync(bundle)) {
        skipOrFail(t, "dist/ is not built");
        return;
    }
    const copy = readFileSync(join(SITE, "lib", "gradweaver.mjs"), "utf8");
    assert.equal(copy, readFileSync(bundle, "utf8").replace(/\n\/\/# sourceMappingURL=\S+\s*$/, "\n"));
    assert.doesNotMatch(copy, /sourceMappingURL/);
});

test("the demos' data: each part of each dataset, images and labels of the same count", () => {
    for (const name of Object.keys(DATASETS)) {
        for (const part of ["train", "test"]) {
            assert.ok(partOf(name, part).count >= 1000, `${name} ${part}`);
        }
    }
});

test("the shipped classifiers load, and are right on the shipped test images", async () => {
    const resource = await gw.backend.addResource({ "backend": CPU.name });
    try {
        for (const name of Object.keys(ACCURACY)) {
            const model = await loaded(name, resource);
            try {
                const part = partOf(name, "test");
                const { metrics } = await model.evaluate(classifiedImages(gw, part, part.count));
                assert.ok(metrics[0] >= ACCURACY[name], `${name}: right on ${metrics[0]}`);
            } finally {
                await model.dispose();
            }
        }
    } finally {
        await gw.backend.removeResource(resource);
    }
});

test("the shipped diffusion network loads, and sees the noise in noised test images", async () => {
    const resource = await gw.backend.addResource({ "backend": CPU.name });
    const model = await loaded("diffusion", resource);
    try {
        const part = partOf("fashion-mnist", "test");
        const uniform = randomFrom(7);
        const normal = normalFrom(uniform);
        const count = 64;
        const [images, steps, kinds, noises] = [new Float32Array(count * PIXELS), new Float32Array(count), new Float32Array(count), new Float32Array(count * PIXELS)];
        for (let i = 0; i < count; i++) {
            const { image, step, kind, noise } = noised(part.images.subarray(i * PIXELS, (i + 1) * PIXELS), part.labels[i], uniform, normal);
            images.set(image, i * PIXELS);
            [steps[i], kinds[i]] = [step, kind];
            noises.set(noise, i * PIXELS);
        }
        const input = new gw.data.Tensor(images, [count, SIZE, SIZE, 1]);
        const step = new gw.data.Tensor(steps, [count, 1]);
        const kind = new gw.data.Tensor(kinds, [count, 1]);
        const [output] = await model.predict([input, step, kind]);
        const guessed = await output.data();
        [input, step, kind, output].forEach((tensor) => tensor.dispose());
        // The noise has a variance of 1: a network that did not see it would be off by about that.
        const error = guessed.reduce((sum, value, i) => sum + (value - noises[i]) ** 2, 0) / guessed.length;
        assert.ok(error < 0.15, `mean squared error ${error}`);
    } finally {
        await model.dispose();
        await gw.backend.removeResource(resource);
    }
});
