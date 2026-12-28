// Runs against the built bundles in dist/, which is what users get: the ES module, the CommonJS
// bundle, and the ES module for browsers, without the desktop backends. The other tests import
// the sources, so they cannot see what the build changes (it shortens names, for one).
// "npm test" builds first, so the bundles are current. Run on its own without a build
// ("node --test tests/package/dist.test.js"), it tests the bundles that are in dist/, which the
// repository holds too; it is skipped only if they are missing.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { test } from "node:test";

const esmUrl = new URL("../../dist/gradweaver.mjs", import.meta.url);
const cjsUrl = new URL("../../dist/gradweaver.cjs", import.meta.url);
const browserUrl = new URL("../../dist/gradweaver.browser.mjs", import.meta.url);
const built = existsSync(esmUrl) && existsSync(cjsUrl) && existsSync(browserUrl);
const skip = built ? false : "dist/ is missing; run \"npm run build\"";

// Trains y = 2x + 1 and returns what the bundle reports about itself.
async function exercise(gw) {
    const input = new gw.layers.Input({ "shape": [1] });
    const line = new gw.layers.Dense({ "units": 1 }).connect(input);
    const loss = new gw.losses.MeanSquaredError();
    const metric = new gw.metrics.PSNR();
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [line],
        "losses": [loss],
        "metrics": [metric],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 })
    });
    const dataset = new gw.data.Dataset(async (x) => ({
        "x": new gw.data.Tensor([x], [1]),
        "y": new gw.data.Tensor([2 * x + 1], [1])
    }), { "batch": 8, "shuffle": true });
    dataset.add(...Array.from({ "length": 32 }, (_, index) => index / 16 - 1));

    const history = await model.fit(dataset, { "epochs": 60 });
    const probe = new gw.data.Tensor([1], [1, 1]);
    const prediction = await model.predict(probe);
    const [value] = await prediction.data();
    prediction.dispose();

    // Saved and loaded through the bundle: the optimizer is found again by its type name,
    // which the build must not shorten.
    const chunks = [];
    await model.export((chunk) => {
        chunks.push(chunk);
    }, { "optimizer": true });
    const loaded = await gw.model.import((async function* source() {
        yield* chunks;
    })());
    const reloaded = await loaded.predict(probe);
    const [loadedValue] = await reloaded.data();
    reloaded.dispose();
    const resumed = await loaded.fit(dataset, { "epochs": 1 });
    probe.dispose();
    await model.dispose();
    await loaded.dispose();

    return {
        "finalLoss": history.at(-1).losses.train[0],
        value,
        loadedValue,
        "resumedLoss": resumed[0].losses.train[0],
        "names": [input.name, line.name, loss.name, metric.name],
        "classNames": [
            new gw.losses.SoftmaxCrossEntropy().name,
            new gw.losses.BinaryCrossEntropy().name,
            new gw.metrics.CategoricalAccuracy().name,
            new gw.metrics.BinaryAccuracy().name,
            new gw.metrics.MeanAbsoluteError().name,
            new gw.layers.Conv2D({ "filters": 1, "kernelSize": 1 }).name,
            new gw.layers.MaxPooling2D().name,
            new gw.layers.AveragePooling2D().name,
            new gw.layers.GlobalAveragePooling2D().name,
            new gw.layers.GlobalMaxPooling2D().name,
            new gw.layers.Dropout({ "rate": 0.5 }).name,
            new gw.layers.BatchNormalization().name,
            new gw.layers.LayerNormalization().name,
            new gw.layers.Embedding({ "inputDim": 2, "outputDim": 2 }).name,
            new gw.layers.Concatenate().name,
            new gw.layers.Add().name,
            new gw.layers.PositionEmbedding().name,
            new gw.layers.MultiHeadAttention({ "heads": 1, "keyDim": 1 }).name,
            new gw.layers.PaddingMask().name,
            new gw.losses.SparseSoftmaxCrossEntropy().name,
            new gw.metrics.SparseCategoricalAccuracy().name,
            new gw.metrics.TopKCategoricalAccuracy().name,
            new gw.metrics.SparseTopKCategoricalAccuracy().name,
            new gw.metrics.Precision().name,
            new gw.metrics.Recall().name,
            new gw.metrics.F1().name,
            new gw.metrics.MeanIoU().name,
            new gw.metrics.AUC().name,
            new gw.layers.Conv1D({ "filters": 1, "kernelSize": 1 }).name,
            new gw.layers.Conv1DTranspose({ "filters": 1, "kernelSize": 1 }).name,
            new gw.layers.Conv2DTranspose({ "filters": 1, "kernelSize": 1 }).name,
            new gw.layers.DepthwiseConv1D({ "kernelSize": 1 }).name,
            new gw.layers.DepthwiseConv2D({ "kernelSize": 1 }).name,
            new gw.layers.SeparableConv1D({ "filters": 1, "kernelSize": 1 }).name,
            new gw.layers.SeparableConv2D({ "filters": 1, "kernelSize": 1 }).name,
            new gw.layers.Conv3D({ "filters": 1, "kernelSize": 1 }).name,
            new gw.layers.Conv3DTranspose({ "filters": 1, "kernelSize": 1 }).name,
            new gw.layers.MaxPooling1D().name,
            new gw.layers.MaxPooling3D().name,
            new gw.layers.AveragePooling1D().name,
            new gw.layers.AveragePooling3D().name,
            new gw.layers.GlobalMaxPooling1D().name,
            new gw.layers.GlobalMaxPooling3D().name,
            new gw.layers.GlobalAveragePooling1D().name,
            new gw.layers.GlobalAveragePooling3D().name
        ],
        "errorName": new gw.errors.ResourceLostError("gpu0").name,
        "dtypeName": new gw.dtypes.Float({ "exponentBits": 3, "mantissaBits": 2 }).name
    };
}

function check(result) {
    assert.ok(result.finalLoss < 1e-3, `loss ${result.finalLoss}`);
    assert.ok(Math.abs(result.value - 3) < 0.05, `prediction ${result.value}`);
    assert.equal(result.loadedValue, result.value);
    assert.ok(result.resumedLoss < 1e-3, `loss after loading ${result.resumedLoss}`);
    // Default names come from the type, not from the (shortened) class names.
    assert.match(result.names[0], /^input_\d+$/);
    assert.match(result.names[1], /^dense_\d+$/);
    assert.match(result.names[2], /^meanSquaredError_\d+$/);
    assert.match(result.names[3], /^psnr_\d+$/);
    const typeNames = ["softmaxCrossEntropy", "binaryCrossEntropy", "categoricalAccuracy", "binaryAccuracy", "meanAbsoluteError",
        "conv2d", "maxPooling2d", "averagePooling2d", "globalAveragePooling2d", "globalMaxPooling2d",
        "dropout", "batchNormalization", "layerNormalization", "embedding", "concatenate",
        "add", "positionEmbedding", "multiHeadAttention", "paddingMask", "sparseSoftmaxCrossEntropy", "sparseCategoricalAccuracy",
        "topKCategoricalAccuracy", "sparseTopKCategoricalAccuracy", "precision", "recall", "f1", "meanIoU", "auc",
        "conv1d", "conv1dTranspose", "conv2dTranspose", "depthwiseConv1d", "depthwiseConv2d", "separableConv1d", "separableConv2d",
        "conv3d", "conv3dTranspose", "maxPooling1d", "maxPooling3d", "averagePooling1d", "averagePooling3d", "globalMaxPooling1d",
        "globalMaxPooling3d", "globalAveragePooling1d", "globalAveragePooling3d"];
    typeNames.forEach((name, index) => assert.match(result.classNames[index], new RegExp(`^${name}_\\d+$`)));
    assert.equal(result.errorName, "ResourceLostError");
    assert.equal(result.dtypeName, "float6_e3m2");
}

test("the ES module bundle trains a model", { skip }, async () => {
    const { "default": gw } = await import(esmUrl);
    check(await exercise(gw));
});

test("the CommonJS bundle trains a model", { skip }, async () => {
    const gw = createRequire(import.meta.url)(cjsUrl.pathname.replace(/^\/([A-Za-z]:)/, "$1"));
    check(await exercise(gw));
});

test("the browser bundle trains a model", { skip }, async () => {
    const { "default": gw } = await import(browserUrl);
    check(await exercise(gw));
});

// The browser bundle holds the desktop backends' stand-ins (src/backend/desktop-stand-ins.js) in
// place of src/backend/desktop.js: its map names none of their files, or their FFI's.
test("the browser bundle holds nothing of the desktop backends, which the full one holds", { skip }, () => {
    const desktop = /src\/backend\/(cuda|vulkan)\/|src\/backend\/(gpu\/ffi|desktop)\.js$/;
    const sourcesOf = (url) => JSON.parse(readFileSync(new URL(`${url.pathname.split("/").pop()}.map`, url), "utf8")).sources;
    assert.deepEqual(sourcesOf(browserUrl).filter((source) => desktop.test(source)), []);
    assert.ok(sourcesOf(browserUrl).some((source) => source.endsWith("src/backend/desktop-stand-ins.js")), "the stand-ins are in it");
    assert.ok(sourcesOf(esmUrl).filter((source) => desktop.test(source)).length > 100, "the full bundle holds the desktop backends");
    const [full, browser] = [readFileSync(esmUrl, "utf8"), readFileSync(browserUrl, "utf8")];
    for (const name of ["node:ffi", "bun:ffi", "dlopen"]) {
        assert.ok(full.includes(name), `the full bundle names ${name}`);
        assert.ok(!browser.includes(name), `the browser bundle names ${name}`);
    }
    assert.ok(browser.length < full.length * 0.9, `the browser bundle has ${browser.length} characters, the full one ${full.length}`);
});

// "cuda" and "vulkan" stay names in the browser bundle: never available, refused with the build
// that has them, and a plugin's kernel for them registers as in the full bundle.
test("in the browser bundle, \"cuda\" and \"vulkan\" are refused with the build that has them, and take a plugin's kernel", { skip }, async () => {
    const { "default": gw } = await import(browserUrl);
    for (const backend of ["cuda", "vulkan"]) {
        assert.equal(await gw.backend.isAvailable(backend), false, backend);
        assert.deepEqual(await gw.backend.listDevices(backend), [], backend);
        await assert.rejects(gw.backend.addResource({ backend }), (error) => {
            assert.match(error.message, new RegExp(`^Backend "${backend}" is not in the browser build of GradWeaver \\(dist/gradweaver\\.browser\\.mjs\\): the full build, dist/gradweaver\\.mjs, has it`));
            return true;
        });
    }
    gw.backend.registerKernel({
        "op": "add",
        "backend": "cuda",
        "name": "plugin.add.browser",
        "interfaceVersion": gw.backend.interfaceVersion,
        "dtypes": ["float32"],
        "cost": () => 1,
        "create": () => ({ "run": (inputs, output) => output.data })
    });
    await assert.rejects(gw.backend.addResource({ "backend": "metal" }), /is not in this version of GradWeaver/);
});

// The build inlines no function with variables of its own (src/build/library.js): inlined into a loop, its
// variables become `var`s that the loop resets first, which WebKit's optimizing compiler gets
// wrong where a top-level `let` has the same mangled name (the "js" products gave NaN there).
test("the bundles reset no variables of an inlined function", { skip }, () => {
    for (const url of [esmUrl, cjsUrl, browserUrl]) {
        const resets = readFileSync(url, "utf8").match(/[A-Za-z_$][\w$]*=void 0[;,]/g) ?? [];
        assert.deepEqual(resets, [], `${url.pathname.split("/").pop()} resets variables of an inlined function`);
    }
});

// The build reads the sources with LF line ends (src/build/library.js), so that the maps, which embed
// them, are the same from a checkout with CRLF (git on Windows) as from one with LF: the build
// is reproducible on every platform, and CI compares dist/ with its rebuild.
test("the bundles and the sources their maps embed hold no carriage return", { skip }, () => {
    for (const url of [esmUrl, cjsUrl, browserUrl]) {
        const name = url.pathname.split("/").pop();
        assert.ok(!readFileSync(url, "utf8").includes("\r"), `${name} holds a carriage return`);
        const map = JSON.parse(readFileSync(new URL(`${name}.map`, url), "utf8"));
        assert.ok(map.sourcesContent.length > 100, `${name}.map embeds ${map.sourcesContent.length} sources`);
        const withReturns = map.sources.filter((source, index) => map.sourcesContent[index].includes("\r"));
        assert.deepEqual(withReturns, [], `${name}.map embeds sources with CRLF line ends`);
    }
});

// Trains a model whose products are large enough for threads to share (THREAD_WORK in
// src/backend/cpu/threads/run.js) on a resource of `backend` with `threads` threads; returns the
// losses of each epoch.
async function lossesOnThreads(gw, backend, threads, workerUrl) {
    const resource = await gw.backend.addResource({ backend, "options": workerUrl ? { threads, workerUrl } : { threads } });
    const input = new gw.layers.Input({ "shape": [128] });
    const hidden = new gw.layers.Dense({ "units": 128, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
    const output = new gw.layers.Dense({ "units": 1, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "resources": [resource],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const dataset = new gw.data.Dataset(async (i) => ({
        "x": new gw.data.Tensor(Array.from({ "length": 128 }, (_, k) => Math.sin(i + k)), [128]),
        "y": new gw.data.Tensor([Math.cos(i)], [1])
    }), { "batch": 128 });
    dataset.add(...Array.from({ "length": 256 }, (_, i) => i));
    const history = await model.fit(dataset, { "epochs": 2 });
    await model.dispose();
    await gw.backend.removeResource(resource);
    return history.map((log) => log.losses.train);
}

// The threads start from the bundle file itself (the CommonJS bundle finds it without
// import.meta.url); tests/browser/pages/threads.js covers the browser bundle in a browser.
test("every bundle starts threads and trains on them exactly as on one thread, on \"js\" and \"wasm\"", { skip }, async () => {
    const bundles = [
        ["ES module", (await import(esmUrl)).default],
        ["CommonJS", createRequire(import.meta.url)(cjsUrl.pathname.replace(/^\/([A-Za-z]:)/, "$1"))],
        ["browser", (await import(browserUrl)).default]
    ];
    for (const [label, gw] of bundles) {
        for (const backend of ["js", "wasm"]) {
            assert.deepEqual(await lossesOnThreads(gw, backend, 3), await lossesOnThreads(gw, backend, 1), `${label} bundle, "${backend}"`);
        }
    }
});

// The workerUrl option: the threads of one copy of the library start on another file of it, as
// those of an application do whose bundler put the library into the application's own file.
test("workerUrl starts the CommonJS bundle's threads on the ES module bundle, and they train as one thread does", { skip }, async () => {
    const gw = createRequire(import.meta.url)(cjsUrl.pathname.replace(/^\/([A-Za-z]:)/, "$1"));
    assert.deepEqual(await lossesOnThreads(gw, "js", 3, esmUrl), await lossesOnThreads(gw, "js", 1), "\"js\"");
    assert.deepEqual(await lossesOnThreads(gw, "wasm", 3, esmUrl), await lossesOnThreads(gw, "wasm", 1), "\"wasm\"");
});

test("the package name resolves to the bundles", { skip }, async () => {
    const { "default": gw } = await import("gradweaver");
    assert.equal(typeof gw.model.create, "function");
    assert.equal(typeof createRequire(import.meta.url)("gradweaver").model.create, "function");
});

test("every namespace is a named export too, as the declarations say", { skip }, async () => {
    const names = ["version", "memory", "backend", "data", "dtypes", "ops", "activations", "initializers", "regularizers", "layers", "losses", "metrics", "optimizers", "model", "compiler", "precision", "errors"];
    const esm = await import("gradweaver");
    const cjs = createRequire(import.meta.url)("gradweaver");
    const browser = await import(browserUrl);
    assert.deepEqual(Object.keys(esm).sort(), [...names, "default"].sort());
    assert.deepEqual(Object.keys(browser).sort(), [...names, "default"].sort());
    for (const name of names) {
        assert.equal(esm[name], esm.default[name], name);
        assert.equal(cjs[name], cjs.default[name], name);
        assert.equal(browser[name], browser.default[name], name);
    }
    assert.equal(typeof cjs.default.layers.Dense, "function");
});
