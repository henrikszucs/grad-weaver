// The datasets of datasets/: their file readers (on small made-up files, so these always run),
// each dataset's size and layout, and short trainings on real data. A test that needs a dataset
// is skipped when it is not downloaded ("npm run datasets" downloads them; npm install does too).

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { deflateRawSync } from "node:zlib";
import { DATASETS, isDownloaded, load, LOADERS } from "../datasets/index.mjs";
import { readIdx, readRows, readTar, readZip } from "../datasets/readers.mjs";
import gw from "../src/index.js";

const skipUnless = async (...names) => {
    for (const name of names) {
        if (!(await isDownloaded(name))) {
            return `the dataset "${name}" is not downloaded (npm run datasets)`;
        }
    }
    return false;
};

// --- Readers ----------------------------------------------------------------------------------

test("readIdx reads the shape and the values, and refuses damaged files", () => {
    const bytes = Uint8Array.from([0, 0, 8, 2, 0, 0, 0, 2, 0, 0, 0, 3, 1, 2, 3, 4, 5, 6]);
    const { shape, values } = readIdx(bytes);
    assert.deepEqual(shape, [2, 3]);
    assert.deepEqual(Array.from(values), [1, 2, 3, 4, 5, 6]);
    assert.throws(() => readIdx(Uint8Array.from([0, 0, 13, 1, 0, 0, 0, 1, 0, 0, 0, 0])), /not an IDX file of unsigned bytes/);
    assert.throws(() => readIdx(bytes.subarray(0, 15)), /should hold 6 values/);
});

// A .tar archive with these entries ([name, contents or null for a folder]).
function tarOf(entries) {
    const blocks = [];
    for (const [name, contents] of entries) {
        const header = new Uint8Array(512);
        header.set(new TextEncoder().encode(name), 0);
        const size = contents ? contents.length : 0;
        header.set(new TextEncoder().encode(`${size.toString(8).padStart(11, "0")}\0`), 124);
        header[156] = contents ? 0x30 : 0x35;
        blocks.push(header);
        if (contents) {
            const padded = new Uint8Array(Math.ceil(size / 512) * 512);
            padded.set(contents);
            blocks.push(padded);
        }
    }
    blocks.push(new Uint8Array(1024));
    const bytes = new Uint8Array(blocks.reduce((sum, block) => sum + block.length, 0));
    let offset = 0;
    for (const block of blocks) {
        bytes.set(block, offset);
        offset += block.length;
    }
    return bytes;
}

test("readTar finds every file, skips folders, and refuses damaged archives", () => {
    const long = Uint8Array.from({ "length": 700 }, (_, index) => index % 251);
    const files = readTar(tarOf([["data/", null], ["data/a.txt", new TextEncoder().encode("hello")], ["data/b.bin", long]]));
    assert.deepEqual([...files.keys()], ["data/a.txt", "data/b.bin"]);
    assert.equal(new TextDecoder().decode(files.get("data/a.txt")), "hello");
    assert.deepEqual(files.get("data/b.bin"), long);
    assert.throws(() => readTar(tarOf([["data/b.bin", long]]).subarray(0, 900)), /damaged at "data\/b.bin"/);
});

// A .zip archive with these files ([name, contents, deflate?]).
function zipOf(entries) {
    const encoder = new TextEncoder();
    const locals = [];
    const centrals = [];
    let offset = 0;
    for (const [name, contents, deflate] of entries) {
        const nameBytes = encoder.encode(name);
        const data = deflate ? new Uint8Array(deflateRawSync(contents)) : contents;
        const local = new Uint8Array(30 + nameBytes.length + data.length);
        const view = new DataView(local.buffer);
        view.setUint32(0, 0x04034b50, true);
        view.setUint16(8, deflate ? 8 : 0, true);
        view.setUint32(18, data.length, true);
        view.setUint32(22, contents.length, true);
        view.setUint16(26, nameBytes.length, true);
        local.set(nameBytes, 30);
        local.set(data, 30 + nameBytes.length);
        const central = new Uint8Array(46 + nameBytes.length);
        const centralView = new DataView(central.buffer);
        centralView.setUint32(0, 0x02014b50, true);
        centralView.setUint16(10, deflate ? 8 : 0, true);
        centralView.setUint32(20, data.length, true);
        centralView.setUint32(24, contents.length, true);
        centralView.setUint16(28, nameBytes.length, true);
        centralView.setUint32(42, offset, true);
        central.set(nameBytes, 46);
        locals.push(local);
        centrals.push(central);
        offset += local.length;
    }
    const directorySize = centrals.reduce((sum, central) => sum + central.length, 0);
    const end = new Uint8Array(22);
    const endView = new DataView(end.buffer);
    endView.setUint32(0, 0x06054b50, true);
    endView.setUint16(8, entries.length, true);
    endView.setUint16(10, entries.length, true);
    endView.setUint32(12, directorySize, true);
    endView.setUint32(16, offset, true);
    const parts = [...locals, ...centrals, end];
    const bytes = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
    let position = 0;
    for (const part of parts) {
        bytes.set(part, position);
        position += part.length;
    }
    return bytes;
}

test("readZip reads stored and deflated files, and refuses what is not a .zip archive", () => {
    const text = new TextEncoder().encode("spam\tWIN a prize\nham\tsee you later\n".repeat(20));
    const files = readZip(zipOf([["readme", new TextEncoder().encode("plain"), false], ["messages", text, true]]));
    assert.equal(new TextDecoder().decode(files.get("readme")), "plain");
    assert.deepEqual(files.get("messages"), text);
    assert.throws(() => readZip(new Uint8Array(100)), /not a .zip archive/);
});

test("readRows splits lines and values, and accepts Windows line ends and empty lines", () => {
    assert.deepEqual(readRows("1,a\r\n2,b\n\n3,c\n"), [["1", "a"], ["2", "b"], ["3", "c"]]);
    assert.deepEqual(readRows("ham\tok, fine\n", "\t"), [["ham", "ok, fine"]]);
});

// --- The datasets -----------------------------------------------------------------------------

test("every dataset names its files, hashes, license and citation, and has a loader", () => {
    assert.deepEqual(Object.keys(LOADERS).sort(), Object.keys(DATASETS).sort());
    for (const [name, dataset] of Object.entries(DATASETS)) {
        for (const key of ["title", "description", "page", "license", "cite"]) {
            assert.ok(typeof dataset[key] === "string" && dataset[key] !== "", `${name}: ${key}`);
        }
        assert.ok(dataset.files.length > 0, name);
        for (const file of dataset.files) {
            assert.match(file.sha256, /^[0-9a-f]{64}$/, `${name}/${file.name}`);
            assert.ok(Number.isInteger(file.bytes) && file.bytes > 0, `${name}/${file.name}`);
            assert.ok(file.urls.length > 0 && file.urls.every((url) => /^https?:\/\//.test(url)), `${name}/${file.name}`);
        }
    }
});

const counts = (labels, classes) => {
    const result = new Array(classes).fill(0);
    for (const label of labels) {
        result[label]++;
    }
    return result;
};

// What each dataset must hold, as its publishers describe it.
const EXPECTED = {
    "iris": (data) => {
        assert.equal(data.rows.length, 150);
        assert.deepEqual(Object.values(Object.groupBy(data.rows, (row) => row.species)).map((rows) => rows.length), [50, 50, 50]);
    },
    "penguins": (data) => {
        assert.equal(data.rows.length, 344);
        assert.equal(data.rows.filter((row) => row.bill_length_mm === null).length, 2);
        assert.equal(data.rows.filter((row) => row.sex === null).length, 11);
        assert.deepEqual([...new Set(data.rows.map((row) => row.species))].sort(), ["Adelie", "Chinstrap", "Gentoo"]);
    },
    "wine": (data) => {
        assert.equal(data.columns.length, 14);
        assert.deepEqual(counts(data.rows.map((row) => row.cultivar - 1), 3), [59, 71, 48]);
    },
    "breast-cancer": (data) => {
        assert.equal(data.columns.length, 32);
        assert.equal(data.rows.filter((row) => row.diagnosis === "M").length, 212);
        assert.equal(data.rows.filter((row) => row.diagnosis === "B").length, 357);
    },
    "california-housing": (data) => {
        assert.equal(data.rows.length, 20640);
        assert.ok(data.rows.every((row) => data.columns.every((column) => typeof row[column] === "number")));
    },
    "digits": (data) => {
        assert.deepEqual([data.train.count, data.test.count], [3823, 1797]);
        assert.ok(data.train.images.every((value) => value <= 16));
    },
    "mnist": (data) => {
        assert.deepEqual([data.train.count, data.test.count], [60000, 10000]);
        assert.equal(data.train.images.length, 60000 * 784);
        assert.deepEqual(Array.from(data.train.labels.subarray(0, 5)), [5, 0, 4, 1, 9]);
    },
    "fashion-mnist": (data) => {
        assert.deepEqual([data.train.count, data.test.count], [60000, 10000]);
        assert.deepEqual(counts(data.train.labels, 10), new Array(10).fill(6000));
    },
    "cifar10": (data) => {
        assert.deepEqual([data.train.count, data.test.count], [50000, 10000]);
        assert.equal(data.classes.length, 10);
        assert.deepEqual(counts(data.test.labels, 10), new Array(10).fill(1000));
        assert.equal(data.classes[data.train.labels[0]], "frog");
    },
    "cifar100": (data) => {
        assert.deepEqual([data.classes.length, data.coarseClasses.length], [100, 20]);
        assert.deepEqual(counts(data.train.labels, 100), new Array(100).fill(500));
        assert.deepEqual(counts(data.test.coarseLabels, 20), new Array(20).fill(500));
    },
    "sms-spam": (data) => {
        assert.equal(data.messages.length, 5574);
        assert.equal(data.messages.filter((message) => message.label === "spam").length, 747);
    },
    "tiny-shakespeare": (data) => {
        assert.equal(data.text.length, 1115394);
        assert.ok(data.text.startsWith("First Citizen:"));
    }
};

for (const name of Object.keys(DATASETS)) {
    test(`the dataset "${name}" loads as its publishers describe it`, { "skip": await skipUnless(name) }, async () => {
        const data = await load(name, { "download": false });
        EXPECTED[name](data);
        if (data.train) {
            const size = data.shape.reduce((a, b) => a * b, 1);
            for (const part of [data.train, data.test]) {
                assert.equal(part.images.length, part.count * size);
                assert.equal(part.labels.length, part.count);
                assert.ok(part.labels.every((label) => label < data.classes.length));
            }
        }
    });
}

// --- Training on real data --------------------------------------------------------------------

/**
 * Trains a Dense network on samples ({ x: number[] or typed array, label }), then returns the
 * share of `test` it classifies right.
 */
async function trainClassifier({ train, test: testSamples, features, classes, hidden, epochs, batch, learningRate, resources }) {
    const input = new gw.layers.Input({ "shape": [features] });
    const middle = new gw.layers.Dense({ "units": hidden, "activation": "relu" }).connect(input);
    const scores = new gw.layers.Dense({ "units": classes }).connect(middle);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.Adam({ learningRate }),
        resources
    });
    try {
        const dataset = new gw.data.Dataset(async ({ x, label }) => ({
            "x": new gw.data.Tensor(Float32Array.from(x), [features]),
            "y": new gw.data.Tensor(Float32Array.from({ "length": classes }, (_, index) => (index === label ? 1 : 0)), [classes])
        }), { batch, "shuffle": true });
        for (const sample of train) {
            dataset.add(sample);
        }
        await model.fit(dataset, { epochs });
        const values = new Float32Array(testSamples.length * features);
        testSamples.forEach(({ x }, index) => values.set(x, index * features));
        const batchTensor = new gw.data.Tensor(values, [testSamples.length, features]);
        const output = await model.predict(batchTensor);
        const predicted = await output.data();
        batchTensor.dispose();
        output.dispose();
        let right = 0;
        testSamples.forEach(({ label }, row) => {
            const rowScores = Array.from(predicted.subarray(row * classes, (row + 1) * classes));
            right += rowScores.indexOf(Math.max(...rowScores)) === label ? 1 : 0;
        });
        return right / testSamples.length;
    } finally {
        await model.dispose();
    }
}

test("a network learns Iris on the CPU", { "skip": await skipUnless("iris") }, async () => {
    const { rows } = await load("iris", { "download": false });
    const species = [...new Set(rows.map((row) => row.species))];
    const samples = rows.map((row) => ({ "x": [row.sepal_length, row.sepal_width, row.petal_length, row.petal_width], "label": species.indexOf(row.species) }));
    // Every fifth flower is a test flower: 10 of each species.
    const accuracy = await trainClassifier({
        "train": samples.filter((_, index) => index % 5 !== 0),
        "test": samples.filter((_, index) => index % 5 === 0),
        "features": 4,
        "classes": 3,
        "hidden": 16,
        "epochs": 60,
        "batch": 16,
        "learningRate": 0.01
    });
    assert.ok(accuracy >= 0.9, `accuracy ${accuracy}`);
});

test("a network learns the 8 x 8 digits on the CPU", { "skip": await skipUnless("digits") }, async () => {
    const digits = await load("digits", { "download": false });
    const samples = (part) => Array.from({ "length": part.count }, (_, index) => ({
        "x": Array.from(part.images.subarray(index * 64, (index + 1) * 64), (value) => value / 16),
        "label": part.labels[index]
    }));
    const accuracy = await trainClassifier({
        "train": samples(digits.train),
        "test": samples(digits.test),
        "features": 64,
        "classes": 10,
        "hidden": 32,
        "epochs": 10,
        "batch": 32,
        "learningRate": 0.005
    });
    assert.ok(accuracy >= 0.9, `accuracy ${accuracy}`);
});

// A GPU resource if this runtime has one; removed after the tests.
const gpu = await gw.backend.isAvailable("webgpu") ? await gw.backend.addResource({ "id": "datasets-gpu", "backend": "webgpu" }) : null;
after(async () => {
    if (gpu) {
        await gw.backend.removeResource(gpu);
    }
});

// MNIST on part of the data: 6,000 training images for one epoch, 2,000 test images. That
// reaches about 88%; guessing would reach 10%.
async function trainMnist(resources) {
    const mnist = await load("mnist", { "download": false });
    const samples = (part, count) => Array.from({ "length": count }, (_, index) => ({
        "x": Array.from(part.images.subarray(index * 784, (index + 1) * 784), (value) => value / 255),
        "label": part.labels[index]
    }));
    return trainClassifier({
        "train": samples(mnist.train, 6000),
        "test": samples(mnist.test, 2000),
        "features": 784,
        "classes": 10,
        "hidden": 64,
        "epochs": 1,
        "batch": 64,
        "learningRate": 0.01,
        resources
    });
}

test("a network learns MNIST on the CPU and, where there is one, on the GPU, with the same accuracy", { "skip": await skipUnless("mnist") }, async () => {
    const cpu = await trainMnist(undefined);
    assert.ok(cpu >= 0.8, `accuracy on the CPU ${cpu}`);
    if (gpu) {
        // Float32 on the GPU rounds differently, so the two trainings drift apart a little.
        const onGpu = await trainMnist([gpu]);
        assert.ok(Math.abs(onGpu - cpu) <= 0.02, `accuracy on the CPU ${cpu}, on the GPU ${onGpu}`);
    }
});

// A Transformer block on Tiny Shakespeare, briefly: 1,200 windows of 32 characters for one epoch
// (38 steps). Guessing gives a loss of log(65) = 4.17, knowing how common each character is
// 3.31, and knowing which character follows which 2.45; the block reaches about 2.86 on later
// scenes, so it learned more than how common characters are. Returns that loss.
async function trainShakespeare(resources) {
    const { text } = await load("tiny-shakespeare", { "download": false });
    const characters = [...new Set(text)].sort();
    const numberOf = new Map(characters.map((character, index) => [character, index]));
    const context = 32;
    const windowAt = (start) => {
        const answers = new Float32Array(context * characters.length);
        for (let position = 0; position < context; position++) {
            answers[position * characters.length + numberOf.get(text[start + position + 1])] = 1;
        }
        return {
            "x": new gw.data.Tensor(Array.from(text.slice(start, start + context), (character) => numberOf.get(character)), [context], { "dtype": "int32" }),
            "y": new gw.data.Tensor(answers, [context, characters.length])
        };
    };
    const split = Math.floor(text.length * 0.9);
    const training = new gw.data.Dataset(async (start) => windowAt(start), { "batch": 32, "shuffle": true, "seed": 1 });
    const later = new gw.data.Dataset(async (start) => windowAt(start), { "batch": 100 });
    for (let i = 0; i < 1200; i++) {
        training.add((i * 7919 * 113) % (split - context - 1));
    }
    for (let i = 0; i < 200; i++) {
        later.add(split + (i * 7919) % (text.length - split - context - 1));
    }
    const input = new gw.layers.Input({ "shape": [context], "dtype": "int32" });
    const embedded = new gw.layers.PositionEmbedding().connect(new gw.layers.Embedding({ "inputDim": characters.length, "outputDim": 32 }).connect(input));
    const attended = new gw.layers.MultiHeadAttention({ "heads": 4, "keyDim": 8, "causal": true }).connect(new gw.layers.LayerNormalization().connect(embedded));
    const block = new gw.layers.Add().connect(embedded, attended);
    const hidden = new gw.layers.Dense({ "units": 128, "activation": "relu" }).connect(new gw.layers.LayerNormalization().connect(block));
    const scores = new gw.layers.Dense({ "units": characters.length }).connect(new gw.layers.Add().connect(block, new gw.layers.Dense({ "units": 32 }).connect(hidden)));
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01 }),
        resources
    });
    await model.fit(training, { "epochs": 1 });
    const { losses } = await model.evaluate(later);
    await model.dispose();
    return losses[0];
}

test("a Transformer block learns Tiny Shakespeare on the CPU and, where there is one, on the GPU, alike", { "skip": await skipUnless("tiny-shakespeare") }, async () => {
    const cpu = await trainShakespeare(undefined);
    assert.ok(cpu < 3.1, `loss on the CPU ${cpu}`);
    // A resource of its own: this test can start after the one the other tests share is removed.
    if (await gw.backend.isAvailable("webgpu")) {
        const resource = await gw.backend.addResource({ "backend": "webgpu" });
        try {
            const onGpu = await trainShakespeare([resource]);
            assert.ok(Math.abs(onGpu - cpu) <= 0.05, `loss on the CPU ${cpu}, on the GPU ${onGpu}`);
        } finally {
            await gw.backend.removeResource(resource);
        }
    }
});
