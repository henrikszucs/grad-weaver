// The datasets of datasets/ as downloaded: each dataset's size and layout, and short trainings on
// real data. A test whose dataset is not downloaded is skipped ("npm run dependency -- --datasets"
// downloads them). The readers, on made-up files, are tested in tests/unit/tools/dataset-readers.test.js.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { DATASETS, isDownloaded, load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";

// What the tests need is found before any of them is registered: the runner ends a file's process
// once the tests it knows of have run (--test-force-exit, tests/runner/plan.js), so a test
// registered after an await at the top level that outlasts them is dropped without a word (under
// npm run test:all on Node 26, 2026-12-25, the 27 after the fifth were, while the check of the
// sixth dataset's files waited).
const downloaded = new Set();
for (const name of Object.keys(DATASETS)) {
    if (await isDownloaded(name)) {
        downloaded.add(name);
    }
}

const skipUnless = (...names) => {
    const missing = names.find((name) => !downloaded.has(name));
    return missing === undefined ? false : `the dataset "${missing}" is not downloaded (npm run dependency -- ${missing})`;
};

// The GPU backends that train here: "webgpu", and "vulkan" and "cuda" (Node 26.9 or later), where
// this runtime has them; a resource of each, removed after the tests.
const GPU_BACKENDS = [];
for (const backend of ["webgpu", "vulkan", "cuda"]) {
    if (await gw.backend.isAvailable(backend)) {
        GPU_BACKENDS.push(backend);
    }
}
const gpus = await Promise.all(GPU_BACKENDS.map((backend) => gw.backend.addResource({ "id": `datasets-${backend}`, backend })));
after(async () => {
    await Promise.all(gpus.map((gpu) => gw.backend.removeResource(gpu)));
});

// --- The datasets -----------------------------------------------------------------------------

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
    },
    "gpt2-tokenizer": (data) => {
        assert.equal(Object.keys(data.vocabulary).length, 50257);
        assert.equal(data.vocabulary["<|endoftext|>"], 50256);
        assert.equal(data.merges.trimEnd().split("\n").length, 50001);
        assert.equal(data.tokenizer.model.merges.length, 50000);
    },
    "gpt2": (data) => {
        // A safetensors file: the length of its header, then the header, which names the tensors.
        assert.equal(data.safetensors.length, 548105171);
        const header = Number(new DataView(data.safetensors.buffer, data.safetensors.byteOffset).getBigUint64(0, true));
        assert.deepEqual(JSON.parse(new TextDecoder().decode(data.safetensors.subarray(8, 8 + header)))["wte.weight"].shape, [50257, 768]);
    },
    "clip-tokenizer": (data) => {
        assert.equal(Object.keys(data.vocabulary).length, 49408);
        assert.deepEqual([data.vocabulary["<|startoftext|>"], data.vocabulary["<|endoftext|>"]], [49406, 49407]);
        assert.equal(data.tokenizer.model.end_of_word_suffix, "</w>");
    },
    "bert-tokenizer": (data) => {
        assert.equal(data.vocabulary.trimEnd().split("\n").length, 30522);
        assert.ok(data.vocabulary.startsWith("[PAD]\n"));
        assert.equal(data.tokenizer.normalizer.type, "BertNormalizer");
    },
    "beijing-pm25": (data) => {
        assert.equal(data.rows.length, 43824);
        assert.deepEqual(data.columns, ["No", "year", "month", "day", "hour", "pm2.5", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir"]);
        assert.deepEqual(data.rows[24], { "No": 25, "year": 2010, "month": 1, "day": 2, "hour": 0, "pm2.5": 129, "DEWP": -16, "TEMP": -4, "PRES": 1020, "cbwd": "SE", "Iws": 1.79, "Is": 0, "Ir": 0 });
        assert.equal(data.rows.filter((row) => row["pm2.5"] === null).length, 2067);
    },
    "eng-fra": (data) => {
        assert.equal(data.pairs.length, 135842);
        assert.deepEqual(data.pairs[0], ["Go.", "Va !"]);
        assert.ok(data.pairs.every((pair) => pair.length === 2 && pair.every((sentence) => sentence.length > 0)));
    },
    "adult": (data) => {
        assert.deepEqual([data.rows.length, data.testRows.length, data.columns.length], [32561, 16281, 15]);
        assert.deepEqual(data.rows[0], { "age": 39, "workclass": "State-gov", "fnlwgt": 77516, "education": "Bachelors", "education_num": 13, "marital_status": "Never-married", "occupation": "Adm-clerical", "relationship": "Not-in-family", "race": "White", "sex": "Male", "capital_gain": 2174, "capital_loss": 0, "hours_per_week": 40, "native_country": "United-States", "income": "<=50K" });
        assert.deepEqual(new Set(data.testRows.map((row) => row.income)), new Set(["<=50K", ">50K"]));
    },
    "movielens-100k": (data) => {
        assert.deepEqual([data.users, data.items, data.ratings.length / 4], [943, 1682, 100000]);
        assert.deepEqual([...data.ratings.subarray(0, 4)], [196, 242, 3, 881250949]);
    },
    "cora": (data) => {
        assert.deepEqual([data.count, data.words.length / data.count, data.cites.length / 2, data.classes.length], [2708, 1433, 5429, 7]);
        assert.deepEqual(data.classes, ["Case_Based", "Genetic_Algorithms", "Neural_Networks", "Probabilistic_Methods", "Reinforcement_Learning", "Rule_Learning", "Theory"]);
        assert.deepEqual([...data.labels].reduce((counts, label) => (counts[label]++, counts), new Array(7).fill(0)), [298, 418, 818, 426, 217, 180, 351]);
        assert.ok(data.cites.every((index) => index >= 0 && index < data.count));
    },
    "oxford-pets": (data) => {
        assert.deepEqual([data.trainval.length, data.test.length], [3680, 3669]);
        assert.deepEqual(data.trainval[0], { "name": "Abyssinian_100", "classId": 1, "species": 1, "breedId": 1 });
        assert.equal(new Set([...data.trainval, ...data.test].map(({ classId }) => classId)).size, 37);
    },
    // PyTorch files: zip archives ("PK"), as torch.save() writes them.
    "mobilenet-v3-small": (data) => {
        assert.equal(data.pth.length, 10306551);
        assert.deepEqual([...data.pth.subarray(0, 2)], [0x50, 0x4b]);
    },
    "efficientnet-b0": (data) => {
        assert.equal(data.pth.length, 21444401);
        assert.deepEqual([...data.pth.subarray(0, 2)], [0x50, 0x4b]);
    },
    "convnext-tiny": (data) => {
        assert.equal(data.pth.length, 114419221);
        assert.deepEqual([...data.pth.subarray(0, 2)], [0x50, 0x4b]);
    },
    "deit-tiny": (data) => {
        assert.equal(data.bin.length, 22950127);
        assert.deepEqual([data.config.model_type, data.config.hidden_size, data.config.num_hidden_layers, data.config.num_attention_heads, data.config.patch_size], ["vit", 192, 12, 3, 16]);
    },
    "bert-mini": (data) => {
        assert.equal(data.bin.length, 45088961);
        assert.deepEqual([data.config.hidden_size, data.config.num_hidden_layers, data.config.num_attention_heads, data.config.vocab_size], [256, 4, 4, 30522]);
    },
    "smollm-135m": (data) => {
        assert.equal(data.safetensors.length, 538090408);
        assert.deepEqual([data.config.hidden_size, data.config.num_hidden_layers, data.config.num_key_value_heads, Object.keys(data.vocabulary).length], [576, 30, 3, 49152]);
        assert.equal(data.tokenizer.model.type, "BPE");
    }
};

for (const name of Object.keys(DATASETS)) {
    test(`the dataset "${name}" loads as its publishers describe it`, { "skip": skipUnless(name) }, async () => {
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

test("a network learns Iris on the CPU", { "skip": skipUnless("iris") }, async () => {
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

test("a network learns the 8 x 8 digits on the CPU", { "skip": skipUnless("digits") }, async () => {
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

test("a network learns MNIST on the CPU and, where there is one, on each GPU backend, with the same accuracy", { "skip": skipUnless("mnist") }, async () => {
    const cpu = await trainMnist(undefined);
    assert.ok(cpu >= 0.8, `accuracy on the CPU ${cpu}`);
    for (const [k, gpu] of gpus.entries()) {
        // Float32 on the GPU rounds differently, so the two trainings drift apart a little.
        const onGpu = await trainMnist([gpu]);
        assert.ok(Math.abs(onGpu - cpu) <= 0.02, `accuracy on the CPU ${cpu}, on "${GPU_BACKENDS[k]}" ${onGpu}`);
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
    // The answers are the class numbers of the next characters.
    const numbers = (from) => Array.from(text.slice(from, from + context), (character) => numberOf.get(character));
    const windowAt = (start) => ({
        "x": new gw.data.Tensor(numbers(start), [context], { "dtype": "int32" }),
        "y": new gw.data.Tensor(numbers(start + 1), [context], { "dtype": "int32" })
    });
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
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01 }),
        resources
    });
    await model.fit(training, { "epochs": 1 });
    const { losses } = await model.evaluate(later);
    await model.dispose();
    return losses[0];
}

test("a Transformer block learns Tiny Shakespeare on the CPU and, where there is one, on each GPU backend, alike", { "skip": skipUnless("tiny-shakespeare") }, async () => {
    const cpu = await trainShakespeare(undefined);
    assert.ok(cpu < 3.1, `loss on the CPU ${cpu}`);
    // Resources of their own: this test can start after the ones the other tests share are removed.
    for (const backend of GPU_BACKENDS) {
        const resource = await gw.backend.addResource({ backend });
        try {
            const onGpu = await trainShakespeare([resource]);
            assert.ok(Math.abs(onGpu - cpu) <= 0.05, `loss on the CPU ${cpu}, on "${backend}" ${onGpu}`);
        } finally {
            await gw.backend.removeResource(resource);
        }
    }
});
