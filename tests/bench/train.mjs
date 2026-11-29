// Measures how fast GradWeaver trains, on every backend this machine has: fixed models on real
// datasets (networks of Dense layers, and convolutional networks for images), for a fixed number
// of steps each. Reports the time per step (leaving out the first steps, which compile the
// kernels), the samples per second, the planned peak memory of a training step, and how well the
// model does afterwards, which shows that it really trained.
//
//   npm run bench                           every benchmark on every backend (builds first)
//   npm run bench -- mnist mnist-cnn        only these benchmarks
//   npm run bench -- --backend webgpu       only these backends (comma-separated)
//   npm run bench -- --steps 300            steps per benchmark (default 100)
//   npm run bench -- --json results.json    also writes the results as JSON
//
// It runs the built library (dist/), as users get it. The datasets come from datasets/, which
// npm install fills; a benchmark whose dataset is missing is skipped.

import { writeFile } from "node:fs/promises";
import os from "node:os";
import gw from "gradweaver";
import { isDownloaded, load } from "../../datasets/index.mjs";

// The steps at the start that are not timed: the first steps compile kernels and plan memory.
const WARMUP = 10;
// Test samples the model is measured on afterwards.
const TEST_SAMPLES = 2000;

// Each benchmark: its dataset, the sizes of the hidden Dense layers, and the batch size. A
// convolutional network also has "filters": before the Dense layers, a 3 x 3 convolution layer
// with that many filters for each number, each followed by 2 x 2 max pooling. Those two are the
// networks of the mnist and cifar10 tutorials in examples/image/, without the batch
// normalization and dropout that the cifar10 tutorial adds: the benchmarks stay as they were, so
// that timings can be compared over time. Images are classified (accuracy); the housing prices
// are a regression (mean absolute error).
const BENCHMARKS = {
    "mnist": { "dataset": "mnist", "hidden": [128], "batch": 128 },
    "mnist-cnn": { "dataset": "mnist", "filters": [32, 64], "hidden": [64], "batch": 128 },
    "fashion-mnist": { "dataset": "fashion-mnist", "hidden": [128], "batch": 128 },
    "cifar10": { "dataset": "cifar10", "hidden": [512, 256], "batch": 128 },
    "cifar10-cnn": { "dataset": "cifar10", "filters": [32, 64, 64], "hidden": [64], "batch": 128 },
    "cifar100": { "dataset": "cifar100", "hidden": [512, 256], "batch": 128 },
    "california-housing": { "dataset": "california-housing", "hidden": [64, 64], "batch": 64 }
};
const BACKENDS = ["js", "webgpu"];

// --- Options ----------------------------------------------------------------------------------

function parseOptions(args) {
    /** @type {{ names: string[], backends: string[] | null, steps: number, json: string | null }} */
    const options = { "names": [], "backends": null, "steps": 100, "json": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--backend") {
            options.backends = (args[++index] ?? "").split(",").filter((name) => name !== "");
        } else if (arg === "--steps") {
            options.steps = Number(args[++index]);
        } else if (arg === "--json") {
            options.json = args[++index];
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else {
            options.names.push(arg);
        }
    }
    if (!Number.isInteger(options.steps) || options.steps <= WARMUP) {
        throw new Error(`--steps must be a whole number above ${WARMUP}.`);
    }
    for (const name of options.names) {
        if (!BENCHMARKS[name]) {
            throw new Error(`There is no benchmark "${name}". The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        }
    }
    return options;
}

// --- Data -------------------------------------------------------------------------------------

// The samples of a benchmark: { features, shape, outputs, train, test, regression }. features
// is the number of values of one sample, and shape the shape the model takes them in.
// train(count) gives that many training samples, and test is the test samples, each
// { x: Float32Array, y: Float32Array }.
async function samplesOf(benchmark) {
    const data = await load(benchmark.dataset, { "download": false });
    if (data.train) {
        const size = data.shape.reduce((a, b) => a * b, 1);
        // A network of Dense layers takes all the values of an image in one row. A convolutional
        // network takes [height, width, channels], where a grey image has one channel.
        let shape = [size];
        if (benchmark.filters) {
            shape = data.shape.length === 2 ? [...data.shape, 1] : data.shape;
        }
        const classes = data.classes.length;
        const sample = (part, index) => {
            const x = new Float32Array(size);
            for (let i = 0; i < size; i++) {
                x[i] = part.images[index * size + i] / data.maxValue;
            }
            const y = new Float32Array(classes);
            y[part.labels[index]] = 1;
            return { x, y };
        };
        return {
            "features": size,
            shape,
            "outputs": classes,
            "train": (count) => Array.from({ "length": count }, (_, index) => sample(data.train, index % data.train.count)),
            "test": Array.from({ "length": Math.min(TEST_SAMPLES, data.test.count) }, (_, index) => sample(data.test, index)),
            "regression": false
        };
    }
    // California Housing: 8 features, scaled to a mean of 0 and a standard deviation of 1, and the
    // median house value in units of $100,000. Every fifth district is a test district.
    const columns = data.columns.slice(0, -1);
    const target = data.columns.at(-1);
    const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
    const trainRows = data.rows.filter((_, index) => index % 5 !== 0);
    const testRows = data.rows.filter((_, index) => index % 5 === 0);
    const means = columns.map((column) => mean(trainRows.map((row) => row[column])));
    const deviations = columns.map((column, index) => Math.sqrt(mean(trainRows.map((row) => (row[column] - means[index]) ** 2))));
    const sample = (row) => ({
        "x": Float32Array.from(columns, (column, index) => (row[column] - means[index]) / deviations[index]),
        "y": Float32Array.of(row[target] / 100000)
    });
    return {
        "features": columns.length,
        "shape": [columns.length],
        "outputs": 1,
        "train": (count) => Array.from({ "length": count }, (_, index) => sample(trainRows[index % trainRows.length])),
        "test": testRows.slice(0, TEST_SAMPLES).map(sample),
        "regression": true
    };
}

// --- The models -------------------------------------------------------------------------------

// Trains one benchmark on one resource and measures it.
async function run(benchmark, samples, resource, steps) {
    const input = new gw.layers.Input({ "shape": samples.shape });
    let last = input;
    for (const filters of benchmark.filters ?? []) {
        last = new gw.layers.Conv2D({ filters, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(last);
        last = new gw.layers.MaxPooling2D().connect(last);
    }
    if (benchmark.filters) {
        last = new gw.layers.Flatten().connect(last);
    }
    for (const units of benchmark.hidden) {
        last = new gw.layers.Dense({ units, "activation": "relu" }).connect(last);
    }
    const output = new gw.layers.Dense({ "units": samples.outputs }).connect(last);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [samples.regression ? new gw.losses.MeanSquaredError() : new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
        "resources": [resource]
    });
    try {
        // The first steps compile kernels and plan memory, so they are a fit() of their own,
        // which is not timed. Neither fit() has a callback after every batch, which would make
        // each step wait for its loss before the next one starts (on a GPU, steps follow each
        // other without waiting, as in a fit() without one).
        const warmup = WARMUP * benchmark.batch;
        const datasets = [0, 1].map(() => new gw.data.Dataset(async ({ x, y }) => ({
            "x": new gw.data.Tensor(x, samples.shape),
            "y": new gw.data.Tensor(y, [samples.outputs])
        }), { "batch": benchmark.batch, "shuffle": true }));
        samples.train(steps * benchmark.batch).forEach((sample, index) => {
            datasets[index < warmup ? 0 : 1].add(sample);
        });
        await model.fit(datasets[0], { "epochs": 1 });
        const start = performance.now();
        await model.fit(datasets[1], { "epochs": 1 });
        const msPerStep = (performance.now() - start) / (steps - WARMUP);
        const peakMemory = model.plan().peakMemory;

        // How well it does on the test samples.
        const values = new Float32Array(samples.test.length * samples.features);
        samples.test.forEach(({ x }, index) => values.set(x, index * samples.features));
        const batch = new gw.data.Tensor(values, [samples.test.length, ...samples.shape]);
        const predicted = await model.predict(batch);
        const answers = await predicted.data();
        batch.dispose();
        predicted.dispose();
        let result;
        if (samples.regression) {
            const error = samples.test.reduce((sum, { y }, index) => sum + Math.abs(answers[index] - y[0]), 0) / samples.test.length;
            result = { "meanAbsoluteError": error * 100000 };
        } else {
            let right = 0;
            samples.test.forEach(({ y }, row) => {
                const scores = Array.from(answers.subarray(row * samples.outputs, (row + 1) * samples.outputs));
                right += y[scores.indexOf(Math.max(...scores))] === 1 ? 1 : 0;
            });
            result = { "accuracy": right / samples.test.length };
        }
        return { "msPerStep": msPerStep, "samplesPerSecond": benchmark.batch / msPerStep * 1000, peakMemory, result };
    } finally {
        await model.dispose();
    }
}

// --- Main -------------------------------------------------------------------------------------

const options = parseOptions(process.argv.slice(2));
const names = options.names.length > 0 ? options.names : Object.keys(BENCHMARKS);
const backends = [];
for (const name of options.backends ?? BACKENDS) {
    if (await gw.backend.isAvailable(name)) {
        backends.push(name);
    } else {
        console.log(`The "${name}" backend is not available here; it is left out.`);
    }
}

const cpus = os.cpus();
const environment = {
    "library": gw.version,
    "node": process.version,
    "platform": `${process.platform} ${process.arch}`,
    "cpu": `${cpus[0]?.model.trim() ?? "unknown"} (${cpus.length} threads)`,
    "date": new Date().toISOString()
};
console.log(`GradWeaver ${environment.library}, Node ${environment.node}, ${environment.platform}, ${environment.cpu}`);
console.log(`${options.steps} steps per benchmark, the first ${WARMUP} not timed\n`);

const columns = ["benchmark", "backend", "ms/step", "samples/s", "peak memory", "result"];
const widths = [20, 8, 9, 11, 13, 22];
const line = (values) => values.map((value, index) => (index < 2 ? String(value).padEnd(widths[index]) : String(value).padStart(widths[index]))).join("  ");
console.log(line(columns));

const results = [];
for (const name of names) {
    const benchmark = BENCHMARKS[name];
    if (!(await isDownloaded(benchmark.dataset))) {
        console.log(line([name, "", "", "", "", `no dataset ${benchmark.dataset}`]));
        continue;
    }
    const samples = await samplesOf(benchmark);
    for (const backend of backends) {
        const resource = await gw.backend.addResource({ backend });
        try {
            const measured = await run(benchmark, samples, resource, options.steps);
            results.push({ "benchmark": name, backend, "steps": options.steps, ...measured });
            const result = measured.result.accuracy !== undefined
                ? `accuracy ${(measured.result.accuracy * 100).toFixed(1)}%`
                : `error $${Math.round(measured.result.meanAbsoluteError).toLocaleString("en")}`;
            console.log(line([
                name,
                backend,
                measured.msPerStep.toFixed(2),
                Math.round(measured.samplesPerSecond).toLocaleString("en"),
                `${(measured.peakMemory / 1048576).toFixed(1)} MB`,
                result
            ]));
        } finally {
            await gw.backend.removeResource(resource);
        }
    }
}

if (options.json) {
    await writeFile(options.json, `${JSON.stringify({ environment, "steps": options.steps, "warmup": WARMUP, results }, null, 4)}\n`);
    console.log(`\nThe results are in ${options.json}.`);
}
