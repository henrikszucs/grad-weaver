// A benchmark of workloads.mjs in GradWeaver: its model, and how fast it trains on a resource.
// compare.mjs times the other frameworks the same way (reference.py, tfjs.mjs): WARMUP steps
// that are not timed, then `runs` timed passes over the other steps, whose median counts.

import { WARMUP, resultOf } from "./workloads.mjs";

// The model of a benchmark for `samples` (see samplesOf()), on `resource`; `compile` its compile
// options, if any (browser-profile.mjs forces kernels with them); `optimizer` in place of the
// benchmark's own, if given (optimizers.mjs). `resource` may be a list of resources, and `more`
// holds further options of gw.model.create() (distributed.mjs: `distribution`).
export async function modelOf(gw, benchmark, samples, resource, compile = undefined, optimizer = undefined, more = {}) {
    const resources = Array.isArray(resource) ? resource : [resource];
    const { layers } = gw;
    if (benchmark.transformer) {
        const { context, width, heads, blocks } = benchmark.transformer;
        const input = new layers.Input({ "shape": [context], "dtype": "int32" });
        let x = new layers.PositionEmbedding().connect(new layers.Embedding({ "inputDim": samples.outputs, "outputDim": width }).connect(input));
        for (let block = 0; block < blocks; block++) {
            const attended = new layers.MultiHeadAttention({ heads, "keyDim": width / heads, "causal": true }).connect(new layers.LayerNormalization().connect(x));
            x = new layers.Add().connect(x, attended);
            const hidden = new layers.Dense({ "units": 4 * width, "activation": "gelu" }).connect(new layers.LayerNormalization().connect(x));
            x = new layers.Add().connect(x, new layers.Dense({ "units": width }).connect(hidden));
        }
        const scores = new layers.Dense({ "units": samples.outputs }).connect(new layers.LayerNormalization().connect(x));
        return gw.model.create({
            "inputs": [input],
            "outputs": [scores],
            "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
            "optimizer": optimizer ?? new gw.optimizers.AdamW({ "learningRate": 0.003 }),
            resources,
            ...(compile ? { compile } : {}),
            ...more
        });
    }
    const input = new layers.Input({ "shape": samples.shape });
    let last = input;
    for (const filters of benchmark.filters ?? []) {
        last = new layers.Conv2D({ filters, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(last);
        last = new layers.MaxPooling2D().connect(last);
    }
    if (benchmark.filters) {
        last = new layers.Flatten().connect(last);
    }
    for (const units of benchmark.hidden) {
        last = new layers.Dense({ units, "activation": "relu" }).connect(last);
    }
    const output = new layers.Dense({ "units": samples.outputs }).connect(last);
    return gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [samples.kind === "regression" ? new gw.losses.MeanSquaredError() : new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": optimizer ?? new gw.optimizers.Adam({ "learningRate": 0.001 }),
        resources,
        ...(compile ? { compile } : {}),
        ...more
    });
}

// The median of some numbers.
export function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

// The datasets of `steps` steps of a benchmark: the first WARMUP steps', and the others'.
export function trainingSets(gw, benchmark, samples, steps) {
    const ints = samples.kind === "tokens" ? { "dtype": "int32" } : {};
    const datasets = [0, 1].map(() => new gw.data.Dataset(async ({ x, y }) => ({
        "x": new gw.data.Tensor(x, samples.shape, ints),
        "y": new gw.data.Tensor(y, samples.kind === "tokens" ? samples.shape : [samples.outputs], ints)
    }), { "batch": benchmark.batch, "shuffle": true }));
    samples.train(steps * benchmark.batch).forEach((sample, index) => {
        datasets[index < WARMUP * benchmark.batch ? 0 : 1].add(sample);
    });
    return datasets;
}

/**
 * Trains a benchmark on a resource for `steps` steps: WARMUP of them first, which compile kernels
 * and plan memory and are not timed, then the others, timed, `runs` times over; with `optimizer`
 * in place of the benchmark's own, if given. Returns { msPerStep (the median of the runs),
 * samplesPerSecond, peakMemory (planned, of a training step), result (on the test samples
 * afterwards, see resultOf()) }.
 */
export async function measure(gw, benchmark, samples, resource, { steps, runs = 1, optimizer = undefined }) {
    const model = await modelOf(gw, benchmark, samples, resource, undefined, optimizer);
    try {
        // Neither fit() has a callback after every batch, which would make each step wait for its
        // loss before the next one starts (on a GPU, steps follow each other without waiting, as
        // in a fit() without one).
        const datasets = trainingSets(gw, benchmark, samples, steps);
        await model.fit(datasets[0], { "epochs": 1 });
        const times = [];
        for (let run = 0; run < runs; run++) {
            const start = performance.now();
            await model.fit(datasets[1], { "epochs": 1 });
            times.push((performance.now() - start) / (steps - WARMUP));
        }
        const msPerStep = median(times);
        const { peakMemory } = model.plan();

        // How well it does on the test samples.
        const size = samples.shape.reduce((a, b) => a * b, 1);
        const values = samples.kind === "tokens" ? new Int32Array(samples.test.length * size) : new Float32Array(samples.test.length * size);
        samples.test.forEach(({ x }, index) => values.set(x, index * size));
        const batch = new gw.data.Tensor(values, [samples.test.length, ...samples.shape], samples.kind === "tokens" ? { "dtype": "int32" } : {});
        const predicted = await model.predict(batch);
        const answers = await predicted.data();
        batch.dispose();
        predicted.dispose();
        return { msPerStep, "samplesPerSecond": benchmark.batch / msPerStep * 1000, peakMemory, "result": resultOf(samples, answers) };
    } finally {
        await model.dispose();
    }
}
