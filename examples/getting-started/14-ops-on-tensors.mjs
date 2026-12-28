// Run it:  node examples/getting-started/14-ops-on-tensors.mjs
//
// Ops on tensors, outside a model: the ops that layers are written with (the op builder), run on
// tensors that hold values. gw.ops.eager has each of them, resolving to its result: for a few ops
// at a time, such as preparing data or a look at values. A Computation (gw.ops.Computation) is a
// function of many ops, compiled once for the shapes it is given and then run again and again: one
// step, its ops fused as a model's are, its tensors left where they are between runs. Both run
// where their tensors are: on the CPU for tensors on the host, on a GPU for tensors there.

import gw from "gradweaver";

const { eager, Computation } = gw.ops;
const { Tensor } = gw.data;

const rounded = (values) => Array.from(values, (value) => Number(value.toFixed(2)));

// --- Eager ops ----------------------------------------------------------------------------------

// Five flowers of the iris dataset: the length and the width of a sepal and of a petal, in cm.
using flowers = new Tensor([
    5.1, 3.5, 1.4, 0.2,
    7.0, 3.2, 4.7, 1.4,
    6.3, 3.3, 6.0, 2.5,
    4.9, 3.0, 1.4, 0.2,
    6.4, 3.2, 4.5, 1.5
], [5, 4]);

// Each column brought to a mean of 0 and a standard deviation of 1, as data often is before a
// network sees it. An eager op takes what the builder's op of the same name takes: tensors where a
// layer's call() has symbolic tensors, and its options (here the axes, and keepDims, so that the
// mean broadcasts over the rows). It resolves to a tensor, which `using` frees at the end of the
// module, as any tensor (or call its dispose()). A number stands where a tensor would, as in a
// layer: 1e-6 keeps a column of one value from a division by 0.
using mean = await eager.reduceMean(flowers, [0], true);
using variance = await eager.variance(flowers, [0], true);
using spread = await eager.add(variance, 1e-6);
using deviation = await eager.sqrt(spread);
using centered = await eager.sub(flowers, mean);
using scaled = await eager.div(centered, deviation);
console.log("The means of the columns:", rounded(await mean.data()));
console.log("The first flower, scaled:", rounded((await scaled.data()).subarray(0, 4)));

// An op of several results resolves to an array: the table's four columns, a tensor each.
const columns = await eager.split(flowers, 4, 1);
const [, , petalLength, petalWidth] = columns;
using area = await eager.mul(petalLength, petalWidth);
console.log("The petals' length times width, in cm²:", rounded(await area.data()));
columns.forEach((column) => column.dispose());

// --- A Computation ------------------------------------------------------------------------------

// A resource of the fastest backend here: a GPU where there is one, else the CPU.
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;

// The Mandelbrot set: the points c of the plane for which z -> z² + c, from z = 0, stays within 2
// of 0. Each point of a grid is followed for 50 steps, a step being one run of a Computation of a
// dozen ops. call() is written as a layer's: the op builder, then a symbolic tensor for each input
// of run(), a number given there among them (`limit`, fed at each run: numbers that change compile
// nothing). It returns the next z, and how many steps each point has stayed within 2; a point that
// leaves stops where it was, so that no value grows without end.
const iterate = new Computation({
    "call": (ops, re, im, cRe, cIm, count, limit) => {
        const nextRe = ops.add(ops.sub(ops.square(re), ops.square(im)), cRe);
        const nextIm = ops.add(ops.mul(ops.mul(re, im), 2), cIm);
        const inside = ops.lessEqual(ops.add(ops.square(nextRe), ops.square(nextIm)), limit);
        return [ops.select(inside, nextRe, re), ops.select(inside, nextIm, im), ops.add(count, ops.cast(inside, "float32"))];
    },
    // Where it runs; tensors on the host are moved there. Without it, it runs where its tensors are.
    resource
});

const [WIDTH, HEIGHT, STEPS] = [72, 24, 50];
const points = [new Float32Array(WIDTH * HEIGHT), new Float32Array(WIDTH * HEIGHT)];
for (let row = 0; row < HEIGHT; row++) {
    for (let column = 0; column < WIDTH; column++) {
        points[0][row * WIDTH + column] = -2.1 + 2.8 * column / (WIDTH - 1);
        points[1][row * WIDTH + column] = -1.2 + 2.4 * row / (HEIGHT - 1);
    }
}
// The tensors are put on the resource once (to() copies them there; on the CPU they stay on the
// host), and stay there: each run's results are the next run's inputs, and nothing is read back
// until the end.
async function onResource(values) {
    using host = new Tensor(values, [HEIGHT, WIDTH]);
    // Awaited here, so that `host` is freed once it is copied.
    return await host.to(resource);
}
const [cRe, cIm] = await Promise.all(points.map(onResource));
let [re, im, count] = await Promise.all([0, 1, 2].map(() => onResource(new Float32Array(WIDTH * HEIGHT))));
const started = performance.now();
for (let step = 0; step < STEPS; step++) {
    const next = await iterate.run([re, im, cRe, cIm, count, 4]);
    // The step before's tensors are not needed any more: freed now, not when they are collected.
    [re, im, count].forEach((tensor) => tensor.dispose());
    [re, im, count] = next;
}
const counts = await count.data();
console.log(`\n${STEPS} runs of the Computation on "${backend}" in ${(performance.now() - started).toFixed(0)} ms (the first compiles it):\n`);
const SHADES = " .:-=+*#%@";
for (let row = 0; row < HEIGHT; row++) {
    const line = Array.from(counts.subarray(row * WIDTH, (row + 1) * WIDTH), (steps) => SHADES[Math.floor(steps / STEPS * (SHADES.length - 1))]);
    console.log(line.join(""));
}

// Eager ops on the results, where they are: only the one number at the end is read back. In a
// block, so that its tensors are freed at its end, before the resource is removed.
{
    using stayed = await eager.equal(count, STEPS);
    using ones = await eager.cast(stayed, "float32");
    using share = await eager.reduceMean(ones);
    console.log(`\n${((await share.data())[0] * 100).toFixed(1)}% of the points stayed within 2 for ${STEPS} steps`);
}

// The steps are kept for the next calls of the same shapes: a Computation's until its dispose(),
// the eager ops' in a cache that clear() empties. Removing the resource lets go of its steps too.
[re, im, count, cRe, cIm].forEach((tensor) => tensor.dispose());
iterate.dispose();
eager.clear();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
