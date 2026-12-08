// Run it:  node examples/getting-started/07-custom-ops.mjs
//
// Ops of one's own, and how a plugin makes models faster without changing them: an op made of
// other ops, an op computed in JavaScript, a kernel for a backend, and a rewrite rule that puts an
// op in place of the ops it is made of. Layers rarely need this (02-custom-layers.mjs writes them
// with the built-in ops); it is for what those cannot express, and for plugins.

import gw from "gradweaver";

// An op made of other ops (composite): the inverse square root unit, isru(x) = x / sqrt(1 + x^2).
// The decomposition is what it computes, so it runs on every backend, and its gradient is the
// decomposition's.
gw.ops.define({
    "name": "isru",
    "inputs": ["x"],
    "shape": ([x]) => x,
    "dtype": ([x]) => x,
    "decompose": (ops, [x]) => ops.div(x, ops.sqrt(ops.add(ops.mul(x, x), 1)))
});

// An op computed in JavaScript (primitive): asinh(x), the inverse hyperbolic sine, with Math.asinh,
// which no op has. Its reference kernel is what it computes, and runs on the "js" and "wasm"
// backends; its gradient rule says how to train through it: the gradient over sqrt(1 + x^2).
gw.ops.define({
    "name": "asinh",
    "inputs": ["x"],
    "shape": ([x]) => x,
    "dtype": ([x]) => x,
    "reference": ([x], attrs, output) => {
        // output.data is the array to write into; where there is none, a copy of x has its kind.
        const values = output.data ?? x.data.slice();
        x.data.forEach((value, i) => {
            values[i] = Math.asinh(value);
        });
        return values;
    },
    "grad": (ops, [x], outputs, [gradient]) => [ops.div(gradient, ops.sqrt(ops.add(ops.mul(x, x), 1)))]
});

// The op builder has them as methods, so activations, layers and losses use them like any other.
// (Its type does not know them: TypeScript code declares them on ops.OpBuilder, see ops.define in
// the declarations; here `ops` is marked "any" for the editor.)
gw.activations.define("isru", (x, /** @type {any} */ ops) => ops.isru(x));
gw.activations.define("asinh", (x, /** @type {any} */ ops) => ops.asinh(x));

// What a plugin does: the mean of the squares over some axes, which MeanSquaredError computes, as
// one op. Its decomposition is reduceMean(x * x), what it computes everywhere.
gw.ops.define({
    "name": "meanSquare",
    "inputs": ["x"],
    "attrs": { "axes": { "type": "ints", "default": null }, "keepDims": { "type": "bool", "default": false } },
    "args": ["axes", "keepDims"],
    "shape": ([x], { axes, keepDims }) => x.flatMap((size, axis) => {
        const reduced = axes === null || axes.includes(axis) || axes.includes(axis - x.length);
        return reduced ? (keepDims ? [1] : []) : [size];
    }),
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { axes, keepDims }) => ops.reduceMean(ops.mul(x, x), axes, keepDims)
});

// A kernel for it on the "js" backend (and so on "wasm"), in one pass, without the array of the
// squares in between, for float32. It gives the decomposition's results bit for bit: each square
// rounded to float32 as mul stores it, summed in doubles in the order of x, as reduceMean sums, and
// the mean rounded once. Its "dtypes" say so: it stores and calculates in float32 and sums in
// float64, which model.plan() shows. A kernel of a composite op takes every node of its dtypes (no
// "supports" limits), or the op stays its decomposition. Kernel selection takes the lowest cost.
gw.backend.registerKernel({
    "op": "meanSquare",
    "backend": "js",
    "name": "example.meanSquare.loop",
    "interfaceVersion": gw.backend.interfaceVersion,
    "dtypes": [{ "storage": "float32", "accumulate": "float64" }],
    "cost": () => 0.1,
    "create": ({ attrs, inputs: [x] }) => {
        // Each element's result: its index along the axes that are kept, worked out once.
        const rank = x.shape.length;
        const reduced = (axis) => attrs.axes === null || attrs.axes.includes(axis) || attrs.axes.includes(axis - rank);
        const steps = [];
        for (let axis = rank - 1, step = 1; axis >= 0; axis--) {
            steps[axis] = reduced(axis) ? 0 : step;
            step *= reduced(axis) ? 1 : x.shape[axis];
        }
        const resultOf = Int32Array.from({ "length": x.shape.reduce((a, b) => a * b, 1) }, (_, i) => {
            let result = 0;
            for (let axis = rank - 1, rest = i; axis >= 0; axis--) {
                result += (rest % x.shape[axis]) * steps[axis];
                rest = Math.floor(rest / x.shape[axis]);
            }
            return result;
        });
        return {
            "run": ([values], output) => {
                const sums = new Float64Array(output.data.length);
                values.data.forEach((value, i) => {
                    sums[resultOf[i]] += Math.fround(value * value);
                });
                const count = values.data.length / output.data.length;
                sums.forEach((sum, result) => {
                    output.data[result] = sum / count;
                });
                return output.data;
            }
        };
    }
});

// A rewrite rule: wherever a model computes reduceMean(d * d), meanSquare takes the place of the
// two ops, so that its kernel runs: in every model that uses MeanSquaredError, unchanged. The rule
// reads the compiled program backwards from a reduceMean.
gw.compiler.registerRewrite({
    "name": "example.meanSquare",
    "replacement": "meanSquare",
    "match": (mean, view) => {
        const square = mean.op === "reduceMean" ? view.producer(mean.inputs[0]) : undefined;
        if (square?.op !== "mul" || square.inputs[0] !== square.inputs[1]) {
            return null;
        }
        return { "nodes": [square, mean], "inputs": [square.inputs[0]], "attrs": mean.attrs };
    }
});

// Made-up data: a smooth function of four numbers, the same on every run.
const samples = Array.from({ "length": 512 }, (_, i) => {
    const x = [0, 1, 2, 3].map((k) => 2 * Math.sin(i * 1.7 + k * 2.3));
    return { x, "y": [Math.tanh(x[0] - x[1]) + 0.5 * x[2] * x[3]] };
});
const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [4]), "y": new gw.data.Tensor(y, [1]) }), { "batch": 32 });
dataset.add(...samples);

const input = new gw.layers.Input({ "shape": [4] });
const first = new gw.layers.Dense({ "units": 32, "activation": "isru", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
const second = new gw.layers.Dense({ "units": 16, "activation": "asinh", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(first);
const output = new gw.layers.Dense({ "units": 1 }).connect(second);
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
});
const logs = await model.fit(dataset, { "epochs": 5 });
console.log(`Loss after 5 epochs: ${logs[logs.length - 1].losses.train[0].toFixed(4)}`);

// model.plan() shows which kernel runs each op of the training step: isru as its decomposition
// (its mul, add, sqrt and div fused with the ops around them into generated code), asinh with its
// reference kernel, and the loss's reduceMean(d * d) as meanSquare, with the plugin's kernel,
// which sums in float64.
for (const node of model.plan().nodes) {
    if (node.op === "asinh" || (node.op.includes("sqrt, div") && node.layer.startsWith("dense"))) {
        console.log(`${node.op}: ${node.kernel}`);
    }
    if (node.op === "meanSquare") {
        console.log(`${node.op}: ${node.kernel}, in ${node.computeDType}, summed in ${node.accumulateDType}`);
    }
}
await model.dispose();
