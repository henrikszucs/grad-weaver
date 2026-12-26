// The ONNX import's ops of transformers, each on a file made by hand and compared with the same
// computation in plainer ONNX ops (MatMul, Transpose, ReduceSum, Softmax, Where): Einsum's products
// after transposes (batches, sums, "...", one operand), Trilu, Attention
// (causal, with a mask, a scale, three dimensions with its heads named), shapes computed at run
// time from the batch; LSTM, GRU and RNN against their equations, forward and reverse;
// GatherElements and ScatterElements' "add" against the same picks and sums in JavaScript, TopK
// against a sort in JavaScript; and what is refused by name.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { attribute, onnxFile } from "../../helpers/onnx-files.js";

const values = (count, scale) => Float32Array.from({ "length": count }, (_, index) => Math.sin(index * scale + 1) / 2);

// The predictions of a file of one output "y" on inputs { name: [values, shape] }.
async function predicted(build, inputs, outputDims, opset = 18) {
    const files = await onnxFile({
        opset,
        "inputs": Object.entries(inputs).map(([name, [, shape]]) => ({ name, "dtype": "float32", "dims": ["batch", ...shape.slice(1)] })),
        "outputs": [{ "name": "y", "dtype": "float32", "dims": outputDims }],
        build
    });
    const model = await gw.model.import(files["model.onnx"]);
    const tensors = Object.values(inputs).map(([data, shape]) => new gw.data.Tensor(data, shape));
    const given = await model.predict(tensors.length === 1 ? tensors[0] : tensors);
    const result = Array.isArray(given) ? given[0] : given;
    const numbers = [...await result.data()];
    [...tensors, result].forEach((tensor) => tensor.dispose());
    await model.dispose();
    return numbers;
}

const close = (actual, expected, what) => {
    assert.equal(actual.length, expected.length, what);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 1e-5, `${what}: ${value} for ${expected[index]}`));
};

test("Einsum: products after transposes, sums, \"...\" and one operand, as MatMul, Transpose and ReduceSum", async () => {
    const [a, b] = [values(2 * 3 * 4 * 5, 0.3), values(2 * 3 * 6 * 5, 0.7)];
    const inputs = { "a": [a, [2, 3, 4, 5]], "b": [b, [2, 3, 6, 5]] };
    const plain = await predicted((graph) => graph.node("MatMul", ["a", graph.node("Transpose", ["b"], { "perm": attribute.ints([0, 1, 3, 2]) })], {}, { "named": "y" }), inputs, ["batch", 3, 4, 6]);
    for (const equation of ["bhqd,bhkd->bhqk", "...qd,...kd->...qk"]) {
        close(await predicted((graph) => graph.node("Einsum", ["a", "b"], { "equation": attribute.string(equation) }, { "named": "y" }), inputs, ["batch", 3, 4, 6]), plain, equation);
    }
    // Rows and columns in another order than the operands', and a sum over two letters.
    const swapped = await predicted((graph) => graph.node("Transpose", [graph.node("MatMul", ["a", graph.node("Transpose", ["b"], { "perm": attribute.ints([0, 1, 3, 2]) })])], { "perm": attribute.ints([0, 3, 1, 2]) }, { "named": "y" }), inputs, ["batch", 6, 3, 4]);
    close(await predicted((graph) => graph.node("Einsum", ["a", "b"], { "equation": attribute.string("bhqd,bhkd->bkhq") }, { "named": "y" }), inputs, ["batch", 6, 3, 4]), swapped, "bhqd,bhkd->bkhq");
    const summed = await predicted((graph) => graph.node("ReduceSum", ["a", graph.int64([1, 3])], { "keepdims": attribute.int(0) }, { "named": "y" }), { "a": inputs.a }, ["batch", 4]);
    close(await predicted((graph) => graph.node("Einsum", ["a"], { "equation": attribute.string("bhqd->bq") }, { "named": "y" }), { "a": inputs.a }, ["batch", 4]), summed, "bhqd->bq");
    const files = await onnxFile({
        "inputs": [{ "name": "a", "dtype": "float32", "dims": ["batch", 3, 3] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch"] }],
        "build": (graph) => graph.node("Einsum", ["a"], { "equation": attribute.string("bii->b") }, { "named": "y" })
    });
    await assert.rejects(gw.model.import(files["model.onnx"]), /\(Einsum\) cannot be read as our ops: einsum takes a diagonal: a letter twice in one operand \("bii->b"\)/);
});

test("GatherElements and ScatterElements' \"add\": takeAlong and addAlong, indices counted from the end, shorter ones, and what is refused", async () => {
    const x = values(2 * 3 * 4, 0.37);
    // Indices made from x: -4 to 3 along an axis of 4, ONNX counting the negative ones from the end.
    const indicesOf = (graph, name = "x") => graph.node("Cast", [graph.node("Floor", [graph.node("Mul", [name, graph.constant(Float32Array.of(8), [], "float32")])])], { "to": attribute.int(7) });
    const at = (index) => Math.floor(x[index] * 8) + (Math.floor(x[index] * 8) < 0 ? 4 : 0);
    const picked = await predicted((graph) => graph.node("GatherElements", ["x", indicesOf(graph)], { "axis": attribute.int(-1) }, { "named": "y" }), { "x": [x, [2, 3, 4]] }, ["batch", 3, 4]);
    close(picked, Array.from(x, (_, index) => x[index - (index % 4) + at(index)]), "GatherElements");
    // Two indices of the last axis's four: GatherElements reads the first two along axis 1 alone.
    const short = await predicted((graph) => {
        const indices = graph.node("Slice", [indicesOf(graph), graph.int64([0]), graph.int64([2]), graph.int64([1])]);
        return graph.node("GatherElements", ["x", indices], { "axis": attribute.int(2) }, { "named": "y" });
    }, { "x": [x, [2, 3, 4]] }, ["batch", 2, 4]);
    close(short, picked.filter((_, index) => Math.floor(index / 4) % 3 < 2), "shorter indices");
    const scattered = await predicted((graph) => graph.node("ScatterElements", ["x", indicesOf(graph), "x"], { "axis": attribute.int(2), "reduction": attribute.string("add") }, { "named": "y" }), { "x": [x, [2, 3, 4]] }, ["batch", 3, 4]);
    const sums = Float32Array.from(x);
    x.forEach((value, index) => {
        sums[index - (index % 4) + at(index)] += value;
    });
    close(scattered, [...sums], "ScatterElements");
    for (const [attributes, refusal] of [[{}, /the reduction "none", where GradWeaver adds \("add"\) alone/], [{ "reduction": attribute.string("max") }, /the reduction "max"/]]) {
        const files = await onnxFile({
            "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 3, 4] }],
            "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 3, 4] }],
            "build": (graph) => graph.node("ScatterElements", ["x", indicesOf(graph), "x"], { "axis": attribute.int(2), ...attributes }, { "named": "y" })
        });
        await assert.rejects(gw.model.import(files["model.onnx"]), refusal);
    }
});

test("TopK: the k largest or smallest along an axis, their values and positions, and a k not known when imported refused", async () => {
    // Whole sixteenths, so that some tie: the earlier position comes first.
    const x = Float32Array.from(values(2 * 3 * 5, 0.53), (value) => Math.round(value * 16) / 16);
    // The k best of each row of five, values then positions, as floats.
    const bestOf = (k, largest) => Array.from({ "length": 6 }, (_, row) => {
        const own = Array.from(x.subarray(5 * row, 5 * row + 5));
        const order = own.map((_, position) => position).sort((a, b) => (largest ? own[b] - own[a] : own[a] - own[b]) || a - b).slice(0, k);
        return [...order.map((position) => own[position]), ...order];
    }).flat();
    // The values and positions of a TopK node, joined into one output "y".
    const joined = (graph, inputs, attributes) => {
        const [top, positions] = graph.node("TopK", inputs, attributes, { "outputs": 2 });
        return graph.node("Concat", [top, graph.node("Cast", [positions], { "to": attribute.int(1) })], { "axis": attribute.int(-1) }, { "named": "y" });
    };
    const inputs = { "x": [x, [2, 3, 5]] };
    close(await predicted((graph) => joined(graph, ["x", graph.int64([2])], {}), inputs, ["batch", 3, 4]), bestOf(2, true), "the 2 largest");
    close(await predicted((graph) => joined(graph, ["x", graph.int64([5])], { "largest": attribute.int(0), "sorted": attribute.int(0) }), inputs, ["batch", 3, 10]), bestOf(5, false), "all, the smallest");
    close(await predicted((graph) => joined(graph, ["x", graph.int64([3])], { "axis": attribute.int(2) }), inputs, ["batch", 3, 6]), bestOf(3, true), "along axis 2");
    // A k computed from the values, or the batch's size: known only when the model runs.
    const kOf = {
        "the values": (graph) => graph.node("Reshape", [graph.node("Cast", [graph.node("ReduceMax", ["x"], { "keepdims": attribute.int(0) })], { "to": attribute.int(7) }), graph.int64([1])]),
        "the batch": (graph) => graph.node("Shape", ["x"], { "start": attribute.int(0), "end": attribute.int(1) })
    };
    for (const [what, refusal] of [["the values", /needs its k known when the model is imported/], ["the batch", /takes the batch's size for its k/]]) {
        const files = await onnxFile({
            "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 3, 5] }],
            "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 3, 2] }],
            "build": (graph) => joined(graph, ["x", kOf[what](graph)], {})
        });
        await assert.rejects(gw.model.import(files["model.onnx"]), refusal, what);
    }
});

test("Trilu and Attention: causal, with a mask and a scale, in four dimensions and in three, as their parts", async () => {
    const [q, k, v] = [values(2 * 2 * 4 * 8, 0.3), values(2 * 2 * 4 * 8, 0.5), values(2 * 2 * 4 * 8, 0.9)];
    const inputs = { "q": [q, [2, 2, 4, 8]], "k": [k, [2, 2, 4, 8]], "v": [v, [2, 2, 4, 8]] };
    const dims = ["batch", 2, 4, 8];
    // softmax(q k^T * scale, masked to the lower triangle) v, in plain ops.
    const parts = (scale) => (graph) => {
        const scores = graph.node("Mul", [graph.node("MatMul", ["q", graph.node("Transpose", ["k"], { "perm": attribute.ints([0, 1, 3, 2]) })]), graph.constant(new Float32Array([scale]), [], "float32")]);
        const lower = graph.node("Cast", [graph.node("Trilu", [graph.constant(new Float32Array(16).fill(1), [4, 4], "float32")], { "upper": attribute.int(0) })], { "to": attribute.int(9) });
        const masked = graph.node("Where", [lower, scores, graph.constant(new Float32Array([-Infinity]), [], "float32")]);
        graph.node("MatMul", [graph.node("Softmax", [masked], { "axis": attribute.int(-1) }), "v"], {}, { "named": "y" });
    };
    const expected = await predicted(parts(1 / Math.sqrt(8)), inputs, dims);
    close(await predicted((graph) => graph.node("Attention", ["q", "k", "v"], { "is_causal": attribute.int(1) }, { "named": "y" }), inputs, dims, 23), expected, "causal");
    const mask = (graph) => graph.node("Cast", [graph.node("Trilu", [graph.constant(new Float32Array(16).fill(1), [4, 4], "float32")], { "upper": attribute.int(0) })], { "to": attribute.int(9) });
    close(await predicted((graph) => graph.node("Attention", ["q", "k", "v", mask(graph)], {}, { "named": "y" }), inputs, dims, 23), expected, "a mask");
    close(await predicted((graph) => graph.node("Attention", ["q", "k", "v"], { "is_causal": attribute.int(1), "scale": attribute.float(0.25) }, { "named": "y" }), inputs, dims, 23), await predicted(parts(0.25), inputs, dims), "a scale");
    // Three dimensions, the heads named: [batch, steps, heads * size].
    const flat = (data) => {
        const result = new Float32Array(data.length);
        data.forEach((value, index) => {
            const [sample, head, step, at] = [Math.floor(index / 64), Math.floor(index / 32) % 2, Math.floor(index / 8) % 4, index % 8];
            result[sample * 64 + step * 16 + head * 8 + at] = value;
        });
        return result;
    };
    const three = Object.fromEntries(Object.entries(inputs).map(([name, [data]]) => [name, [flat(data), [2, 4, 16]]]));
    const heads = { "is_causal": attribute.int(1), "q_num_heads": attribute.int(2), "kv_num_heads": attribute.int(2) };
    close(await predicted((graph) => graph.node("Attention", ["q", "k", "v"], heads, { "named": "y" }), three, ["batch", 4, 16], 23), [...flat(Float32Array.from(expected))], "three dimensions");
});

test("shapes computed from the batch when the model runs: Shape, Gather, Concat, Expand, ConstantOfShape", async () => {
    const x = values(3 * 4, 0.4);
    // y = x + ones of x's shape, the shape computed from x: [batch, 4] made of Shape and Concat.
    const y = await predicted((graph) => {
        const batch = graph.node("Gather", [graph.node("Shape", ["x"]), graph.int64([0], true)], { "axis": attribute.int(0) });
        const shape = graph.node("Concat", [graph.node("Unsqueeze", [batch, graph.int64([0])]), graph.int64([4])], { "axis": attribute.int(0) });
        const ones = graph.node("ConstantOfShape", [shape], { "value": attribute.tensor({ "shape": [1], "dtype": "float32", "values": new Float32Array([1]) }) });
        const expanded = graph.node("Expand", [graph.constant(new Float32Array([0, 1, 2, 3]), [4], "float32"), shape]);
        graph.node("Add", [graph.node("Add", ["x", ones]), expanded], {}, { "named": "y" });
    }, { "x": [x, [3, 4]] }, ["batch", 4]);
    close(y, [...x].map((value, index) => value + 1 + index % 4), "x + 1 + [0, 1, 2, 3]");
});

// ONNX's recurrent equations, step by step in float64: the gates of x W^T + h R^T + biases.
function recurrentReference(kind, x, w, r, b, { steps, batch, width, hidden, linearBeforeReset = 0 }) {
    const count = { "LSTM": 4, "GRU": 3, "RNN": 1 }[kind];
    const sigmoid = (v) => 1 / (1 + Math.exp(-v));
    const product = (row, matrix, gate, columns, offset = 0) => Array.from({ "length": hidden }, (_, unit) => row.reduce((sum, value, k) => sum + value * matrix[(gate * hidden + unit) * columns + k], 0) + b[offset + gate * hidden + unit]);
    const states = Array.from({ "length": batch }, () => ({ "h": new Array(hidden).fill(0), "c": new Array(hidden).fill(0) }));
    for (let t = 0; t < steps; t++) {
        states.forEach((state, sample) => {
            const xt = Array.from(x.subarray((t * batch + sample) * width, (t * batch + sample + 1) * width));
            const xs = Array.from({ "length": count }, (_, gate) => product(xt, w, gate, width));
            const hs = Array.from({ "length": count }, (_, gate) => product(state.h, r, gate, hidden, count * hidden));
            if (kind === "RNN") {
                state.h = xs[0].map((value, unit) => Math.tanh(value + hs[0][unit]));
            } else if (kind === "LSTM") {
                const [i, o, f, g] = [0, 1, 2, 3].map((gate) => xs[gate].map((value, unit) => value + hs[gate][unit]));
                state.c = state.c.map((value, unit) => sigmoid(f[unit]) * value + sigmoid(i[unit]) * Math.tanh(g[unit]));
                state.h = state.c.map((value, unit) => sigmoid(o[unit]) * Math.tanh(value));
            } else {
                const z = xs[0].map((value, unit) => sigmoid(value + hs[0][unit]));
                const reset = xs[1].map((value, unit) => sigmoid(value + hs[1][unit]));
                const resetState = state.h.map((value, unit) => reset[unit] * value);
                const candidate = linearBeforeReset ? xs[2].map((value, unit) => Math.tanh(value + reset[unit] * hs[2][unit])) : xs[2].map((value, unit) => Math.tanh(value + product(resetState, r, 2, hidden, 3 * hidden)[unit]));
                state.h = state.h.map((value, unit) => (1 - z[unit]) * candidate[unit] + z[unit] * value);
            }
        });
    }
    return states.flatMap((state) => state.h);
}

test("LSTM, GRU (with linear_before_reset and without) and RNN, forward and reverse, as their equations", async () => {
    const dims = { "steps": 3, "batch": 2, "width": 3, "hidden": 2 };
    const x = values(18, 0.9);
    for (const [kind, extra] of [["RNN", {}], ["LSTM", {}], ["GRU", { "linear_before_reset": attribute.int(1) }], ["GRU", {}]]) {
        const count = { "LSTM": 4, "GRU": 3, "RNN": 1 }[kind];
        const [w, r, b] = [values(count * 2 * 3, 0.4), values(count * 2 * 2, 0.6), values(count * 4, 1.3)];
        // Y_h, forward and reverse (as forward over the steps in reverse order).
        const reversedSteps = Float32Array.from({ "length": 18 }, (_, index) => x[(2 - Math.floor(index / 6)) * 6 + index % 6]);
        for (const direction of ["forward", "reverse"]) {
            const expected = recurrentReference(kind, direction === "forward" ? x : reversedSteps, w, r, b, { ...dims, "linearBeforeReset": extra.linear_before_reset ? 1 : 0 });
            // The model's input has the batch first, [batch, steps, width]: a Transpose makes it ONNX's [steps, batch, width].
            const files = await onnxFile({
                "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 3, 3] }],
                "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 1, 2] }],
                "build": (graph) => {
                    const flipped = graph.node("Transpose", ["x"], { "perm": attribute.ints([1, 0, 2]) });
                    const [, state] = graph.node(kind, [flipped, graph.variable("w", [1, count * 2, 3], "float32", async () => w), graph.variable("r", [1, count * 2, 2], "float32", async () => r), graph.variable("b", [1, count * 4], "float32", async () => b)],
                        { "hidden_size": attribute.int(2), "direction": attribute.string(direction), ...extra }, { "outputs": kind === "LSTM" ? 3 : 2 });
                    graph.node("Transpose", [state], { "perm": attribute.ints([1, 0, 2]) }, { "named": "y" });
                }
            });
            const model = await gw.model.import(files["model.onnx"]);
            const batchFirst = Float32Array.from({ "length": 18 }, (_, index) => x[(Math.floor(index / 3) % 3 * 2 + Math.floor(index / 9)) * 3 + index % 3]);
            const input = new gw.data.Tensor(batchFirst, [2, 3, 3]);
            const result = await model.predict(input);
            close([...await result.data()], expected, `${kind} ${direction}${extra.linear_before_reset ? ", linear before reset" : ""}`);
            [input, result].forEach((tensor) => tensor.dispose());
            await model.dispose();
        }
    }
    const refused = await onnxFile({
        "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 3, 3] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 3, 1, 2] }],
        "build": (graph) => graph.node("LSTM", ["x", graph.variable("w", [1, 8, 3], "float32", async () => values(24, 1)), graph.variable("r", [1, 8, 2], "float32", async () => values(16, 1))],
            { "hidden_size": attribute.int(2), "layout": attribute.int(1), "clip": attribute.float(3) }, { "named": "y" })
    });
    await assert.rejects(gw.model.import(refused["model.onnx"]), /clips its cells \(clip\), which is not read/);
});
