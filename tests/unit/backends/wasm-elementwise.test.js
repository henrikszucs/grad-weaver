// The "wasm" backend's generated code (backend/wasm/emit.js): a fused group of float32 and bool
// values becomes a WebAssembly function that computes four elements at a time in f32x4 lanes, and
// the others one at a time, bit for bit as the interpreter, -0 and NaN included. Its inputs may
// broadcast, read in each of the generator's ways (elementwise-operands.js); its elements are
// shared by the device's threads; groups of other values run as "js"'s generated JavaScript.

import assert from "node:assert/strict";
import { test } from "node:test";
import { splitEveryJob } from "../../../src/backend/cpu/threads/run.js";
import { operandOf } from "../../../src/backend/wasm/elementwise-operands.js";
import { OPS } from "../../../src/backend/wasm/elementwise-text.js";
import wasm from "../../../src/backend/wasm/index.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues, newGraph, sizeOf, untilWorkersCompute } from "../../helpers/helpers.js";

const device = await wasm.createDevice({ "resource": "wasm-elementwise" });
// Three threads, which share every job however small, so that the cases' chunks split unevenly.
const threaded = await wasm.createDevice({ "resource": "wasm-elementwise-threads", "options": { "threads": 3 } });
splitEveryJob(threaded.pool);

// NaN, zeros of both signs, infinities, subnormals, halves that round to even, the largest float32
// and values whose exp overflows or underflows; then others.
const EDGES = [NaN, -0, 0, Infinity, -Infinity, 1e-40, -1e-40, 0.5, -0.5, 1.5, 2.5, -2.5, 1, -1, 3.4e38, 88.8, -104];
const numbers = (count, seed) => Array.from({ "length": count }, (_, i) => (i < 2 * EDGES.length ? EDGES[(i * seed) % EDGES.length] : Math.sin(i * seed) * 4));
const flags = (count, seed) => Array.from({ "length": count }, (_, i) => ((i * seed) % 3 === 0 ? 1 : 0));

// Feeds for inputs { name: [shape, dtype] }: numbers, or flags for bools.
function feedsOf(inputs) {
    return Object.entries(inputs).map(([name, [shape, dtype = "float32"]], k) => {
        const values = dtype === "bool" ? flags(sizeOf(shape), k + 2) : numbers(sizeOf(shape), 2 * k + 3);
        return [name, new Tensor(values, shape, { dtype })];
    });
}

/**
 * Runs `fetches` with the interpreter and on `on`, checks them bit for bit, and that `kernel` runs
 * every node of the plan. On the threaded device, until its workers have computed some of it.
 */
function check(on, graph, fetches, inputs, kernel, what) {
    const feeds = Object.fromEntries(feedsOf(inputs));
    const expected = run(graph, { feeds, fetches });
    const executable = new Executable(graph, { fetches }, { "backend": "wasm", "device": on });
    assert.deepEqual([...new Set(executable.plan().nodes.map((node) => node.kernel))], [kernel], what);
    const once = (round) => {
        const actual = executable.run({ feeds });
        actual.forEach((tensor, index) => assertSameValues(tensor[VALUES], expected[index][VALUES], `${what}, fetch ${index}, run ${round}`));
        actual.forEach((tensor) => tensor.dispose());
    };
    if (on === threaded) {
        untilWorkersCompute(on, once, what);
    } else {
        once(0);
    }
    [...expected, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    executable.dispose();
}

// Each op of the generator (elementwise-text.js OPS) on float32 x and y and a bool m.
const CASES = {
    "add": (ops, { x, y }) => ops.add(x, y),
    "sub": (ops, { x, y }) => ops.sub(x, y),
    "mul": (ops, { x, y }) => ops.mul(x, y),
    "div": (ops, { x, y }) => ops.div(x, y),
    "maximum": (ops, { x, y }) => ops.maximum(x, y),
    "minimum": (ops, { x, y }) => ops.minimum(x, y),
    "neg": (ops, { x }) => ops.neg(x),
    "abs": (ops, { x }) => ops.abs(x),
    "sqrt": (ops, { x }) => ops.sqrt(x),
    "floor": (ops, { x }) => ops.floor(x),
    "ceil": (ops, { x }) => ops.ceil(x),
    "round": (ops, { x }) => ops.round(x),
    "relu": (ops, { x }) => ops.relu(x),
    "sign": (ops, { x }) => ops.sign(x),
    "exp": (ops, { x }) => ops.exp(x),
    "log": (ops, { x }) => ops.log(x),
    "tanh": (ops, { x }) => ops.tanh(x),
    "sin": (ops, { x }) => ops.sin(x),
    "cos": (ops, { x }) => ops.cos(x),
    "log1p": (ops, { x }) => ops.log1p(x),
    "expm1": (ops, { x }) => ops.expm1(x),
    "pow": (ops, { x, y }) => ops.pow(x, y),
    "erf": (ops, { x }) => ops.erf(x),
    "sigmoid": (ops, { x }) => ops.sigmoid(x),
    // y as the scale, the offset and the mean, and x's absolute value as the spread.
    "normalizeWith": (ops, { x, y }) => ops.normalizeWith(x, y, y, y, ops.abs(x), [0]),
    "greater": (ops, { x, y }) => ops.greater(x, y),
    "equal": (ops, { x, y }) => ops.equal(x, ops.round(y)),
    "isNaN": (ops, { x }) => ops.isNaN(x),
    "isFinite": (ops, { x }) => ops.isFinite(x),
    "logicalAnd": (ops, { x, m }) => ops.logicalAnd(m, ops.greater(x, 0)),
    "logicalOr": (ops, { x, m }) => ops.logicalOr(ops.isNaN(x), m),
    "logicalNot": (ops, { m }) => ops.logicalNot(m),
    "select": (ops, { x, y, m }) => ops.select(m, x, y),
    "cast": (ops, { x, m }) => ops.add(ops.cast(ops.cast(x, "bool"), "float32"), ops.cast(m, "float32"))
};

test("every op it takes, on float32 and bool values, bit for bit as the interpreter, for every count of elements left over", () => {
    assert.deepEqual(Object.keys(CASES).sort(), Object.keys(OPS).sort(), "a case for each op");
    for (const count of [1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 1003]) {
        const { graph, ops } = newGraph();
        const values = { "x": ops.input("x", [count]), "y": ops.input("y", [count]), "m": ops.input("m", [count], "bool") };
        // One group for each op, and one of all of them: a function with many results.
        const fetches = Object.values(CASES).map((make) => make(ops, values));
        const inputs = { "x": [[count]], "y": [[count]], "m": [[count], "bool"] };
        for (const [name, make] of Object.entries(CASES)) {
            const single = newGraph();
            const own = { "x": single.ops.input("x", [count]), "y": single.ops.input("y", [count]), "m": single.ops.input("m", [count], "bool") };
            check(device, single.graph, [make(single.ops, own)], inputs, "wasm.generated", `${name} of ${count}`);
        }
        check(device, graph, fetches, inputs, "wasm.generated", `all of ${count}`);
    }
});

test("inputs that broadcast are read four at a time where four are next to each other or the same, one lane at a time elsewhere", () => {
    const kinds = new Set();
    for (const [B, T, C] of [[4, 7, 8], [3, 5, 5], [2, 1, 4], [1, 1, 1], [16, 33, 132]]) {
        const { graph, ops } = newGraph();
        const inputs = {
            "x": [[B, T, C]], "tc": [[T, C]], "t1": [[B, T, 1]], "c": [[C]], "b1c": [[B, 1, C]], "b11": [[B, 1, 1]], "one": [[]],
            "m": [[T, C], "bool"], "mc": [[B, 1, C], "bool"]
        };
        for (const [shape, dtype] of Object.values(inputs)) {
            const operand = operandOf(shape, dtype ?? "float32", [B, T, C]);
            kinds.add(operand.kind === "broadcast" ? operand.fours : operand.kind);
        }
        const v = Object.fromEntries(Object.entries(inputs).map(([name, [shape, dtype]]) => [name, ops.input(name, shape, dtype)]));
        const fetches = [
            ops.add(v.x, v.tc),
            // Layer normalization's arithmetic: a mean and a variance for each row, a scale and an offset for each channel.
            ops.add(ops.mul(ops.div(ops.sub(v.x, v.t1), ops.sqrt(ops.add(v.t1, 1e-5))), v.c), v.b1c),
            ops.mul(ops.add(ops.mul(v.x, v.b11), v.one), ops.exp(ops.sub(v.x, v.t1))),
            ops.select(v.m, v.x, ops.mul(v.tc, 2)),
            ops.logicalAnd(v.mc, ops.greater(v.x, v.c)),
            ops.cast(ops.logicalOr(v.m, v.mc), "float32"),
            ops.select(v.mc, ops.tanh(v.tc), ops.relu(v.t1))
        ];
        check(device, graph, fetches, inputs, "wasm.generated", `${B}x${T}x${C}`);
    }
    assert.deepEqual([...kinds].sort(), ["each", "next", "one", "same", "single"]);
});

test("on several threads, which share the elements, the results are the interpreter's bit for bit", () => {
    for (const [B, T, C] of [[5, 41, 25], [3, 17, 64]]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [B, T, C]);
        const row = ops.input("row", [T, 1]);
        const scale = ops.input("scale", [C]);
        const mask = ops.input("mask", [B, T, C], "bool");
        // The approximation of GELU (a Math call in each lane), and a bool result after a float32 one.
        const cubed = ops.mul(ops.mul(x, x), x);
        const gelu = ops.mul(ops.mul(x, 0.5), ops.add(1, ops.tanh(ops.mul(ops.add(x, ops.mul(cubed, 0.044715)), 0.7978846))));
        const fetches = [ops.mul(ops.sub(gelu, row), scale), ops.logicalOr(mask, ops.greater(x, row))];
        const inputs = { "x": [[B, T, C]], "row": [[T, 1]], "scale": [[C]], "mask": [[B, T, C], "bool"] };
        check(threaded, graph, fetches, inputs, "wasm.generated", `${B}x${T}x${C} on threads`);
    }
});

test("groups of other values, or with an op it does not take, run as the \"js\" generator's code", () => {
    const { graph, ops } = newGraph();
    const ints = ops.input("ints", [9], "int32");
    const doubles = ops.input("doubles", [9], "float64");
    const halves = ops.input("halves", [9], "float16");
    const x = ops.input("x", [9]);
    const cases = [
        [ops.mul(ops.add(ints, ints), ints), { "ints": [[9], "int32"] }],
        [ops.exp(ops.mul(doubles, 2)), { "doubles": [[9], "float64"] }],
        [ops.sqrt(ops.add(halves, 1)), { "halves": [[9], "float16"] }],
        [ops.mod(ops.mul(x, 3), 2), { "x": [[9]] }],
        [ops.cast(ops.add(x, 1), "int32"), { "x": [[9]] }]
    ];
    cases.forEach(([fetch, inputs], k) => check(device, graph, [fetch], inputs, "js.generated", `case ${k}`));
});
