// GPU cases: element-wise work over every dtype (casts, maximum and minimum, tanh, the math ops,
// comparisons and logical ops), rounding to narrow dtypes and calculating in them widened,
// broadcasting, and fused groups.

import gw from "../../../src/index.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { caseList, check, same, stepOf, newGraph, compare, kernelsOf, largeArguments, roundingInputs, NARROW, gpuKernel } from "./checks.js";

const { Codebook } = gw.dtypes;

export const { cases, add } = caseList();

add("every element-wise op agrees with the reference, for every dtype the GPU calculates in", async ({ device }) => {
    const dtypes = ["float32", "int32", "uint32", "bool"];
    // No NaN or infinities: WGSL does not promise to keep them in arithmetic.
    const samples = [0, 1, -1, 0.5, -2.75, 3, 7, 127, 128, -129, 255, 256, 65535, 70000, -70000, 0.1, 1e-3, 2 ** 20];
    const divisors = samples.map((value) => (value === 0 ? 2 : value)).reverse();
    for (const left of dtypes) {
        for (const right of dtypes) {
            const { graph, ops } = newGraph();
            const a = ops.input("a", [samples.length], left);
            const b = ops.input("b", [samples.length], right);
            // Inputs for the ops that need positive or small values, to stay away from NaN and
            // overflow.
            const positive = ops.input("positive", [samples.length]);
            const small = ops.input("small", [samples.length]);
            const condition = ops.greater(a, b);
            const fetches = [
                ops.add(a, b), ops.sub(a, b), ops.mul(a, b), ops.div(a, ops.add(ops.abs(b), 1)), condition,
                ops.maximum(a, b), ops.minimum(a, b),
                ops.neg(a), ops.abs(a), ops.relu(a), ops.sqrt(positive), ops.exp(small), ops.log(positive), ops.tanh(a),
                ops.select(condition, a, b), ops.select(condition, 1, b),
                ...dtypes.map((dtype) => ops.cast(a, dtype)),
                // Chains, which become one kernel. Float chains agree within float32 precision
                // (the GPU rounds an integer operand to float32 before it calculates, the host
                // after), integer chains exactly.
                ops.mul(ops.add(ops.mul(a, b), a), 0.1),
                ops.div(ops.sub(a, b), 3),
                ops.cast(ops.mul(ops.sub(ops.cast(a, "int32"), ops.cast(b, "int32")), 3), "uint32"),
                ops.neg(ops.abs(ops.sub(ops.cast(a, "int32"), ops.cast(b, "uint32"))))
            ];
            const feeds = {
                "a": [samples, [samples.length], left],
                "b": [divisors, [samples.length], right],
                "positive": [samples.map((value) => Math.abs(value) + 0.25), [samples.length]],
                "small": [samples.map((value) => Math.max(-20, Math.min(20, value))), [samples.length]]
            };
            await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5 });
            await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, "fusion": false });
        }
    }
});

add("casts convert as typed arrays do, and integer arithmetic wraps exactly", async ({ device }) => {
    const { graph, ops } = newGraph();
    const floats = ops.input("floats", [10]);
    const ints = ops.input("ints", [4], "int32");
    const fetches = [
        ops.cast(floats, "int32"), ops.cast(floats, "uint32"), ops.cast(floats, "bool"),
        ops.mul(ints, ints), ops.add(ints, 2 ** 30), ops.neg(ops.cast(ints, "uint32")), ops.abs(ints)
    ];
    const results = await compare(device, graph, { fetches }, {
        // Beyond 2^32 a typed array still wraps; NaN and infinities become 0.
        "floats": [[-2.75, 2.75, 3e9, -70000.5, 0, 0.25, 1e10, NaN, Infinity, -3e9], [10]],
        "ints": [[70000, -(2 ** 31), 2 ** 30, -5], [4], "int32"]
    }, { "exact": true });
    same(results[0], Array.from(Int32Array.of(-2, 2, 3e9, -70000, 0, 0, 1e10, 0, 0, -3e9)), "to int32");
    same(results[1], Array.from(Uint32Array.of(-2, 2, 3e9, -70000, 0, 0, 1e10, 0, 0, -3e9)), "to uint32");
    same(results[2], [1, 1, 1, 1, 0, 1, 1, 1, 1, 1], "to bool");
    same(results[3], [Math.imul(70000, 70000), 0, 0, 25], "products");
});

add("maximum and minimum are Math.max and Math.min bit for bit: NaN, signed zeros, every dtype the GPU holds", async ({ device, plain }) => {
    // NaN wins; of +0 and -0, +0 is the larger and -0 the smaller, in either order.
    const left = [NaN, 1, NaN, -0, 0, -0, Infinity, -Infinity, 3.5, -2, 65504, 1e-3, 7, -7, 0.1, 300];
    const right = [1, NaN, NaN, 0, -0, -0, -Infinity, 5, 3.5, 2, -65504, 2e-3, -8, 8, -0.1, 299];
    const feeds = { "a": [[...left, ...right], [2, 16]], "b": [[...right, ...left], [2, 16]] };
    for (const target of [device, plain]) {
        const { graph, ops } = newGraph();
        // With the batch dimension, so that the work runs on the GPU.
        const a = ops.input("a", [BATCH, 16]);
        const b = ops.input("b", [BATCH, 16]);
        const fetches = [];
        for (const dtype of ["float32", "float16", "fp8_e4m3", "bfloat16", "int32", "uint32", "int8", "uint16", "int4", "bool"]) {
            fetches.push(ops.maximum(ops.cast(a, dtype), ops.cast(b, dtype)), ops.minimum(ops.cast(a, dtype), ops.cast(b, dtype)));
        }
        // Mixed: an integer and a float, a signed and an unsigned integer, a bool and a float.
        fetches.push(ops.maximum(ops.cast(a, "int32"), b), ops.minimum(ops.cast(a, "int8"), ops.cast(b, "uint8")), ops.minimum(ops.cast(a, "bool"), b));
        await compare(target, graph, { fetches }, feeds, { "exact": true });
        await compare(target, graph, { fetches }, feeds, { "exact": true, "fusion": false });
        const placed = kernelsOf(target, graph, { fetches }).nodes.filter((node) => /maximum|minimum/.test(node.op));
        check(placed.length > 0 && placed.every((node) => node.kernel.startsWith(gpuKernel(""))), `on the GPU: ${placed.map((node) => node.kernel).join(", ")}`);
    }
});

add("tanh: 1 or -1 for large values, x itself for tiny ones, NaN kept, the rest within float32 precision", async ({ device, plain }) => {
    // Exactly the host's: beyond 15, NaN, and below 2^-12 (where float32's tanh is x, -0 too).
    const guarded = [Infinity, -Infinity, 1e30, -1e30, 89, -89, 50, -50, 15.5, -15.5, NaN, -0, 0, 1e-9, -1e-6, 2 ** -13];
    // A polynomial below 0.625, exp() above (where from about 9.01 on float32's tanh is 1 or -1).
    const middle = [9.5, -9.5, 14.9, -12, 5, -3, 1, -0.5, 0.25, 1e-3, -2e-4, 0.1, 0.624, -0.626, 0.75, -1];
    for (const target of [device, plain]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 16]);
        const exact = await compare(target, graph, { "fetches": [ops.tanh(x)] }, { "x": [guarded, [1, 16]] }, { "exact": true });
        same(exact[0].slice(0, 10), [1, -1, 1, -1, 1, -1, 1, -1, 1, -1], "large values");
        const tolerance = (dtype) => (dtype === "float16" ? stepOf(dtype) : 1e-6);
        await compare(target, graph, { "fetches": [ops.tanh(x), ops.tanh(ops.cast(x, "float16")), ops.tanh(ops.mul(x, 3))] }, { "x": [middle, [1, 16]] }, { tolerance });
        check(kernelsOf(target, graph, { "fetches": [ops.tanh(x)] }).nodes.every((node) => node.kernel.startsWith(gpuKernel(""))), "tanh runs on the GPU");
    }
});

add("rounding to a narrow dtype on the GPU is exactly the host's", async ({ device, plain }) => {
    const levels = [
        new Codebook({ "levels": [-1, -0.25, 0, 0.5, 2] }).name,
        new Codebook({ "levels": [1, -0, -1, 0.75] }).name
    ];
    for (const target of [device, plain]) {
        for (const dtype of [...NARROW, ...levels]) {
            const inputs = roundingInputs(dtype);
            const { graph, ops } = newGraph();
            const x = ops.input("x", [inputs.length]);
            // A cast rounds on the GPU, and its result is read back exactly.
            const fetches = [ops.cast(x, dtype)];
            await compare(target, graph, { fetches }, { "x": [inputs, [inputs.length]] }, { "exact": true });
        }
    }
});

add("arithmetic on narrow dtypes agrees with the reference within a step of the dtype", async ({ device, plain }) => {
    const random = new Random(6, "narrow");
    const codebook = new Codebook({ "levels": [-2, -1, -0.5, 0, 0.5, 1, 2, 4] }).name;
    for (const target of [device, plain]) {
        for (const dtype of [...NARROW, codebook]) {
            const { graph, ops } = newGraph();
            const a = ops.input("a", [4, 6], dtype);
            const b = ops.input("b", [4, 6], dtype);
            const w = ops.input("w", [6, 3], dtype);
            const condition = ops.greater(a, b);
            const fetches = [
                ops.add(a, b), ops.sub(a, b), ops.mul(a, b), ops.div(a, ops.add(ops.abs(b), 1)), condition,
                ops.maximum(a, b), ops.minimum(a, b), ops.tanh(a),
                ops.neg(a), ops.abs(a), ops.relu(a), ops.sqrt(ops.abs(a)), ops.select(condition, a, b),
                ops.cast(a, "float32"), ops.cast(ops.cast(a, "float32"), dtype),
                ops.matmul(a, w), ops.reduceSum(a, [1]), ops.reduceSum(a), ops.reduceMean(a, [0]), ops.transpose(a)
            ];
            const values = (count) => Array.from({ "length": count }, () => (getDType(dtype).kind === "int" ? random.below(9) - 4 : random.normal() * 2));
            await compare(target, graph, { fetches }, {
                "a": [values(24), [4, 6], dtype],
                "b": [values(24), [4, 6], dtype],
                "w": [values(18), [6, 3], dtype]
            }, { "tolerance": stepOf });
        }
    }
});

add("narrow dtypes run widened on the GPU; packed-integer sums on the host, and float64 where the GPU does not hold it", async ({ device, plain }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 64], "fp8_e4m3");
    const counts = ops.input("counts", [BATCH, 64], "int4");
    const scaled = ops.mul(ops.add(x, x), x);
    const fetches = [
        scaled,
        ops.matmul(ops.transpose(x), x),
        ops.add(counts, counts),                                // saturates: exact in i32
        ops.reduceSum(counts, [1]),                             // a sum of many may wrap in i32
        ops.reduceSum(ops.cast(scaled, "float64"), [1])         // float64
    ];
    const plan = kernelsOf(device, graph, { fetches }, 32);
    const kernel = (op, dtype) => plan.nodes.filter((node) => node.op === op && node.dtype === dtype).map((node) => node.kernel);
    if (device.target.float64 === true) {
        // A GPU that holds float64 ("vulkan", "cuda") computes it: the fp8 arithmetic joins its cast.
        same(kernel("fused(add, mul, cast)", "float64"), [gpuKernel("generated")], "fp8 arithmetic, cast to float64");
        same(kernel("reduceSum", "float64"), [gpuKernel("reduceSum.generated")], "float64");
    } else {
        same(kernel("fused(add, mul)", "fp8_e4m3"), [gpuKernel("generated")], "fp8 arithmetic");
        same(kernel("reduceSum", "float64"), ["js.reduceSum.rows"], "float64");
    }
    // The product reads the transpose as it is (matmulTransposed).
    same(kernel("matmulTransposed", "fp8_e4m3"), [gpuKernel("matmulTransposed.tiled")], "fp8 matmul");
    check(plan.nodes.find((node) => node.op === "matmulTransposed").computeDType === "float32", "fp8 matmul calculates in float32");
    same(kernel("fused(add)", "int4"), [gpuKernel("generated")], "int4 sum of two");
    same(kernel("reduceSum", "int4"), ["js.reduceSum.rows"], "int4 sum of many");

    // Where the GPU has "shader-f16", fp8 takes 16 bits instead of 32.
    if (device.target.f16) {
        // Two values of 32 x 64 elements, 2 bytes each instead of 4 (and the same parameters).
        const narrow = kernelsOf(device, graph, { "fetches": [scaled] }, 32).peakMemory;
        const wide = kernelsOf(plain, graph, { "fetches": [scaled] }, 32).peakMemory;
        check(wide - narrow === 2 * 32 * 64 * 2, `peak memory with f16 ${narrow}, without ${wide}`);
    }

    const random = new Random(7, "where");
    for (const target of [device, plain]) {
        await compare(target, graph, { fetches }, {
            "x": [Array.from({ "length": 3 * 64 }, () => random.normal()), [3, 64], "fp8_e4m3"],
            "counts": [Array.from({ "length": 3 * 64 }, () => random.below(16) - 8), [3, 64], "int4"]
        }, { "tolerance": stepOf });
    }
});

add("broadcasting: scalars, rows, columns and the batch dimension", async ({ device }) => {
    const { graph, ops } = newGraph();
    const matrix = ops.input("matrix", [BATCH, 3]);
    const row = ops.input("row", [3]);
    const column = ops.input("column", [BATCH, 1]);
    const scalar = ops.input("scalar", []);
    const cube = ops.input("cube", [2, BATCH, 3]);
    const fetches = [ops.relu(ops.sub(ops.mul(ops.add(matrix, row), column), scalar)), ops.mul(cube, column), ops.add(cube, row)];
    for (const batch of [1, 2, 5]) {
        await compare(device, graph, { fetches }, {
            "matrix": [Array.from({ "length": batch * 3 }, (_, index) => index - 2), [batch, 3]],
            "row": [[10, 20, 30], [3]],
            "column": [Array.from({ "length": batch }, (_, index) => index + 1), [batch, 1]],
            "scalar": [[5], []],
            "cube": [Array.from({ "length": 2 * batch * 3 }, (_, index) => index * 0.5), [2, batch, 3]]
        });
    }
});

add("transpose and broadcastTo", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2, 3, 4]);
    const column = ops.input("column", [3, 1], "int32");
    const fetches = [
        ops.transpose(x), ops.transpose(x, [1, 0, 2]), ops.transpose(x, [0, 2, 1]),
        ops.broadcastTo(column, [2, 3, 4]), ops.broadcastTo(column, [3, 5])
    ];
    await compare(device, graph, { fetches }, {
        "x": [Array.from({ "length": 24 }, (_, index) => index), [2, 3, 4]],
        "column": [[-1, 0, 7], [3, 1], "int32"]
    });
});

add("rounding, signs, the remainder of integers, comparisons and the logical ops are the host's bit for bit, for every dtype the GPU holds", async ({ device, plain }) => {
    const left = [NaN, 1, -0, 0, 2.5, -2.5, 0.5, -0.5, 1.5, 7, -7, 300, 65504, -0.3, Infinity, -1.25];
    const right = [1, NaN, 0, -0, 2, 3, -2, 3, 0, 3, -3, 7, 1, -1, 2, 0.75];
    const feeds = { "a": [[...left, ...right], [2, 16]], "b": [[...right, ...left], [2, 16]] };
    for (const target of [device, plain]) {
        const { graph, ops } = newGraph();
        const a = ops.input("a", [BATCH, 16]);
        const b = ops.input("b", [BATCH, 16]);
        const fetches = [];
        for (const dtype of ["float32", "float16", "fp8_e4m3", "int32", "uint32", "int8", "uint16", "int4", "bool"]) {
            const [x, y] = [ops.cast(a, dtype), ops.cast(b, dtype)];
            fetches.push(ops.floor(x), ops.ceil(x), ops.round(x), ops.trunc(x), ops.sign(x), ops.equal(x, y), ops.lessEqual(x, y), ops.isNaN(x), ops.isFinite(x));
            if (getDType(dtype).kind !== "float") {
                // By 0 and by -1 too, and the most negative int32 by -1.
                fetches.push(ops.mod(x, y), ops.mod(y, x));
            }
        }
        const flags = ops.greater(a, b);
        fetches.push(ops.equal(ops.cast(a, "int32"), ops.cast(b, "uint32")), ops.equal(ops.cast(a, "int8"), b), ops.mod(ops.constant(-(2 ** 31), [], "int32"), ops.cast(b, "int32")),
            ops.logicalAnd(flags, ops.isNaN(b)), ops.logicalOr(flags, ops.isNaN(a)), ops.logicalXor(flags, ops.isFinite(b)), ops.logicalNot(flags));
        await compare(target, graph, { fetches }, feeds, { "exact": true });
        await compare(target, graph, { fetches }, feeds, { "exact": true, "fusion": false });
        const placed = kernelsOf(target, graph, { fetches }).nodes.filter((node) => /floor|ceil|round|sign|equal|mod|logical|isNaN|isFinite/.test(node.op));
        check(placed.length > 0 && placed.every((node) => node.kernel.startsWith(gpuKernel(""))), `on the GPU: ${placed.map((node) => node.kernel).join(", ")}`);
    }
});

add("pow, sin, cos, erf, log1p, expm1, the remainder of floats and the activations' ops agree within float32 precision", async ({ device }) => {
    const random = new Random(23, "math");
    const count = 64;
    const special = [-0, 0, 1e-6, -1e-6, 0.5, -0.5, 1, -1];
    const x = Array.from({ "length": count }, (_, i) => (i < special.length ? special[i] : random.normal() * 3));
    // Whole exponents among them, which a negative base may have; never 0 (see below).
    const whole = [2, -1, 1, 3, -2];
    const y = Array.from({ "length": count }, (_, i) => (i % 5 === 0 ? whole[(i / 5) % whole.length] : random.normal() * 2));
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, count / 2]);
    const b = ops.input("b", [BATCH, count / 2]);
    const positive = ops.add(ops.abs(a), 0.25);
    const tiny = ops.mul(a, 1e-3);
    const fetches = [
        tiny, ops.log1p(tiny), ops.expm1(tiny),
        ops.pow(positive, b), ops.pow(a, b), ops.pow(a, 2), ops.pow(a, 3), ops.pow(a, -1), ops.pow(a, 0), ops.pow(positive, 0.5), ops.pow(ops.mul(a, 0), b),
        ops.sin(a), ops.cos(a), ops.sin(ops.mul(a, 100)), ops.cos(ops.mul(a, 100)), ops.erf(a), ops.erf(ops.mul(a, 0.3)),
        ops.log1p(positive), ops.expm1(a), ops.mod(a, b), ops.mod(ops.mul(a, 10), 3), ops.mod(a, -0.75),
        ops.softplus(a), ops.mish(a), ops.selu(a), ops.logSigmoid(a), ops.hardSilu(a), ops.rsqrt(positive), ops.clip(a, -1, 1),
        // NaN by 0, which WGSL makes from bits: its division by 0 need not give an infinity.
        ops.mod(a, ops.mul(b, 0))
    ];
    const feeds = { "a": [x, [2, count / 2]], "b": [y, [2, count / 2]] };
    const [small, log1p, expm1] = await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5 });
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, "fusion": false });
    // Near 0, log1p and expm1 keep their digits: within float32 precision of the value itself.
    small.forEach((value, i) => {
        check(Math.abs(log1p[i] - Math.log1p(value)) <= 1e-6 * Math.abs(value) && Math.abs(expm1[i] - Math.expm1(value)) <= 1e-6 * Math.abs(value), `log1p and expm1 of ${value}: ${log1p[i]}, ${expm1[i]}`);
    });
    check(kernelsOf(device, graph, { fetches }).nodes.every((node) => node.kernel.startsWith(gpuKernel(""))), "every unit on the GPU");
});

add("sin and cos of large arguments agree within float32 precision: the exact reduction", async ({ device }) => {
    const values = largeArguments(31);
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 64]);
    const fetches = [ops.sin(x), ops.cos(x)];
    await compare(device, graph, { fetches }, { "x": [values, [values.length / 64, 64]] }, { "tolerance": 1e-6 });
});

add("random element-wise graphs: the GPU agrees with the interpreter", async ({ device }) => {
    const random = new Random(11, "fuzz");
    const unary = ["neg", "abs", "relu", "tanh"];
    const binary = ["add", "sub", "mul", "maximum", "minimum"];
    for (let trial = 0; trial < 30; trial++) {
        const { graph, ops } = newGraph();
        const pool = [ops.input("a", [BATCH, 4]), ops.input("b", [4]), ops.input("c", [BATCH, 1], "int32")];
        for (let step = 0; step < 12; step++) {
            const pick = () => pool[random.below(pool.length)];
            const kind = random.below(5);
            if (kind === 0) {
                pool.push(ops[unary[random.below(unary.length)]](pick()));
            } else if (kind === 1) {
                pool.push(ops.select(ops.greater(pick(), pick()), pick(), pick()));
            } else if (kind === 2) {
                pool.push(ops.reduceSum(pick(), [-1], true));
            } else {
                pool.push(ops[binary[random.below(binary.length)]](pick(), random.below(3) === 0 ? random.below(5) - 2 : pick()));
            }
        }
        await compare(device, graph, { "fetches": pool.slice(-4) }, {
            "a": [Array.from({ "length": 12 }, () => random.normal()), [3, 4]],
            "b": [Array.from({ "length": 4 }, () => random.normal()), [4]],
            "c": [[-2, 0, 3], [3, 1], "int32"]
        }, { "tolerance": 1e-4 });
    }
});

add("a group with more inputs than a kernel can bind is split", async ({ device }) => {
    const { graph, ops } = newGraph();
    const count = device.maxBindings + 4;
    // With the batch dimension, so that the work is not small enough to stay on the host.
    const inputs = Array.from({ "length": count }, (_, index) => ops.input(`x${index}`, [BATCH, 3]));
    const total = inputs.reduce((sum, input) => ops.add(sum, input));
    const fused = kernelsOf(device, graph, { "fetches": [total] }).nodes.filter((node) => node.op.startsWith("fused"));
    check(fused.length >= 2, `${fused.length} fused units`);
    check(fused.every((node) => node.kernel === gpuKernel("generated")), "fused units on the GPU");
    const feeds = Object.fromEntries(inputs.map((_, index) => [`x${index}`, [[index, -index, 0.5], [1, 3]]]));
    same(await compare(device, graph, { "fetches": [total] }, feeds), [[(count * (count - 1)) / 2, -(count * (count - 1)) / 2, count / 2]], "sum");
});


// An LSTM's step, as compiler/views.js has it read where its slices are used: its part of the
// projected sequence through a reshape, its gates out of their sum and its mask's step.
add("slices read where they are used: a step of a sequence through a reshape, gates out of their sum, a mask's step, as the interpreter's, without their copies", async ({ device }) => {
    const random = new Random(52, "views");
    for (const dtype of ["float32", "int32"]) {
        const { graph, ops } = newGraph();
        const sequence = ops.input("sequence", [BATCH, 5, 12], dtype);
        const state = ops.input("state", [BATCH, 3], dtype);
        const sum = ops.add(ops.reshape(ops.slice(sequence, 1, 2, 1), [BATCH, 12]), ops.input("recurrent", [BATCH, 12], dtype));
        const gates = [0, 1, 2, 3].map((index) => ops.slice(sum, -1, 3 * index, 3));
        const [gated, squash] = dtype === "float32" ? [(v) => ops.sigmoid(v), (v) => ops.tanh(v)] : [(v) => ops.neg(v), (v) => ops.abs(v)];
        const cell = ops.add(ops.mul(gated(gates[1]), state), ops.mul(gated(gates[0]), squash(gates[2])));
        const kept = ops.reshape(ops.slice(ops.input("mask", [BATCH, 5], "bool"), 1, 2, 1), [BATCH, 1]);
        // The last gate leaves the step too: its slice stays, the other five go.
        const fetches = [ops.select(kept, ops.mul(gated(gates[3]), squash(cell)), state), cell, gates[3]];
        const slices = kernelsOf(device, graph, { fetches }).nodes.filter((node) => node.op === "slice");
        same(slices.length, 1, `the slices left in ${dtype}`);
        for (const batch of [1, 3]) {
            const numbers = (count) => Array.from({ "length": count }, () => (dtype === "int32" ? random.below(19) - 9 : random.normal()));
            await compare(device, graph, { fetches }, {
                "sequence": [numbers(batch * 60), [batch, 5, 12], dtype],
                "recurrent": [numbers(batch * 12), [batch, 12], dtype],
                "state": [numbers(batch * 3), [batch, 3], dtype],
                "mask": [Array.from({ "length": batch * 5 }, () => random.below(2)), [batch, 5], "bool"]
            }, dtype === "int32" ? { "exact": true } : { "tolerance": 1e-5 });
        }
    }
});
