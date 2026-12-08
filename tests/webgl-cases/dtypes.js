// WebGL cases: every dtype each backend holds (src/backend/webgl/dtypes.js), against the
// interpreter: element-wise work and casts, maximum and minimum, rounding to narrow dtypes and
// arithmetic in them, gathering, random numbers and quantization; and what runs where. "webgl2"
// calculates in float, int and uint; "webgl" holds integers and bools as floats, and int32 and
// uint32 not at all.

import gw from "../../src/index.js";
import { getDType } from "../../src/core/dtype/index.js";
import { BATCH } from "../../src/core/graph/batch.js";
import { Random } from "../../src/core/random.js";
import { layoutOf } from "../../src/backend/webgl/dtypes.js";
import { caseList, check, compare, kernelsOf, NARROW, newGraph, roundingInputs, same, stepOf } from "../webgpu-cases/checks.js";

const { Codebook } = gw.dtypes;

export const { cases, add } = caseList();

// Of each backend: dtypes it calculates in, or holds as such (a signed and an unsigned integer).
const DTYPES = { "webgl2": ["float32", "int32", "uint32", "bool"], "webgl": ["float32", "int16", "uint8", "bool"] };

// The kernels of a step's units whose op matches, and whether they all run on the device.
function onDevice(device, graph, step, pattern, backend) {
    const placed = kernelsOf(device, graph, step, 2, {}, backend).nodes.filter((node) => pattern.test(node.op));
    return { "all": placed.length > 0 && placed.every((node) => node.kernel.startsWith(`${backend}.`)), "kernels": placed.map((node) => node.kernel).join(", ") };
}

add("every element-wise op agrees with the reference, for every dtype the device calculates in", async ({ device, backend }) => {
    const dtypes = DTYPES[backend];
    const [, signed, unsigned] = dtypes;
    // No NaN or infinities: GLSL does not promise to keep them in arithmetic.
    const samples = [0, 1, -1, 0.5, -2.75, 3, 7, 127, 128, -129, 255, 256, 65535, 70000, -70000, 0.1, 1e-3, 2 ** 20];
    const divisors = samples.map((value) => (value === 0 ? 2 : value)).reverse();
    for (const left of dtypes) {
        for (const right of dtypes) {
            const { graph, ops } = newGraph();
            const a = ops.input("a", [samples.length], left);
            const b = ops.input("b", [samples.length], right);
            const positive = ops.input("positive", [samples.length]);
            const small = ops.input("small", [samples.length]);
            const condition = ops.greater(a, b);
            const fetches = [
                ops.add(a, b), ops.sub(a, b), ops.mul(a, b), ops.div(a, ops.add(ops.abs(b), 1)), condition,
                ops.maximum(a, b), ops.minimum(a, b),
                ops.neg(a), ops.abs(a), ops.relu(a), ops.sqrt(positive), ops.exp(small), ops.log(positive), ops.tanh(a),
                ops.select(condition, a, b), ops.select(condition, 1, b),
                ...dtypes.map((dtype) => ops.cast(a, dtype)),
                // Chains, which become one draw: float chains agree within float32 precision,
                // integer chains exactly.
                ops.mul(ops.add(ops.mul(a, b), a), 0.1),
                ops.div(ops.sub(a, b), 3),
                ops.cast(ops.mul(ops.sub(ops.cast(a, signed), ops.cast(b, signed)), 3), unsigned),
                ops.neg(ops.abs(ops.sub(ops.cast(a, signed), ops.cast(b, unsigned))))
            ];
            const feeds = {
                "a": [samples, [samples.length], left],
                "b": [divisors, [samples.length], right],
                "positive": [samples.map((value) => Math.abs(value) + 0.25), [samples.length]],
                "small": [samples.map((value) => Math.max(-20, Math.min(20, value))), [samples.length]]
            };
            await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, backend });
            await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, backend, "fusion": false });
        }
    }
});

add("casts convert as typed arrays do, and integer arithmetic wraps exactly, on the device", async ({ device, backend }) => {
    const [, signed, unsigned] = DTYPES[backend];
    const { graph, ops } = newGraph();
    const floats = ops.input("floats", [BATCH, 10]);
    const ints = ops.input("ints", [BATCH, 4], signed);
    const fetches = [
        ops.cast(floats, signed), ops.cast(floats, unsigned), ops.cast(floats, "bool"), ops.cast(floats, "int8"),
        ops.mul(ints, ints), ops.add(ints, 2 ** 14), ops.neg(ops.cast(ints, unsigned)), ops.abs(ints)
    ];
    // Beyond 2^32 a typed array still wraps; NaN and infinities become 0 (where the GPU keeps them).
    const special = backend === "webgl2" ? [NaN, Infinity] : [0.75, -1.5];
    const results = await compare(device, graph, { fetches }, {
        "floats": [[-2.75, 2.75, 3e9, -70000.5, 0, 0.25, 1e10, ...special, -3e9], [1, 10]],
        "ints": [[70000, -(2 ** 31), 2 ** 30, -5], [1, 4], signed]
    }, { "exact": true, backend });
    const typed = getDType(signed).array;
    same(results[0], Array.from(typed.from([-2.75, 2.75, 3e9, -70000.5, 0, 0.25, 1e10, ...special, -3e9], (value) => (Number.isFinite(value) ? Math.trunc(value) : 0))), `to ${signed}`);
    same(results[2], [1, 1, 1, 1, 0, 1, 1, 1, 1, 1], "to bool");
    const placed = onDevice(device, graph, { fetches }, /cast|mul|add|neg|abs/, backend);
    // "webgl" multiplies 16-bit integers on the host, where float32 could not hold the product.
    check(backend === "webgl" || placed.all, `on the device: ${placed.kernels}`);
});

add("maximum and minimum are Math.max and Math.min: NaN and signed zeros where GLSL sees bits, every dtype held", async ({ device, backend }) => {
    const bits = backend === "webgl2";
    // NaN wins; of +0 and -0, +0 is the larger and -0 the smaller, in either order.
    const left = [bits ? NaN : 4, 1, bits ? NaN : 2, -0, 0, -0, Infinity, -Infinity, 3.5, -2, 65504, 1e-3, 7, -7, 0.1, 300];
    const right = [1, bits ? NaN : 3, bits ? NaN : 2, 0, -0, -0, -Infinity, 5, 3.5, 2, -65504, 2e-3, -8, 8, -0.1, 299];
    const feeds = { "a": [[...left, ...right], [2, 16]], "b": [[...right, ...left], [2, 16]] };
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, 16]);
    const b = ops.input("b", [BATCH, 16]);
    const fetches = [];
    const dtypes = ["float32", "float16", "fp8_e4m3", "bfloat16", "int8", "uint16", "int4", "bool", ...(bits ? ["int32", "uint32"] : [])];
    for (const dtype of dtypes) {
        fetches.push(ops.maximum(ops.cast(a, dtype), ops.cast(b, dtype)), ops.minimum(ops.cast(a, dtype), ops.cast(b, dtype)));
    }
    // Mixed: an integer and a float, a signed and an unsigned integer, a bool and a float.
    fetches.push(ops.maximum(ops.cast(a, "int16"), b), ops.minimum(ops.cast(a, "int8"), ops.cast(b, "uint8")), ops.minimum(ops.cast(a, "bool"), b));
    // GLSL ES 1.00 cannot tell -0 from 0 in a comparison, so there only the values agree.
    const options = bits ? { "exact": true, backend } : { "tolerance": 0, backend };
    await compare(device, graph, { fetches }, feeds, options);
    await compare(device, graph, { fetches }, feeds, { ...options, "fusion": false });
    const placed = onDevice(device, graph, { fetches }, /maximum|minimum/, backend);
    check(placed.all, `on the device: ${placed.kernels}`);
});

add("rounding to a narrow dtype on the device is exactly the host's", async ({ device, backend }) => {
    const levels = [
        new Codebook({ "levels": [-1, -0.25, 0, 0.5, 2] }).name,
        new Codebook({ "levels": [1, -0, -1, 0.75] }).name
    ];
    for (const dtype of [...NARROW, ...levels]) {
        // GLSL ES 1.00 keeps NaN only where the GPU does, and tells -0 by 1 / x.
        const inputs = roundingInputs(dtype).filter((value) => backend === "webgl2" || !Number.isNaN(value));
        const { graph, ops } = newGraph();
        const x = ops.input("x", [inputs.length]);
        const fetches = [ops.cast(x, dtype)];
        await compare(device, graph, { fetches }, { "x": [inputs, [inputs.length]] }, { "exact": true, backend });
        // On the device wherever it holds the dtype (on "webgl", not uint30).
        const placed = onDevice(device, graph, { fetches }, /cast/, backend);
        check(placed.all === (layoutOf(dtype, device.target.version) !== null), `${dtype}: ${placed.kernels}`);
    }
});

add("arithmetic on narrow dtypes agrees with the reference within a step of the dtype", async ({ device, backend }) => {
    const random = new Random(6, "webgl narrow");
    const codebook = new Codebook({ "levels": [-2, -1, -0.5, 0, 0.5, 1, 2, 4] }).name;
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
            ops.matmul(a, w), ops.reduceSum(a, [1]), ops.reduceSum(a), ops.reduceMean(a, [0]), ops.reduceMax(a, [1]), ops.transpose(a)
        ];
        const values = (count) => Array.from({ "length": count }, () => (getDType(dtype).kind === "int" ? random.below(9) - 4 : random.normal() * 2));
        await compare(device, graph, { fetches }, {
            "a": [values(24), [4, 6], dtype],
            "b": [values(24), [4, 6], dtype],
            "w": [values(18), [6, 3], dtype]
        }, { "tolerance": stepOf, backend });
    }
});

add("gather, scatterAdd, concat and slice over dtypes and bad indices; int32 indices on the host of \"webgl\"", async ({ device, backend }) => {
    const random = new Random(10, "webgl gathering");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 4);
    for (const dtype of ["float32", "int32", "uint8", "int8", "float16", "fp8_e4m3", "bool", "int4"]) {
        const { graph, ops } = newGraph();
        const table = ops.input("table", [6, 3], dtype);
        // Indices that name no row: negative, and not below the number of rows.
        const indices = ops.input("indices", [BATCH, 4], "int32");
        const small = ops.input("small", [BATCH, 4], "uint16");
        const values = ops.input("values", [BATCH, 4, 3], dtype);
        const x = ops.input("x", [BATCH, 5], dtype);
        const fetches = [
            ops.gather(table, indices), ops.gather(table, small),
            ops.scatterAdd(indices, values, 6), ops.scatterAdd(small, values, 6),
            ops.concat([x, ops.slice(x, 1, 1, 3), x], -1), ops.slice(x, 1, 2, 3)
        ];
        await compare(device, graph, { fetches }, {
            "table": [numbers(18), [6, 3], dtype],
            "indices": [[5, -1, 0, 6, 2, 2, 7, -3], [2, 4], "int32"],
            "small": [[0, 1, 5, 9, 3, 3, 3, 4], [2, 4], "uint16"],
            "values": [numbers(24), [2, 4, 3], dtype],
            "x": [numbers(10), [2, 5], dtype]
        }, { "tolerance": stepOf, backend });
    }
    const { graph, ops } = newGraph();
    const table = ops.input("table", [6, 3]);
    const step = { "fetches": [ops.gather(table, ops.input("indices", [BATCH, 4], "int32")), ops.gather(table, ops.input("small", [BATCH, 4], "uint16"))] };
    const kernels = kernelsOf(device, graph, step, 2, {}, backend).nodes.filter((node) => node.op === "gather").map((node) => node.kernel);
    same(kernels, backend === "webgl2" ? ["webgl2.gather.direct", "webgl2.gather.direct"] : ["js.gather.reference", "webgl.gather.direct"], "where gather runs");
});

add("indexSelect, indexAdd and the ops made of them over dtypes and bad indices; int32 indices on the host of \"webgl\"", async ({ device, backend }) => {
    const random = new Random(11, "webgl picking");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 4);
    for (const dtype of ["float32", "int32", "uint8", "int8", "float16", "fp8_e4m3", "bool", "int4"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3, 4], dtype);
        // Indices that name no slice: negative, and not below the axis's size.
        const indices = ops.input("indices", [6], "int32");
        const small = ops.input("small", [5], "uint16");
        const fetches = [
            ops.indexSelect(x, indices, 1), ops.indexSelect(x, small, -1),
            ops.indexAdd(ops.indexSelect(x, indices, 2), indices, 2, 5), ops.indexAdd(ops.indexSelect(x, small, 1), small, 1, 4),
            ops.flip(x, [1, 2]), ops.roll(x, 5, 2),
            ...["constant", "reflect", "replicate", "circular"].map((mode) => ops.pad(x, [0, 0, 2, 1, 5, 0], mode, 1)),
            ops.tile(x, [1, 2, 3]), ops.repeat(x, 2, 1), ops.stack([x, ops.flip(x, [1])], 2), ops.oneHot(small, 4, dtype)
        ];
        await compare(device, graph, { fetches }, {
            "x": [numbers(24), [2, 3, 4], dtype],
            "indices": [[2, -1, 0, 3, 2, 9], [6], "int32"],
            "small": [[3, 0, 7, 1, 1], [5], "uint16"]
        }, { "tolerance": stepOf, backend });
    }
    // The decompositions pick with int16 indices, which both hold.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3, 4]);
    const step = { "fetches": [ops.flip(x, [1]), ops.indexAdd(x, ops.input("indices", [4], "int32"), 2, 6), ops.indexAdd(x, ops.input("small", [4], "uint16"), 2, 6)] };
    // The plan puts host work first: the order of the list says nothing.
    const kernels = kernelsOf(device, graph, step, 2, {}, backend).nodes.filter((node) => node.op.startsWith("index")).map((node) => node.kernel).sort();
    same(kernels, [`${backend}.indexSelect.direct`, backend === "webgl2" ? "webgl2.indexAdd.direct" : "js.indexAdd.reference", `${backend}.indexAdd.direct`].sort(), "where they run");
});

add("argMax, cumulativeSum and the reductions made of reduceMax over dtypes, with ties; argMax's int32 on the host of \"webgl\"", async ({ device, backend }) => {
    const random = new Random(13, "webgl scans");
    // NaN and infinities where GLSL sees bits.
    const special = backend === "webgl2" ? [NaN, -0, 0, Infinity, -Infinity] : [-0, 0];
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(6) === 0 ? special[random.below(special.length)] : Math.round(random.normal() * 3)));
    for (const dtype of ["float32", "int32", "uint8", "int8", "float16", "fp8_e4m3", "bool", "int4"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3, 4], dtype);
        // A GPU need not keep NaN and infinities through arithmetic (WGSL may assume there are none),
        // as for reduceSum: sums and exp see finite values, the ops that test bits all of them.
        const finite = ops.select(ops.isFinite(x), x, ops.constant(0, [], dtype));
        const fetches = [
            ops.argMax(x), ops.argMax(x, 1, true), ops.argMin(x, 2), ops.argMin(x, 0),
            ops.reduceMin(x, [2]), ops.reduceAny(x, [2]), ops.reduceAll(x, [1]), ops.logSumExp(finite, [2]),
            ...[[false, false], [true, false], [false, true], [true, true]].map(([exclusive, reverse]) => ops.cumulativeSum(finite, 2, exclusive, reverse)),
            ops.cumulativeSum(finite, 1)
        ];
        await compare(device, graph, { fetches }, { "x": [numbers(24), [2, 3, 4], dtype] }, { "tolerance": stepOf, backend });
    }
    // Long rows of whole numbers, whose sums float32 holds exactly; normal numbers from their draws.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3, 300]);
    const fetches = [ops.argMax(x), ops.cumulativeSum(x, 2, true), ops.randomNormal(ops.input("step", [], "uint32"), [BATCH, 500], 7, "webgl")];
    const feeds = { "x": [Array.from({ "length": 1800 }, () => Math.round(random.normal() * 3)), [2, 3, 300]], "step": [[5], [], "uint32"] };
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, backend });
    const kernels = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.map((node) => node.kernel);
    const expected = [backend === "webgl2" ? "webgl2.argMax.direct" : "js.argMax.reference", `${backend}.cumulativeSum.direct`];
    check(expected.every((name) => kernels.includes(name)), `where they run: ${kernels.join(", ")}`);
});

add("resample with every filter, its transpose and resize, over dtypes, up and down; its table goes to a texture once", async ({ device, backend }) => {
    const random = new Random(14, "webgl resample");
    const numbers = (count) => Array.from({ "length": count }, (_, i) => (i % 13 === 0 ? -0 : Math.round(random.normal() * 12) / 4));
    const methods = ["nearest", "linear", "cubic", "lanczos3", "lanczos5", "area"];
    for (const dtype of ["float32", "float16", "fp8_e4m3", "int32", "uint8", "bool", "int4"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 5, 6, 2], dtype);
        const fetches = methods.flatMap((method) => [ops.resample(x, 1, 9, method), ops.resample(x, 2, 4, method, false), ops.resample(x, 1, 3, method, true, true), ops.resize(x, [3, 13], method)]);
        await compare(device, graph, { fetches }, { "x": [numbers(120), [2, 5, 6, 2], dtype] }, { "tolerance": stepOf, backend });
    }
    // Images of more than a row of the texture; nearest copies NaN, infinities and -0 where texels
    // hold them.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 40, 48, 3]);
    const fetches = [ops.resize(x, [17, 100], "lanczos3"), ops.resample(x, 2, 7, "area"), ops.resample(x, 1, 64, "cubic", true, true), ops.resize(x, [80, 30], "nearest")];
    const special = backend === "webgl2" ? [NaN, Infinity, -Infinity, -0] : [-0];
    const image = Array.from({ "length": 11520 }, (_, i) => special[i % 997] ?? random.normal());
    const finite = image.map((value) => (Number.isFinite(value) ? value : 0));
    await compare(device, graph, { "fetches": fetches.slice(0, 3) }, { "x": [finite, [2, 40, 48, 3]] }, { "tolerance": 1e-5, backend });
    await compare(device, graph, { "fetches": fetches.slice(3) }, { "x": [image, [2, 40, 48, 3]] }, { "tolerance": 0, backend });
    const kernels = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.map((node) => node.kernel);
    // Two for each resize, and one each for the two resamples.
    check(kernels.filter((name) => name === `${backend}.resample.direct`).length === 6, `where they run: ${kernels.join(", ")}`);
});

add("random numbers are bit for bit the host's, for any step, seed and stream; on the device of \"webgl2\"", async ({ device, backend }) => {
    for (const [step, seed, stream] of [[0, 0, ""], [1, 7, "drop"], [2 ** 32 - 1, 2 ** 32 - 1, "/layer#12:random3"]]) {
        const { graph, ops } = newGraph();
        ops.input("x", [BATCH, 3]);
        const counter = ops.input("step", [], "uint32");
        const fetches = [ops.randomUniform(counter, [BATCH, 1001], seed, stream), ops.randomUniform(counter, [3, 7], seed, `${stream}!`)];
        await compare(device, graph, { fetches }, { "x": [new Array(15).fill(0), [5, 3]], "step": [[step], [], "uint32"] }, { "exact": true, backend });
        const drawn = kernelsOf(device, graph, { fetches }, 5, {}, backend).nodes.some((node) => node.kernel === "webgl2.randomUniform.philox");
        check(drawn === (backend === "webgl2"), `drawn on the device: ${drawn}`);
    }
});

add("quantization: codes and values on the device, as on the host", async ({ device, backend }) => {
    const random = new Random(19, "webgl quantize");
    // Ties of every scale below (multiples of 1/16), their neighbours, values that saturate and
    // random numbers; NaN and infinities where GLSL sees bits.
    const values = backend === "webgl2" ? [0, -0, NaN, Infinity, -Infinity] : [0, -0];
    values.push(1e6, -1e6, 0.0625, -0.0625, 0.1875, 2.5, -3.5, 1.25);
    while (values.length < 128) {
        const tie = (random.below(400) - 200 + 0.5) / 8;
        values.push(tie, Math.fround(tie * (1 + 2 ** -22)), random.normal() * 20);
    }
    values.length = 128;
    const { graph, ops } = newGraph();
    const x = ops.mul(ops.input("x", [BATCH, 64]), 1);
    const channels = ops.reshape(x, [BATCH, 16, 4]);
    const fetches = [
        ops.quantize(x, ops.constant(0.25, []), "int8"),
        ops.quantize(channels, ops.constant([0.125, 0.5, 2, 4], [4]), "int4"),
        ops.quantize(channels, ops.constant([0.125, 0.5, 2, 4], [4]), "uint8"),
        ops.quantize(ops.cast(x, "float16"), ops.constant(0.25, [], "float16"), "int8"),
        ops.dequantize(ops.quantize(x, ops.constant(0.25, []), "int8"), ops.constant(-0.375, []))
    ];
    if (backend === "webgl2") {
        fetches.push(ops.quantize(x, ops.constant(0.5, []), "int32"));
    }
    const feeds = { "x": [values, [2, 64]] };
    await compare(device, graph, { fetches }, feeds, { "exact": true, backend });
    await compare(device, graph, { fetches }, feeds, { "exact": true, backend, "fusion": false });
    const placed = onDevice(device, graph, { fetches }, /quantize/, backend);
    check(placed.all, `on the device: ${placed.kernels}`);
});
