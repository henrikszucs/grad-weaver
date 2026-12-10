// WebGL cases: the math ops (glsl/math.js), comparisons and logical ops against the interpreter:
// rounding, signs, the remainder of integers and the tests exactly, for every dtype each backend
// holds; pow, sin, cos (of large arguments too), erf, log1p, expm1, the remainder of floats and the
// activations' ops within float32 precision. "webgl2" keeps NaN, infinities and -0 as the host does, since GLSL ES 3.00
// sees the bits; "webgl" only the values, and its tests of NaN run on the host.

import { getDType } from "../../../src/core/dtype/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { caseList, check, compare, kernelsOf, largeArguments, newGraph } from "../webgpu/checks.js";

export const { cases, add } = caseList();

// The kernels of a step's units whose op matches, and whether they all run on the device.
function onDevice(device, graph, step, pattern, backend) {
    const placed = kernelsOf(device, graph, step, 2, {}, backend).nodes.filter((node) => pattern.test(node.op));
    return { "all": placed.length > 0 && placed.every((node) => node.kernel.startsWith(`${backend}.`)), "kernels": placed.map((node) => node.kernel).join(", ") };
}

add("rounding, signs, the remainder of integers, comparisons and the logical ops are the host's, for every dtype held", async ({ device, backend }) => {
    const bits = backend === "webgl2";
    const left = [bits ? NaN : 4, 1, -0, 0, 2.5, -2.5, 0.5, -0.5, 1.5, 7, -7, 300, 65504, -0.3, bits ? Infinity : 12, -1.25];
    const right = [1, bits ? NaN : 5, 0, -0, 2, 3, -2, 3, 0, 3, -3, 7, 1, -1, 2, 0.75];
    const feeds = { "a": [[...left, ...right], [2, 16]], "b": [[...right, ...left], [2, 16]] };
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, 16]);
    const b = ops.input("b", [BATCH, 16]);
    const fetches = [];
    const dtypes = ["float32", "float16", "fp8_e4m3", "bfloat16", "int8", "uint16", "int4", "bool", ...(bits ? ["int32", "uint32"] : [])];
    for (const dtype of dtypes) {
        const [x, y] = [ops.cast(a, dtype), ops.cast(b, dtype)];
        fetches.push(ops.equal(x, y), ops.lessEqual(x, y), ops.notEqual(y, x));
        // Of a bool, an int32: held on the host of "webgl".
        if (bits || dtype !== "bool") {
            fetches.push(ops.floor(x), ops.ceil(x), ops.round(x), ops.trunc(x), ops.sign(x));
        }
        if (getDType(dtype).kind === "int") {
            // By 0 and by -1 too.
            fetches.push(ops.mod(x, y), ops.mod(y, x));
        }
    }
    const flags = ops.greater(a, b);
    fetches.push(ops.logicalAnd(flags, ops.greater(b, 0)), ops.logicalOr(flags, ops.equal(a, 1)), ops.logicalXor(flags, ops.less(b, 2)), ops.logicalNot(flags));
    // Mixed: a signed and an unsigned integer, an integer and a float.
    fetches.push(ops.equal(ops.cast(a, "int16"), ops.cast(b, "uint8")), ops.equal(ops.cast(a, "int8"), b));
    if (bits) {
        fetches.push(ops.isNaN(a), ops.isFinite(b), ops.logicalAnd(flags, ops.isNaN(b)), ops.equal(ops.cast(a, "int32"), ops.cast(b, "uint32")),
            ops.mod(ops.constant(-(2 ** 31), [], "int32"), ops.cast(b, "int32")));
    }
    // GLSL ES 1.00 cannot tell -0 from 0, so there only the values agree.
    const options = bits ? { "exact": true, backend } : { "tolerance": 0, backend };
    await compare(device, graph, { fetches }, feeds, options);
    await compare(device, graph, { fetches }, feeds, { ...options, "fusion": false });
    const placed = onDevice(device, graph, { fetches }, /floor|ceil|round|sign|equal|mod|logical|isNaN|isFinite/, backend);
    check(placed.all, `on the device: ${placed.kernels}`);
});

add("isNaN and isFinite run on the host of \"webgl\", which sees no bits, and on the device of \"webgl2\"", async ({ device, backend }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const fetches = [ops.isNaN(ops.mul(x, 2)), ops.isFinite(ops.mul(x, 2))];
    const feeds = { "x": [[NaN, Infinity, -Infinity, 1, -0, 3e38, 2, -1], [2, 4]] };
    await compare(device, graph, { fetches }, feeds, { "exact": true, backend });
    const placed = onDevice(device, graph, { fetches }, /isNaN|isFinite/, backend);
    check(placed.all === (backend === "webgl2"), `${backend}: ${placed.kernels}`);
});

add("pow, sin, cos, erf, log1p, expm1, the remainder of floats and the activations' ops agree within float32 precision", async ({ device, backend }) => {
    const bits = backend === "webgl2";
    const random = new Random(29, "webgl math");
    const count = 64;
    const special = [-0, 0, 1e-6, -1e-6, 0.5, -0.5, 1, -1];
    const x = Array.from({ "length": count }, (_, i) => (i < special.length ? special[i] : random.normal() * 3));
    // Whole exponents among them, which a negative base may have; never 0 (a remainder by 0 is
    // NaN, which GLSL ES 1.00 keeps only where the GPU does).
    const whole = [2, -1, 1, 3, -2];
    const y = Array.from({ "length": count }, (_, i) => (i % 5 === 0 ? whole[(i / 5) % whole.length] : random.normal() * 2));
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, count / 2]);
    const b = ops.input("b", [BATCH, count / 2]);
    const positive = ops.add(ops.abs(a), 0.25);
    const tiny = ops.mul(a, 1e-3);
    const fetches = [
        tiny, ops.log1p(tiny), ops.expm1(tiny),
        ops.pow(positive, b), ops.pow(a, 2), ops.pow(a, 3), ops.pow(a, 0), ops.pow(positive, 0.5), ops.pow(positive, -1),
        ops.sin(a), ops.cos(a), ops.sin(ops.mul(a, 100)), ops.cos(ops.mul(a, 100)), ops.erf(a), ops.erf(ops.mul(a, 0.3)),
        ops.log1p(positive), ops.expm1(a), ops.mod(a, b), ops.mod(ops.mul(a, 10), 3), ops.mod(a, -0.75),
        ops.softplus(a), ops.mish(a), ops.selu(a), ops.logSigmoid(a), ops.hardSilu(a), ops.rsqrt(positive), ops.clip(a, -1, 1),
        // NaN and infinities, which only "webgl2" keeps: a negative base with a fractional
        // exponent, 0 to a negative one, and a remainder by 0.
        ...(bits ? [ops.pow(a, b), ops.pow(a, -1), ops.pow(ops.mul(a, 0), b), ops.mod(a, ops.mul(b, 0))] : [])
    ];
    const feeds = { "a": [x, [2, count / 2]], "b": [y, [2, count / 2]] };
    const [small, log1p, expm1] = await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, backend });
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, backend, "fusion": false });
    // Near 0, log1p and expm1 keep their digits: within float32 precision of the value itself.
    small.forEach((value, i) => {
        check(Math.abs(log1p[i] - Math.log1p(value)) <= 1e-6 * Math.abs(value) && Math.abs(expm1[i] - Math.expm1(value)) <= 1e-6 * Math.abs(value), `log1p and expm1 of ${value}: ${log1p[i]}, ${expm1[i]}`);
    });
    const placed = onDevice(device, graph, { fetches }, /./, backend);
    check(placed.all, `on the device: ${placed.kernels}`);
});

add("sin and cos of large arguments agree within float32 precision: the exact reduction", async ({ device, backend }) => {
    const values = largeArguments(37);
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 64]);
    const fetches = [ops.sin(x), ops.cos(x)];
    await compare(device, graph, { fetches }, { "x": [values, [values.length / 64, 64]] }, { "tolerance": 1e-6, backend });
    check(onDevice(device, graph, { fetches }, /sin|cos/, backend).all, "on the device");
});
