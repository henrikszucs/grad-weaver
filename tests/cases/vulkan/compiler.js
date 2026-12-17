// Vulkan cases: WGSL compiled to SPIR-V by the "vulkan" backend's compiler (src/backend/vulkan/
// wgsl/) runs as WGSL means it: functions, loops of every kind, if and switch, && kept short
// before an index; integers divided by 0 and the most negative by -1, signed remainders (which
// NVIDIA's driver gets wrong as SPIR-V's OpSRem), shifts by their width or more, floats converted
// to integers saturated as Dawn's compiler of WGSL does; integers divided by constants (which
// "cuda" writes as shifts and multiplies); round() of halves to even (which lavapipe's RoundEven
// gets wrong for f64); and the float64 functions of kernels/math64.js within
// float64's precision of JavaScript's Math across float64's range, sin and cos of the largest
// numbers too. Run in Node by tests/vulkan/vulkan-compiler.test.js, and on "cuda", whose writer of
// PTX they test too, by tests/cuda/cuda-compiler.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { erf } from "../../../src/ops/reference/functions.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { Shader } from "../../../src/backend/vulkan/kernels/shader.js";
import { caseList, check, gpuBackend, same } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();


/**
 * Runs `main` over `count` invocations on a device: `inputs` are [array, storage type] (bound
 * first), `outputs` [length, storage type, typed array]. Resolves to the outputs' values.
 */
async function runKernel(device, { helpers = "", body, count, inputs, outputs }) {
    const bindings = [
        ...inputs.map(([, type], k) => `@group(0) @binding(${k}) var<storage, read> in${k}: array<${type}>;`),
        ...outputs.map(([, type], k) => `@group(0) @binding(${inputs.length + k}) var<storage, read_write> out${k}: array<${type}>;`)
    ];
    const source = [helpers, ...bindings, "@compute @workgroup_size(64)", "fn main(@builtin(global_invocation_id) id: vec3u) {", "    let i = id.x;", `    if (i >= ${count}u) { return; }`, body, "}"].join("\n");
    const pipeline = device.pipeline(compileWgsl(source, device.target).words);
    const buffers = [...inputs.map(([array]) => array.byteLength), ...outputs.map(([length, , Type]) => length * Type.BYTES_PER_ELEMENT)].map((bytes) => device.allocate(bytes));
    inputs.forEach(([array], k) => device.write(buffers[k], array, { "Float64Array": "float64", "Float32Array": "float32", "Int32Array": "int32", "Uint32Array": "uint32" }[array.constructor.name]));
    device.dispatch(pipeline, new Uint8Array(BigUint64Array.from(buffers, (buffer) => buffer.address).buffer), [Math.ceil(count / 64), 1, 1]);
    const reads = outputs.map(([length, , Type], k) => device.read(buffers[inputs.length + k], { "Float64Array": "float64", "Float32Array": "float32", "Int32Array": "int32", "Uint32Array": "uint32" }[Type.name], length));
    await device.submit();
    const results = await Promise.all(reads);
    buffers.forEach((buffer) => device.free(buffer));
    return results.map((values) => Array.from(values));
}

// On a device of the backend the runner names: "vulkan", or "cuda", which writes the SPIR-V as PTX.
const onDevice = (run) => onResource({ "backend": gpuBackend.name, "options": {} }, (resource) => run(getResource(resource).device));

add("functions, loops of every kind, if and switch, and && kept short before an index, as WGSL runs them", () => onDevice(async (device) => {
    const helpers = [
        "fn triangle(n: u32) -> u32 { var s = 0u; for (var k = 1u; k <= n; k++) { s += k; } return s; }",
        "fn collatz(start: u32) -> u32 { var n = start; var steps = 0u; while (n != 1u) { if (n % 2u == 0u) { n = n / 2u; } else { n = 3u * n + 1u; } steps++; } return steps; }",
        "fn digits(x: u32) -> u32 { var n = x; var count = 0u; loop { count++; n = n / 10u; continuing { break if n == 0u; } } return count; }",
        "fn kind(x: u32) -> u32 { switch x % 4u { case 0u: { return 10u; } case 1u, 2u: { return 20u; } default: { return 30u; } } }",
        "fn firstOver(limit: f32) -> u32 { var k = 0u; loop { if (k >= 8u) { break; } if (in0[k] > limit) { return k; } k = k + 1u; } return 99u; }"
    ].join("\n");
    const count = 40;
    const values = Float32Array.from({ "length": count }, (_, k) => (k * 7) % 11 - 3);
    const [triangle, collatz, digits, kind, guarded, first] = await runKernel(device, {
        helpers, count,
        "body": [
            "    out0[i] = triangle(i);",
            "    out1[i] = collatz(i + 1u);",
            "    out2[i] = digits(i * 997u);",
            "    out3[i] = kind(i);",
            "    out4[i] = select(0u, 1u, i < 30u && in0[i] > 0.0);",
            "    out5[i] = firstOver(f32(i % 6u));"
        ].join("\n"),
        "inputs": [[values, "f32"]],
        "outputs": [[count, "u32", Uint32Array], [count, "u32", Uint32Array], [count, "u32", Uint32Array], [count, "u32", Uint32Array], [count, "u32", Uint32Array], [count, "u32", Uint32Array]]
    });
    const steps = (start) => {
        let n = start;
        let k = 0;
        for (; n !== 1; k++) {
            n = n % 2 === 0 ? n / 2 : 3 * n + 1;
        }
        return k;
    };
    const at = Array.from({ "length": count }, (_, k) => k);
    same(triangle, at.map((k) => (k * (k + 1)) / 2), "a for loop");
    same(collatz, at.map((k) => steps(k + 1)), "a while loop with if and else");
    same(digits, at.map((k) => String(k * 997).length), "a loop with its continuing and break if");
    same(kind, at.map((k) => [10, 20, 20, 30][k % 4]), "switch, with a case of two selectors and default");
    same(guarded, at.map((k) => Number(k < 30 && values[k] > 0)), "&& before an index");
    same(first, at.map((k) => {
        const found = Array.from(values.slice(0, 8)).findIndex((value) => value > k % 6);
        return found < 0 ? 99 : found;
    }), "a return and a break from inside a loop");
}));

add("integers as WGSL has them: by 0 and the most negative by -1, signed remainders, shifts past the width, floats converted saturated", () => onDevice(async (device) => {
    const a = Int32Array.of(7, -7, 7, -7, 5, -(2 ** 31), -(2 ** 31), 2 ** 31 - 1, 0, -1, 100, -100);
    const b = Int32Array.of(3, 3, -3, -3, 0, -1, 1, 0, 5, 3, 33, 31);
    const floats = Float32Array.of(3e9, -3e9, NaN, -2.75, 2.75, Infinity, -Infinity, 1e-40, -0.5, 2147483520, 5e9, -5);
    const count = a.length;
    const [quotients, remainders, unsignedDivision, shifts, toInt, toUint] = await runKernel(device, {
        count,
        "body": [
            "    out0[i] = in0[i] / in1[i];",
            "    out1[i] = in0[i] % in1[i];",
            "    out2[i] = bitcast<u32>(in0[i]) / bitcast<u32>(in1[i]) + bitcast<u32>(in0[i]) % bitcast<u32>(in1[i]);",
            "    out3[i] = (in0[i] << bitcast<u32>(in1[i])) ^ (in0[i] >> bitcast<u32>(in1[i]));",
            "    out4[i] = i32(in2[i]);",
            "    out5[i] = u32(in2[i]);"
        ].join("\n"),
        "inputs": [[a, "i32"], [b, "i32"], [floats, "f32"]],
        "outputs": [[count, "i32", Int32Array], [count, "i32", Int32Array], [count, "u32", Uint32Array], [count, "i32", Int32Array], [count, "i32", Int32Array], [count, "u32", Uint32Array]]
    });
    const pairs = Array.from(a, (x, k) => [x, b[k]]);
    // WGSL: the dividend where the divisor is 0 or the quotient overflows, and a remainder of 0.
    const bad = (x, y) => y === 0 || (x === -(2 ** 31) && y === -1);
    same(quotients, pairs.map(([x, y]) => (bad(x, y) ? x : Math.trunc(x / y) + 0)), "signed quotients");
    same(remainders, pairs.map(([x, y]) => (bad(x, y) ? 0 : x % y) || 0), "signed remainders, the dividend's sign");
    same(unsignedDivision, pairs.map(([x, y]) => {
        const [p, q] = [x >>> 0, y >>> 0];
        return q === 0 ? (p + 0) >>> 0 : (Math.trunc(p / q) + (p % q)) >>> 0;
    }), "unsigned quotients and remainders");
    same(shifts, pairs.map(([x, y]) => (x << (y & 31)) ^ (x >> (y & 31))), "shifts count modulo 32");
    // Saturated at the floats nearest the type's ends that it holds, as Dawn's compiler of WGSL does.
    same(toInt, Array.from(floats, (x) => (Number.isNaN(x) ? 0 : Math.max(-(2 ** 31), Math.min(2147483520, Math.trunc(x))) + 0)), "f32 to i32: saturated, NaN 0");
    same(toUint, Array.from(floats, (x) => (Number.isNaN(x) ? 0 : Math.max(0, Math.min(4294967040, Math.trunc(x))))), "f32 to u32: saturated, NaN 0");
}));

// Divisions and remainders by constants, which "cuda"'s writer of PTX makes shifts, masks and
// multiplies (byConstant() in src/backend/cuda/ptx/arithmetic.js): unsigned by powers of two and
// by others, small and large; signed by powers of two, toward zero.
add("integers divided by constants: unsigned by any, signed by powers of two, as the host divides them", () => onDevice(async (device) => {
    const unsigned = [3, 7, 10, 255, 256, 641, 1000, 65535, 1000003, 2 ** 31 - 1, 2 ** 31 + 1, 4294967295];
    const powers = [2, 8, 256];
    const values = Uint32Array.from([0, 1, 2, 3, 254, 255, 256, 257, 999, 1000, 65534, 65535, 65536, 1000002, 1000003, 2 ** 31 - 1, 2 ** 31, 2 ** 31 + 1, 2 ** 32 - 2, 2 ** 32 - 1, 123456789, 3141592653]);
    const count = values.length;
    const lines = [
        ...unsigned.flatMap((d, j) => [`    out0[i * ${unsigned.length}u + ${j}u] = in0[i] / ${d}u;`, `    out1[i * ${unsigned.length}u + ${j}u] = in0[i] % ${d}u;`]),
        ...powers.flatMap((d, j) => [`    out2[i * ${powers.length}u + ${j}u] = bitcast<i32>(in0[i]) / ${d}i;`, `    out3[i * ${powers.length}u + ${j}u] = bitcast<i32>(in0[i]) % ${d}i;`])
    ];
    const [quotients, remainders, signedQuotients, signedRemainders] = await runKernel(device, {
        count, "body": lines.join("\n"),
        "inputs": [[values, "u32"]],
        "outputs": [[count * unsigned.length, "u32", Uint32Array], [count * unsigned.length, "u32", Uint32Array], [count * powers.length, "i32", Int32Array], [count * powers.length, "i32", Int32Array]]
    });
    const each = (divisors, of) => Array.from(values, (x) => divisors.map((d) => of(x, d))).flat();
    same(quotients, each(unsigned, (x, d) => Math.floor(x / d)), "unsigned quotients");
    same(remainders, each(unsigned, (x, d) => x % d), "unsigned remainders");
    same(signedQuotients, each(powers, (x, d) => Math.trunc((x | 0) / d) + 0), "signed quotients, toward zero");
    same(signedRemainders, each(powers, (x, d) => ((x | 0) % d) + 0), "signed remainders, the dividend's sign");
}));

// round() as WGSL has it: to the nearest whole number, halves to even, the sign kept at 0.
const roundEven = (x) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));

// A fixed bug: lavapipe's RoundEven of f64 (Mesa 25.0) rounded 1.5 to 1 beside some values in the
// same vector (the conformance sweep's edges), to 2 beside others; f64's round is the compiler's own.
add("round() of f64 and f32 takes halves to even, keeps -0, and leaves NaN, the infinities and large numbers", () => onDevice(async (device) => {
    const values = [0, -0, 1, -1, 0.5, -0.5, 1.5, -2.5, 3, -7.75, 0.1, -0.3, 100.25, 2.5, 3.5, -1.5, -3.5, 4.5, 1.4999999999999998,
        2.5000000000000004, 0.49999999999999994, 2 ** 52 - 0.5, 2 ** 52 + 1, 2 ** 53, -(2 ** 52) + 0.5, 1e300, -1e300, 5e-324, NaN, Infinity, -Infinity];
    const [f64, f32] = await runKernel(device, {
        "count": values.length,
        "body": ["    out0[i] = round(in0[i]);", "    out1[i] = round(in1[i]);"].join("\n"),
        "inputs": [[Float64Array.from(values), "f64"], [Float32Array.from(values), "f32"]],
        "outputs": [[values.length, "f64", Float64Array], [values.length, "f32", Float32Array]]
    });
    same(f64, values.map(roundEven), "f64");
    same(f32, Array.from(Float32Array.from(values), roundEven), "f32");
}));

// The floored remainder, exactly: JavaScript's % is the truncated one, exact.
function floored(a, b) {
    const r = a % b;
    return r !== 0 && (r < 0) !== (b < 0) ? r + b : r;
}

// Numbers across float64's range, both signs: powers of ten from 1e-300 to 1e300 with digits
// of their own, and those near 0 and 1.
function wide() {
    const values = [0, -0, 1, -1, 0.5, 1e-10, -3e-7, 0.999, 1.001, 2.5, -7.75, 100, 1e5, 2 ** 20, 2 ** 20 + 0.5, 3.4e38, 1e300, -1e300, 5e-324, 2.2e-308];
    for (let exponent = -300; exponent <= 300; exponent += 7) {
        values.push(1.2345678901234567 * 10 ** exponent, -9.87654321 * 10 ** (exponent + 3));
    }
    return Float64Array.from(values);
}

add("float64's exp, log, log1p, expm1, tanh, sigmoid, erf, pow, mod, sin and cos are within float64's precision of the host across its range", () => onDevice(async (device) => {
    check(device.target.float64, "the device has float64");
    const x = wide();
    const y = Float64Array.from(x, (value, k) => [2, -0.5, 3, 1.5, -2, 0.25, 7][k % 7] * (k % 3 === 0 ? 1 : value / 3 || 1));
    const shader = new Shader(device.target);
    const calls = {
        "exp": (a) => Math.exp(a), "log": (a) => Math.log(a), "log1p": (a) => Math.log1p(a), "expm1": (a) => Math.expm1(a),
        "tanh": (a) => Math.tanh(a), "sigmoid": (a) => 1 / (1 + Math.exp(-a)), "erf": (a) => erf(a), "sin": (a) => Math.sin(a),
        "cos": (a) => Math.cos(a), "pow": (a, b) => Math.pow(a, b), "mod": floored
    };
    const expression = {
        "exp": "expF64(a)", "log": "logF64(a)", "log1p": "log1pF64(a)", "expm1": "expm1F64(a)", "tanh": "tanhF64(a)", "sigmoid": "sigmoidF64(a)",
        "erf": "erfF64(a)", "sin": "trigF64(a, false)", "cos": "trigF64(a, true)", "pow": "powF64(a, b)", "mod": "modF64(a, b)"
    };
    const names = Object.keys(expression);
    names.forEach((name) => shader.math64(`${name === "sin" || name === "cos" ? "trig" : name}F64`));
    const [...results] = await runKernel(device, {
        "helpers": shader.source([]),
        "count": x.length,
        "body": ["    let a = in0[i];", "    let b = in1[i];", ...names.map((name, k) => `    out${k}[i] = ${expression[name]};`)].join("\n"),
        "inputs": [[x, "f64"], [y, "f64"]],
        "outputs": names.map(() => [x.length, "f64", Float64Array])
    });
    names.forEach((name, k) => {
        const misses = [];
        results[k].forEach((actual, index) => {
            const expected = calls[name](x[index], y[index]);
            // A subnormal input may be flushed to zero by the GPU's float64 arithmetic.
            const flushedInput = Math.abs(x[index]) < 2.3e-308 && x[index] !== 0;
            const close = Object.is(actual, expected) || (Number.isNaN(actual) && Number.isNaN(expected))
                || Math.abs(actual - expected) <= 1e-12 * Math.max(1, Math.abs(expected));
            if (!close && !flushedInput) {
                misses.push(`${name}(${x[index]}${name === "pow" || name === "mod" ? `, ${y[index]}` : ""}): ${actual}, not ${expected}`);
            }
        });
        check(misses.length === 0, misses.slice(0, 5).join("; "));
    });
}));
