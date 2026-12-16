// The "cuda" backend's writer of PTX from SPIR-V (src/backend/cuda/ptx/), without a GPU: the
// element-wise kernel of every op in every dtype is written as one kernel of one parameter, its
// functions inlined, its float arithmetic IEEE's; and the ISA a kernel is written at. That the
// driver compiles and runs what it writes, as "vulkan" runs the SPIR-V, is the GPU cases'
// (tests/cuda/: the conformance sweep, the compiler's and the element-wise cases).

import assert from "node:assert/strict";
import { test } from "node:test";
import { isaFor, writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { elementwiseKernels } from "./elementwise-kernels.js";

// What a "cuda" device's kernels are made for (src/backend/cuda/device/target.js): every feature.
const TARGET = Object.freeze({
    "float64": true, "float16": true, "int16": true, "int8": true, "maxWorkgroups": 65535,
    "signedZeroInfNanPreserve": { "16": true, "32": true, "64": true }, "denormPreserve": { "16": true, "32": true, "64": true }
});
const RTX_3090 = { "capability": [8, 6], "isa": "9.5" };

test("the element-wise kernel of every op in every dtype is one PTX kernel, its push constants its parameter, its floats IEEE's", () => {
    const kernels = Object.entries(elementwiseKernels(TARGET));
    assert.ok(kernels.length > 250, `${kernels.length} kernels`);
    for (const [label, words] of kernels) {
        const { ptx, workgroupSize, paramBytes } = writePtx(words, RTX_3090);
        assert.match(ptx, /^\.version 7\.1\n\.target sm_86\n\.address_size 64\n\n\.visible \.entry main\(\.param \.align 8 \.b8 constants\[\d+\]\)/, label);
        assert.ok(paramBytes >= 8 && paramBytes % 8 === 0, `${label}: ${paramBytes} bytes of addresses`);
        assert.ok(workgroupSize.length === 3 && workgroupSize.reduce((product, size) => product * size, 1) <= 1024, `${label}: a block of at most 1024 threads`);
        assert.doesNotMatch(ptx, /undefined|NaN|\.ftz|\bcall\b/, `${label}: whole, without flushing, its functions inlined`);
        assert.doesNotMatch(ptx, /(add|sub|mul|div)\.f(32|64) /, `${label}: every float operation rounded as IEEE 754 says (.rn)`);
    }
});

test("functions are inlined where they are called, and a loop's phis are set through temporaries", () => {
    const source = [
        "fn twice(x: u32) -> u32 { return x + x; }",
        "@group(0) @binding(0) var<storage, read_write> data: array<u32>;",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        "    var a = data[id.x];",
        "    var b = 1u;",
        "    for (var k = 0u; k < 3u; k++) { let t = a; a = twice(b); b = t; }",
        "    data[id.x] = a + b;",
        "}"
    ].join("\n");
    const { ptx } = writePtx(compileWgsl(source, TARGET).words, RTX_3090);
    assert.doesNotMatch(ptx, /\.func|\bcall\b/, "no functions of PTX");
    assert.equal((ptx.match(/add\.u32 %r\d+, (%r\d+), \1;/g) ?? []).length, 1, "twice(), inlined once where it is called");
    assert.match(ptx, /\$L\d+:\n(    mov\.b32 %r\d+, %r\d+;\n)+/, "a block that starts by setting its phis from their temporaries");
});

test("a kernel is written at the oldest PTX ISA that has the GPU's target, 7.0 at least, and refused above the driver's", () => {
    assert.equal(isaFor([5, 2], "8.0"), "7.0");
    assert.equal(isaFor([7, 5], "8.0"), "7.0");
    assert.equal(isaFor([8, 6], "9.5"), "7.1");
    assert.equal(isaFor([8, 9], "8.0"), "7.8");
    assert.equal(isaFor([12, 0], "9.0"), "8.7");
    assert.throws(() => isaFor([12, 0], "8.0"), /needs ISA 8\.7, and the driver \(or the "ptx" option\) takes 8\.0 at most/);
});
