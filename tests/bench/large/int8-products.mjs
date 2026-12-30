// What 8-bit integer products would give on "vulkan" and "cuda" (step 1 of
// docs/plans/done/2026-12-17-int8-products.md): the products' template with int8 operands against
// itself with bfloat16 ones, at GPT-2 small's shapes, and what quantizing a product's bfloat16 input per row
// costs. An int8 product [M, K] x [N, K]^T has the bytes of the bfloat16 product [M, K/2] x
// [N, K/2]^T, so its kernel is the template's bfloat16 kernel of that size with its arithmetic
// changed: on "vulkan" the WGSL's matrix types (i8 operands of 16 x 32, i32 sums: the pipeline
// builds only where the driver has them), on "cuda" the PTX's mma (m16n8k32 of s8, whose register
// fragments hold the same bytes as m16n8k16's of bf16). The sums are read as the wrong type: this
// times the arithmetic, it checks nothing, and it depends on the text the template writes (it says
// so where that text changes). The operands are bytes of a fixed pattern, which the quantizing
// reads too. Each kernel is timed by the clock, back to back, the least of 5 runs of 30. A backend
// the machine lacks is passed over.
//
//   node tests/bench/large/int8-products.mjs                       both backends, GPT-2's shapes
//   node tests/bench/large/int8-products.mjs --backends cuda
//   node tests/bench/large/int8-products.mjs --shapes 4096,768,3072;8192,768,3072   M,K,N
//
// It runs the sources (src/), in Node 26.9 or later.

import "../../../src/index.js";
import cuda from "../../../src/backend/cuda/index.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import vulkan from "../../../src/backend/vulkan/index.js";
import { matrixProductPasses } from "../../../src/backend/vulkan/kernels/matrix-product.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";

const SHAPES = [[4096, 768, 2304], [4096, 768, 3072], [4096, 3072, 768], [4096, 768, 768]];

function parse(argv) {
    const options = { "backends": ["vulkan", "cuda"], "shapes": SHAPES };
    for (let index = 0; index < argv.length; index += 2) {
        const [name, value] = [argv[index], argv[index + 1]];
        if (name === "--backends") {
            options.backends = value.split(",");
        } else if (name === "--shapes") {
            options.shapes = value.split(";").map((shape) => shape.split(",").map(Number));
        } else {
            throw new Error(`Unknown option ${name}. See the comment at the top of this file.`);
        }
    }
    return options;
}

// The WGSL of an int8 product from that of the bfloat16 one of half its sum.
function int8Wgsl(source) {
    const changed = source
        .replaceAll("subgroup_matrix_left<bf16, 16, 16>", "subgroup_matrix_left<i8, 32, 16>")
        .replaceAll("subgroup_matrix_right<bf16, 16, 16>", "subgroup_matrix_right<i8, 16, 32>")
        .replaceAll("subgroup_matrix_result<f32, 16, 16>(0.0)", "subgroup_matrix_result<i32, 16, 16>(0i)");
    if (changed === source) {
        throw new Error("the template's WGSL has no bf16 matrices of 16 x 16 any more: this benchmark must follow it");
    }
    return changed;
}

// The PTX of an int8 product from that of the bfloat16 one: each mma's sums go through registers of
// b32 (an integer mma takes them so), moved from and to the f32 ones, which ptxas folds.
function int8Ptx(ptx) {
    let count = 0;
    const out = ptx.replace(/^(\s*)mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.bf16\.bf16\.f32 \{([^}]*)\}, \{([^}]*)\}, \{([^}]*)\}, \{([^}]*)\};$/gm, (line, indent, d, a, b, c) => {
        const [ds, cs] = [d, c].map((list) => list.split(",").map((reg) => reg.trim()));
        const base = count;
        count += 8;
        return [
            ...cs.map((reg, k) => `${indent}mov.b32 %qi${base + k}, ${reg};`),
            `${indent}mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {${ds.map((_, k) => `%qi${base + 4 + k}`).join(", ")}}, {${a}}, {${b}}, {${cs.map((_, k) => `%qi${base + k}`).join(", ")}};`,
            ...ds.map((reg, k) => `${indent}mov.b32 ${reg}, %qi${base + 4 + k};`)
        ].join("\n");
    });
    if (count === 0) {
        throw new Error("the template's PTX has no mma of bf16 any more: this benchmark must follow it");
    }
    return out.replace(/\{\n/, `{\n    .reg .b32 %qi<${count}>;\n`);
}

// A kernel that quantizes a row-major bfloat16 input of rows of `width` per row: the largest
// magnitude of the row, then its values as int8 codes of that over 127, four to a word, and the
// row's scale. One workgroup a row, which reads the row twice (the second time from the cache).
function quantizeWgsl(width) {
    const values = [
        "        let w0 = input0[base + 2u * g];",
        "        let w1 = input0[base + 2u * g + 1u];",
        "        let v = vec4f(bitcast<f32>(w0 << 16u), bitcast<f32>(w0 & 0xffff0000u), bitcast<f32>(w1 << 16u), bitcast<f32>(w1 & 0xffff0000u));"
    ];
    return [
        "@group(0) @binding(0) var<storage, read> input0: array<u32>;",
        "@group(0) @binding(1) var<storage, read_write> codes: array<u32>;",
        "@group(0) @binding(2) var<storage, read_write> scales: array<f32>;",
        "var<workgroup> partial: array<f32, 256>;",
        "@compute @workgroup_size(256)",
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lid: u32) {",
        "    let row = group.x;",
        `    let base = row * ${width / 2}u;`,
        "    var largest = 0.0;",
        `    for (var g = lid; g < ${width / 4}u; g += 256u) {`,
        ...values,
        "        largest = max(largest, max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));",
        "    }",
        "    partial[lid] = largest;",
        "    workgroupBarrier();",
        "    for (var w = 128u; w > 0u; w = w / 2u) {",
        "        if (lid < w) { partial[lid] = max(partial[lid], partial[lid + w]); }",
        "        workgroupBarrier();",
        "    }",
        "    let amax = partial[0];",
        "    let inverse = select(0.0, 127.0 / amax, amax > 0.0);",
        `    for (var g = lid; g < ${width / 4}u; g += 256u) {`,
        ...values,
        "        let q = vec4<i32>(clamp(round(v * inverse), vec4f(-127.0), vec4f(127.0)));",
        `        codes[row * ${width / 4}u + g] = (u32(q.x) & 0xffu) | ((u32(q.y) & 0xffu) << 8u) | ((u32(q.z) & 0xffu) << 16u) | ((u32(q.w) & 0xffu) << 24u);`,
        "    }",
        "    if (lid == 0u) { scales[row] = amax / 127.0; }",
        "}"
    ].join("\n");
}

// The least time of `run()` (which queues work writing `output`), back to back, in ms.
async function timed(device, run, output) {
    const finish = async () => {
        const one = device.read(output, "float32", 1);
        await device.submit();
        await one;
    };
    for (let start = performance.now(); performance.now() - start < 1500;) {
        for (let r = 0; r < 10; r++) {
            run();
        }
        await finish();
    }
    const times = [];
    for (let k = 0; k < 5; k++) {
        const start = performance.now();
        for (let r = 0; r < 30; r++) {
            run();
        }
        await finish();
        times.push((performance.now() - start) / 30);
    }
    return Math.min(...times);
}

const pattern = (bytes) => Uint8Array.from({ "length": bytes }, (_, k) => (k * 2654435761 >>> 13) & 255);

async function measure(device, name, [M, K, N]) {
    const passOf = (inner) => {
        const node = { "op": "matmulTransposed", "attrs": { "axesA": null, "axesB": [1, 0] }, "inputs": [{ "shape": [M, inner], "dtype": "bfloat16" }, { "shape": [N, inner], "dtype": "bfloat16" }], "output": { "shape": [M, N], "dtype": "bfloat16" } };
        const { passes } = matrixProductPasses(node, device.target);
        return passes.length === 1 ? passes[0] : null;
    };
    const [a, b, c, codes, scales] = [M * K * 2, N * K * 2, M * N * 2, M * K, M * 4].map((bytes) => device.allocate(bytes));
    device.write(a, pattern(M * K * 2), "uint8");
    device.write(b, pattern(N * K * 2), "uint8");
    const addresses = [a, b, c].map((buffer) => BigInt(buffer.address));
    const constants = new Uint8Array(BigUint64Array.from(addresses).buffer);
    const [bf16, half] = [passOf(K), passOf(K / 2)];
    const result = { "shape": [M, K, N], "bf16": null, "int8": null, "quantize": null, "note": "" };
    if (bf16 === null || half === null) {
        result.note = "a split product, which this benchmark does not take";
    } else {
        const pipeline = device.pipeline(compileWgsl(bf16.source, device.target).words);
        result.bf16 = await timed(device, () => device.dispatch(pipeline, constants, bf16.workgroups), c);
        try {
            if (name === "vulkan") {
                const int8 = device.pipeline(compileWgsl(int8Wgsl(half.source), device.target).words);
                result.int8 = await timed(device, () => device.dispatch(int8, constants, half.workgroups), c);
            } else {
                const { ptx, workgroupSize } = writePtx(compileWgsl(half.source, device.target).words, { "capability": device.target.capability, "isa": device.target.isa });
                const source = int8Ptx(ptx);
                result.int8 = await timed(device, () => device.launch(source, "main", half.workgroups, workgroupSize, addresses), c);
            }
        } catch (error) {
            result.note = `int8 refused: ${error.message.split("\n")[0].slice(0, 160)}`;
        }
        // Quantizing the product's input, [M, K] of bfloat16, into its codes and scales.
        const quantize = device.pipeline(compileWgsl(quantizeWgsl(K), device.target).words);
        const bound = new Uint8Array(BigUint64Array.from([a, codes, scales].map((buffer) => BigInt(buffer.address))).buffer);
        result.quantize = await timed(device, () => device.dispatch(quantize, bound, [M, 1, 1], { "reads": [], "writes": [] }), scales);
    }
    [a, b, c, codes, scales].forEach((buffer) => device.free(buffer));
    return result;
}

const options = parse(process.argv.slice(2));
for (const name of options.backends) {
    let device;
    try {
        device = await (name === "cuda" ? cuda : vulkan).createDevice({});
    } catch (error) {
        console.log(`\n"${name}" passed over: ${error.message.split("\n")[0]}`);
        continue;
    }
    console.log(`\n"${name}": ms, TFLOPS or TOPS; int8 with quantizing its input per row (a pass of its own) against bfloat16`);
    console.log(`${"M x K x N".padEnd(18)} ${"bfloat16".padStart(14)} ${"int8".padStart(14)} ${"quantize".padStart(9)} ${"int8 alone".padStart(10)} ${"with it".padStart(8)}`);
    for (const shape of options.shapes) {
        const { bf16, int8, quantize, note } = await measure(device, name, shape);
        const ops = 2 * shape[0] * shape[1] * shape[2];
        const rate = (ms) => (ms === null ? "" : `${ms.toFixed(3)} (${(ops / ms / 1e9).toFixed(0)})`);
        const ratio = (ms) => (int8 === null ? "" : `${(bf16 / ms).toFixed(2)}x`);
        console.log(`${shape.join(" x ").padEnd(18)} ${rate(bf16).padStart(14)} ${rate(int8).padStart(14)} ${(quantize === null ? "" : quantize.toFixed(3)).padStart(9)} ${ratio(int8).padStart(10)} ${ratio(int8 + quantize).padStart(8)}${note ? `  ${note}` : ""}`);
    }
}
process.exit(0);
