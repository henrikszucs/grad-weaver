// WebGL cases: the kernels on float32, against the interpreter within float32 precision, the
// device's memory (other dtypes: dtypes.js), and choosing a GPU. Each case runs on "webgl2" and
// on "webgl" ({ device, single, backend }: `single` draws one output at a time, as WebGL 1
// without WEBGL_draw_buffers does).

import gw from "../../src/index.js";
import { webgl, webgl2 } from "../../src/backend/webgl/index.js";
import { BATCH } from "../../src/core/graph/batch.js";
import { Random } from "../../src/core/random.js";
import { caseList, check, newGraph, compare, kernelsOf, rejects } from "../webgpu-cases/checks.js";

export const { cases, add } = caseList();

const random = new Random(41, "webgl cases");
const normals = (count, scale = 1) => Array.from({ "length": count }, () => random.normal() * scale);
const sizeOf = (shape) => shape.reduce((product, size) => product * size, 1);

add("values of any count go to the device and back: across rows of the texture, and none", async ({ device }) => {
    for (const count of [0, 1, 3, 64, 1000, 4097, 70000]) {
        const values = Float32Array.from(normals(count));
        const buffer = device.allocate(device.byteLength("float32", Math.max(count, 1)));
        device.write(buffer, values, "float32");
        const read = device.read(buffer, "float32", count);
        await device.submit();
        check(Array.from(await read).every((value, index) => Object.is(value, values[index])) && (await read).length === count, `${count} values`);
        device.free(buffer);
    }
    // Written, copied and read back, special values stay as they are: where texels are words or
    // bytes, every bit (NaN's payload, subnormals); in float textures the values they promise.
    const bits = Uint32Array.of(0x80000000, 0x7f800000, 0xff800000, 0x7f7fffff, 0x7fc12345, 0xffc00001, 0x00000001, 0x007fffff);
    const exact = device.target.texels !== "floats";
    const special = new Float32Array(bits.buffer, 0, exact ? bits.length : 4);
    const bytes = device.byteLength("float32", special.length);
    const [source, target] = [device.allocate(bytes), device.allocate(bytes)];
    device.write(source, special, "float32");
    device.copy(source, target, bytes);
    const reads = [device.read(source, "float32", special.length), device.read(target, "float32", special.length)];
    await device.submit();
    for (const read of await Promise.all(reads)) {
        const got = Array.from(new Uint32Array(read.buffer, read.byteOffset, read.length));
        check(got.every((word, index) => word === bits[index]), `bits ${got.map((word) => word.toString(16))}`);
    }
    device.free(source);
    device.free(target);
});

add("every element-wise op agrees with the reference, alone and fused, with broadcasting", async ({ device, backend }) => {
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, 6]);
    const b = ops.input("b", [BATCH, 6]);
    const row = ops.input("row", [6]);
    const positive = ops.input("positive", [BATCH, 6]);
    const fetches = [
        ops.add(a, b), ops.sub(a, row), ops.mul(a, 2.5), ops.div(a, ops.add(ops.abs(b), 1)),
        ops.maximum(a, b), ops.minimum(a, row), ops.neg(a), ops.abs(a), ops.relu(a),
        ops.sqrt(positive), ops.exp(a), ops.log(positive), ops.tanh(ops.mul(a, 4)), ops.sigmoid(ops.mul(a, 8)),
        // A chain, which becomes one draw with several outputs.
        ops.mul(ops.add(ops.mul(a, b), row), 0.1)
    ];
    const feeds = {
        "a": [normals(18, 2), [3, 6]],
        "b": [normals(18, 2), [3, 6]],
        "row": [normals(6), [6]],
        "positive": [normals(18).map((value) => Math.abs(value) + 0.25), [3, 6]]
    };
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, backend });
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, backend, "fusion": false });
});

add("a fused group with more outputs than a draw writes is drawn again for the rest", async ({ single, backend }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [5, 7]);
    const doubled = ops.mul(x, 2);
    const fetches = [doubled, ops.add(doubled, 1), ops.exp(ops.mul(doubled, 0.25)), ops.neg(doubled)];
    await compare(single, graph, { fetches }, { "x": [normals(35), [5, 7]] }, { "tolerance": 1e-5, backend });
    const plan = kernelsOf(single, graph, { fetches }, 2, {}, backend);
    check(plan.nodes.some((node) => node.kernel === `${backend}.generated`), `a fused unit: ${plan.nodes.map((node) => node.kernel).join(", ")}`);
});

add("matmul: shapes of any size, a matrix applied to the last axis, and batches of products", async ({ device, backend }) => {
    for (const [rows, inner, columns] of [[1, 1, 1], [3, 5, 2], [17, 33, 5], [64, 128, 64], [2, 300, 40], [40, 7, 1]]) {
        const { graph, ops } = newGraph();
        const a = ops.input("a", [rows, inner]);
        const b = ops.input("b", [inner, columns]);
        await compare(device, graph, { "fetches": [ops.matmul(a, b)] }, {
            "a": [normals(rows * inner), [rows, inner]],
            "b": [normals(inner * columns), [inner, columns]]
        }, { "tolerance": 1e-4, backend });
    }
    const { graph, ops } = newGraph();
    const sequence = ops.input("sequence", [BATCH, 4, 6]);
    const weights = ops.input("weights", [6, 3]);
    const left = ops.input("left", [2, 3, 5]);
    const right = ops.input("right", [2, 5, 4]);
    await compare(device, graph, { "fetches": [ops.matmul(sequence, weights), ops.matmul(left, right), ops.matmul(ops.transpose(weights), ops.transpose(ops.input("other", [5, 6])))] }, {
        "sequence": [normals(2 * 4 * 6), [2, 4, 6]],
        "weights": [normals(18), [6, 3]],
        "left": [normals(30), [2, 3, 5]],
        "right": [normals(40), [2, 5, 4]],
        "other": [normals(30), [5, 6]]
    }, { "tolerance": 1e-4, backend });
});

add("reductions: any axes, kept dimensions, short and long sums, the largest values, and means", async ({ device, backend }) => {
    const shape = [3, 4, 5, 6];
    const values = normals(sizeOf(shape));
    for (const axes of [[0], [1], [3], [0, 2], [1, 3], [0, 1, 2, 3], null]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", shape);
        const fetches = [ops.reduceSum(x, axes), ops.reduceMean(x, axes, true), ops.reduceMax(x, axes)];
        await compare(device, graph, { fetches }, { "x": [values, shape] }, { "tolerance": 1e-5, backend });
    }
    const { graph, ops } = newGraph();
    const long = ops.input("long", [2, 5000]);
    await compare(device, graph, { "fetches": [ops.reduceSum(long, [1]), ops.reduceMax(long, [1])] }, { "long": [normals(10000), [2, 5000]] }, { "tolerance": 1e-4, backend });
});

add("transpose, broadcastTo, slice and concat move elements as the reference does", async ({ device, backend }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2, 3, 4]);
    const y = ops.input("y", [2, 1, 4]);
    const fetches = [
        ops.transpose(x, [2, 0, 1]), ops.transpose(x),
        ops.broadcastTo(y, [2, 3, 4]), ops.broadcastTo(ops.input("scalar", []), [3, 2]),
        ops.slice(x, 1, 1, 2), ops.slice(x, -1, 0, 3),
        ops.concat([x, y], 1), ops.concat([y, x, y], 1), ops.concat([x, x], 0), ops.concat([x, x], 2)
    ];
    await compare(device, graph, { fetches }, { "x": [normals(24), [2, 3, 4]], "y": [normals(8), [2, 1, 4]], "scalar": [[1.5], []] }, { "tolerance": 0, backend });
});

add("convolutions: conv2d, its transpose and its kernel gradient, over strides and both paddings", async ({ device, backend }) => {
    for (const [strides, padding, kernelSize] of [[[1, 1], "same", 3], [[2, 2], "valid", 3], [[2, 1], "same", 2], [[1, 1], "valid", 1]]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 7, 6, 3]);
        const kernel = ops.input("kernel", [kernelSize, kernelSize, 3, 4]);
        const convolved = ops.conv2d(x, kernel, strides, padding);
        const gradient = ops.input("gradient", convolved.shape);
        const fetches = [
            convolved,
            ops.conv2dTranspose(gradient, kernel, [7, 6], strides, padding),
            ops.conv2dKernelGradient(x, gradient, [kernelSize, kernelSize], strides, padding)
        ];
        const outShape = [2, ...convolved.shape.slice(1)];
        await compare(device, graph, { fetches }, {
            "x": [normals(2 * 7 * 6 * 3), [2, 7, 6, 3]],
            "kernel": [normals(kernelSize * kernelSize * 12), [kernelSize, kernelSize, 3, 4]],
            "gradient": [normals(sizeOf(outShape)), outShape]
        }, { "tolerance": 1e-4, backend });
    }
});

add("a step of composite ops, bools and a gather stays on the device; int32 on the host of \"webgl\"", async ({ device, backend }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 5]);
    const indices = ops.input("indices", [BATCH], "int32");
    const table = ops.input("table", [4, 5]);
    const fetches = [
        ops.softmax(x), ops.logSoftmax(x), ops.variance(x, [1]),
        ops.gather(table, indices), ops.select(ops.greater(x, 0), x, ops.mul(x, 0.5))
    ];
    await compare(device, graph, { fetches }, {
        "x": [normals(15, 3), [3, 5]],
        "indices": [[3, 0, 2], [3], "int32"],
        "table": [normals(20), [4, 5]]
    }, { "tolerance": 1e-5, backend });
    // Everything runs on the device but, on "webgl", which holds no int32, the gather.
    const onHost = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes
        .filter((node) => !node.kernel.startsWith(`${backend}.`) && !node.kernel.startsWith("("))
        .map((node) => `${node.op}: ${node.kernel}`);
    check(onHost.join() === (backend === "webgl" ? "gather: js.gather.reference" : ""), `on the host: ${onHost.join(", ")}`);
});

add("an allocation larger than the textures can be fails with OutOfMemoryError", async ({ device }) => {
    let failure = null;
    try {
        device.allocate(device.byteLength("float32", (device.target.maxTextureSize + 1) * device.target.maxTextureSize));
    } catch (error) {
        failure = error;
    }
    check(failure?.name === "OutOfMemoryError", `the error: ${failure?.name}: ${failure?.message}`);
});

add("listDevices() names the GPUs WebGL can ask for, and the device option chooses one by index or name", async ({ device, backend }) => {
    const module = { webgl2, webgl }[backend];
    const listed = await gw.backend.listDevices(backend);
    check(listed.length >= 1 && listed.every((gpu, index) => gpu.index === index && gpu.name !== ""), `the GPUs: ${JSON.stringify(listed)}`);
    check(listed.some((gpu) => gpu.name === device.name), `the devices' GPU, "${device.name}", is among them`);
    for (const gpu of listed) {
        for (const choice of [gpu.index, gpu.name]) {
            const made = await module.createDevice({ "resource": `chosen-${backend}`, "device": choice });
            const { name } = made;
            made.destroy();
            check(name === gpu.name, `device ${JSON.stringify(choice)} runs on "${name}", not "${gpu.name}"`);
        }
    }
    await rejects(module.createDevice({ "resource": "none", "device": listed.length }), (error) => /has no GPU \d+\. Its GPUs/.test(error.message), "an index out of the list");
    await rejects(module.createDevice({ "resource": "none", "device": "no such gpu here" }), (error) => /has no GPU named "no such gpu here"/.test(error.message), "a name of no GPU");
});
