// The "wasm" backend's convolutions in WebAssembly SIMD (src/backend/wasm/kernels/conv.js): bit for
// bit the interpreter's results for conv2d, conv2dBias (with and without relu), conv2dTranspose and
// conv2dKernelGradient, in float32 and float64, with strides and both paddings, on shapes with
// whole blocks and leftovers, with NaN, infinities and -0 among the values, and infinite weights at
// the taps that borders skip (which a kernel that added them as zeros would turn into NaN).

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import wasm from "../../../src/backend/wasm/index.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues, newGraph } from "../../helpers/helpers.js";

const device = await wasm.createDevice({ "resource": "wasm-conv" });
const random = new Random(11, "wasm-conv");

// Values with every kind of special number among them.
function numbers(count) {
    const values = Array.from({ "length": count }, () => random.normal());
    [NaN, Infinity, -Infinity, -0, 3e38, -1e-40].forEach((value, index) => {
        if (index < count / 16) {
            values[random.below(count)] = value;
        }
    });
    return values;
}

// A kernel whose corner taps (which borders skip) have infinite weights.
function kernelValues([height, width, inChannels, outChannels]) {
    const values = numbers(height * width * inChannels * outChannels);
    for (const tap of [0, height * width - 1]) {
        values[tap * inChannels * outChannels] = Infinity;
    }
    return values;
}

// Runs fetches with the interpreter and on the device, compares every result bit for bit, and
// returns the kernel of each unit of the plan.
function compare(graph, fetches, feeds) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, { dtype })]));
    const executable = new Executable(graph, { fetches }, { "backend": "wasm", device });
    const expected = run(graph, { "feeds": tensors, fetches });
    const actual = executable.run({ "feeds": tensors });
    expected.forEach((tensor, index) => assertSameValues(actual[index][VALUES], tensor[VALUES], `fetch ${index}`));
    const kernels = executable.plan().nodes.map((node) => `${node.op}:${node.kernel}`);
    [...expected, ...actual, ...Object.values(tensors)].forEach((tensor) => tensor.dispose());
    executable.dispose();
    return kernels;
}

// [height, width, in channels, out channels, kernel height, kernel width, strides, padding]: whole
// blocks of 4 pixels by 8 channels, leftover pixels and channels, one channel, strides that skip
// pixels, kernels wider than tall, and an image smaller than the kernel.
const SHAPES = [
    [6, 8, 4, 16, 3, 3, [1, 1], "same"],
    [5, 7, 3, 10, 3, 3, [1, 1], "valid"],
    [9, 11, 5, 3, 3, 2, [2, 1], "same"],
    [8, 8, 2, 9, 5, 5, [2, 2], "valid"],
    [4, 13, 1, 1, 1, 3, [1, 3], "same"],
    [2, 3, 6, 5, 4, 4, [1, 1], "same"]
];

for (const dtype of ["float32", "float64"]) {
    test(`convolutions and their gradients in ${dtype}, with strides, both paddings and leftovers`, () => {
        for (const [height, width, inChannels, outChannels, kernelHeight, kernelWidth, strides, padding] of SHAPES) {
            const kernelShape = [kernelHeight, kernelWidth, inChannels, outChannels];
            const label = `${dtype} ${height} x ${width} x ${inChannels} -> ${outChannels}, kernel ${kernelHeight} x ${kernelWidth}, strides ${strides}, ${padding}`;
            const feeds = {
                "x": [numbers(2 * height * width * inChannels), [2, height, width, inChannels], dtype],
                "kernel": [kernelValues(kernelShape), kernelShape, dtype],
                "bias": [numbers(outChannels), [outChannels], dtype]
            };
            // Each form in a graph of its own: the compiler would merge equal convolutions.
            const forms = {
                "conv2d": (ops, x, kernel) => ops.conv2d(x, kernel, strides, padding),
                "conv2dBias": (ops, x, kernel, bias) => ops.add(ops.conv2d(x, kernel, strides, padding), bias),
                "conv2dBias, relu": (ops, x, kernel, bias) => ops.relu(ops.add(ops.conv2d(x, kernel, strides, padding), bias)),
                "conv2dTranspose": (ops, x, kernel, bias, gradient) => ops.conv2dTranspose(gradient, kernel, [height, width], strides, padding),
                "conv2dKernelGradient": (ops, x, kernel, bias, gradient) => ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], strides, padding)
            };
            for (const [form, build] of Object.entries(forms)) {
                const { graph, ops } = newGraph();
                const x = ops.input("x", [2, height, width, inChannels], dtype);
                const kernel = ops.input("kernel", kernelShape, dtype);
                const outShape = ops.conv2d(x, kernel, strides, padding).shape;
                const gradient = ops.input("gradient", outShape, dtype);
                feeds.gradient = [numbers(outShape.reduce((product, size) => product * size, 1)), outShape, dtype];
                const kernels = compare(graph, [build(ops, x, kernel, ops.input("bias", [outChannels], dtype), gradient)], feeds);
                const op = form.split(",")[0];
                assert.deepEqual(kernels.filter((entry) => entry.startsWith("conv")), [`${op}:wasm.${op}.simd`], `${form}, ${label}`);
            }
        }
    });
}

test("dilated and padded convolutions in WebAssembly, grouped ones on the \"js\" kernels", () => {
    // [height, width, in, out channels, kernel height and width, strides, padding, dilations,
    // groups, pads].
    for (const [height, width, inChannels, outChannels, kernelHeight, kernelWidth, strides, padding, dilations, groups, pads] of [
        [9, 11, 4, 10, 3, 3, [1, 1], "same", [2, 3], 1, null],
        [10, 9, 3, 9, 3, 2, [2, 1], "valid", [1, 2], 1, [2, 1, 0, 3]],
        [5, 13, 2, 3, 1, 3, [1, 1], "valid", [1, 4], 1, [0, 0, 8, 0]],
        [8, 8, 4, 8, 3, 3, [1, 1], "same", [2, 2], 4, null]
    ]) {
        for (const dtype of ["float32", "float64"]) {
            const settings = [strides, padding, dilations, groups, pads];
            const kernelShape = [kernelHeight, kernelWidth, inChannels / groups, outChannels];
            const forms = {
                "conv2d": (ops, x, kernel) => ops.conv2d(x, kernel, ...settings),
                "conv2dBias": (ops, x, kernel, bias) => ops.relu(ops.add(ops.conv2d(x, kernel, ...settings), bias)),
                "conv2dTranspose": (ops, x, kernel, bias, gradient) => ops.conv2dTranspose(gradient, kernel, [height, width], ...settings),
                "conv2dKernelGradient": (ops, x, kernel, bias, gradient) => ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], ...settings)
            };
            for (const [op, build] of Object.entries(forms)) {
                const { graph, ops } = newGraph();
                const x = ops.input("x", [2, height, width, inChannels], dtype);
                const kernel = ops.input("kernel", kernelShape, dtype);
                const outShape = ops.conv2d(x, kernel, ...settings).shape;
                const kernels = compare(graph, [build(ops, x, kernel, ops.input("bias", [outChannels], dtype), ops.input("gradient", outShape, dtype))], {
                    "x": [numbers(2 * height * width * inChannels), [2, height, width, inChannels], dtype],
                    "kernel": [kernelValues(kernelShape), kernelShape, dtype],
                    "bias": [numbers(outChannels), [outChannels], dtype],
                    "gradient": [numbers(outShape.reduce((product, size) => product * size, 1)), outShape, dtype]
                });
                const expected = groups === 1 ? `wasm.${op}.simd` : `js.${op}.rows`;
                assert.deepEqual(kernels.filter((entry) => entry.startsWith("conv")), [`${op}:${expected}`], `${op}, ${dtype}, ${JSON.stringify(settings)}`);
            }
        }
    }
});

test("convolutions of other dtypes run on the \"js\" kernels", () => {
    const { graph, ops } = newGraph();
    const ints = ops.input("ints", [1, 4, 4, 2], "int32");
    const halves = ops.input("halves", [1, 4, 4, 2], "float16");
    const fetches = [
        ops.conv2d(ints, ops.constant(new Int32Array(36).fill(3), [3, 3, 2, 2], "int32"), [1, 1], "same"),
        ops.conv2d(halves, ops.constant(new Array(36).fill(0.5), [3, 3, 2, 2], "float16"), [1, 1], "same")
    ];
    const kernels = compare(graph, fetches, {
        "ints": [Array.from({ "length": 32 }, () => random.below(2 ** 16) - 2 ** 15), [1, 4, 4, 2], "int32"],
        "halves": [Array.from({ "length": 32 }, () => random.normal()), [1, 4, 4, 2], "float16"]
    });
    assert.deepEqual(kernels.filter((entry) => entry.startsWith("conv")), ["conv2d:js.conv2d.rows", "conv2d:js.conv2d.rows"]);
});

test("a convolutional network trains on \"wasm\" exactly as on \"js\"", async () => {
    const train = async (backend) => {
        const resource = await gw.backend.addResource({ backend });
        const input = new gw.layers.Input({ "shape": [8, 8, 2] });
        const conv = new gw.layers.Conv2D({ "filters": 6, "kernelSize": [3, 3], "padding": "same", "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const strided = new gw.layers.Conv2D({ "filters": 4, "kernelSize": [3, 3], "strides": [2, 2], "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(conv);
        const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(new gw.layers.Flatten().connect(strided));
        const model = await gw.model.create({
            "inputs": [input], "outputs": [output], "resources": [resource],
            "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam()
        });
        const dataset = new gw.data.Dataset(async (i) => ({
            "x": new gw.data.Tensor(Array.from({ "length": 128 }, (_, j) => Math.sin(i * j)), [8, 8, 2]),
            "y": new gw.data.Tensor([i % 2, 1 - (i % 2)], [2])
        }), { "batch": 5 });
        dataset.add(...Array.from({ "length": 23 }, (_, i) => i));
        const logs = await model.fit(dataset, { "epochs": 2 });
        const kernels = model.plan().nodes.map((node) => node.kernel);
        model.dispose();
        await gw.backend.removeResource(resource);
        return { "losses": logs.map((log) => log.losses.train[0]), kernels };
    };
    const js = await train("js");
    const onWasm = await train("wasm");
    assert.deepEqual(onWasm.losses, js.losses);
    for (const op of ["conv2dBias", "conv2dTranspose", "conv2dKernelGradient"]) {
        assert.ok(onWasm.kernels.includes(`wasm.${op}.simd`), `${op}: ${onWasm.kernels.join(", ")}`);
    }
});
