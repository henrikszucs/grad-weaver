// Edge cases of the CPU backends' kernels and of the registry of resources. Each a fixed bug.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { chooseDevice } from "../../../src/backend/devices.js";
import { hostStep } from "../../../src/core/runtime/executable/units.js";
import { compareWithInterpreter, CPU, newGraph } from "../../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "cpu-edge-cases" });

// A fixed bug: the kernel of a product with a dequantized weight asks for the weight's memory,
// gets none for a weight of no elements, and read `scratch.buffer` of nothing.
test("a product with a quantized weight of no elements gives the interpreter's empty result", () => {
    for (const [inner, columns] of [[3, 0], [0, 2], [3, 2]]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [4, inner]);
        const product = ops.matmul(x, ops.dequantize(ops.input("codes", [inner, columns], "int8"), ops.input("scale", [])));
        const fetches = [product, ops.relu(ops.add(product, ops.input("bias", [columns])))];
        const [first, second] = compareWithInterpreter(graph, { fetches }, {
            "x": [new Array(4 * inner).fill(1), [4, inner]],
            "codes": [new Array(inner * columns).fill(2), [inner, columns], "int8"],
            "scale": [[0.5], []],
            "bias": [new Array(columns).fill(1), [columns]]
        }, { "backend": CPU.name, device });
        assert.equal(first.length, 4 * columns);
        assert.deepEqual(second, new Array(4 * columns).fill(inner + 1));
    }
});

// A fixed bug: KernelInstance.run is declared `TypedArray | void`, but a kernel that wrote
// output.data and returned nothing failed the step with "Cannot convert undefined or null".
test("a kernel that writes its output and returns nothing is taken as written in place", () => {
    const output = { "data": new Float32Array(3), "dtype": "float32", "shape": [3] };
    hostStep((inputs, result) => {
        result.data.set([1, 2, 3]);
    }, [], output)();
    assert.deepEqual(Array.from(output.data), [1, 2, 3]);
});

// A fixed bug: a resource could be given the id "host", which names JavaScript's memory.
test("addResource() refuses the id \"host\"", async () => {
    await assert.rejects(gw.backend.addResource({ "backend": "js", "id": "host" }), /cannot have the id "host"/);
    assert.ok(!gw.backend.listResources().some((resource) => resource.id === "host"));
});

test("registerKernel() refuses a \"requires\" that is no list of features, and addResource() options that are none", async () => {
    const kernel = { "name": "edgeCasesRequires", "op": "abs", "backend": "js", "interfaceVersion": gw.backend.interfaceVersion, "create": () => ({ "run": () => {} }) };
    assert.throws(() => gw.backend.registerKernel({ ...kernel, "requires": "simd" }), /Kernel "edgeCasesRequires": "requires" must be an array of the names of device features/);
    await assert.rejects(gw.backend.addResource(null), /The options of addResource\(\) must be an object/);
});

test("a GPU's whole name chooses it where another GPU's name contains it", () => {
    const listed = [{ "name": "NVIDIA GeForce RTX 3090 Ti", "vendor": "nvidia" }, { "name": "NVIDIA GeForce RTX 3090", "vendor": "nvidia" }];
    assert.equal(chooseDevice(listed, "nvidia geforce rtx 3090", "vulkan"), listed[1]);
    assert.equal(chooseDevice(listed, "3090 ti", "vulkan"), listed[0]);
    assert.throws(() => chooseDevice(listed, "rtx", "vulkan"), /Several GPUs of backend "vulkan" are named "rtx"/);
});

test("plan() says float32 sums for a product compiled to sum in float32", async () => {
    const lines = async (accumulate) => {
        const input = new gw.layers.Input({ "shape": [3] });
        const model = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2 }).connect(input)], "compile": { accumulate } });
        const plan = await model.plan();
        await model.dispose();
        return plan.nodes.filter((node) => /dense|matmul/.test(node.op ?? node.kernel ?? "")).map((node) => node.accumulateDType);
    };
    assert.deepEqual(new Set(await lines("float32")), new Set(["float32"]));
    assert.deepEqual(new Set(await lines("float64")), new Set(["float64"]));
});
