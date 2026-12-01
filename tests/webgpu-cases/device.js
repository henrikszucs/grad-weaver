// GPU cases: what runs where and how the device behaves. Ops without a GPU kernel and the
// fallback to the host, host kernels with scratch memory, errors the device reports, float64
// on the host, and variables and assignments.

import gw from "../../src/index.js";
import { registerKernel } from "../../src/backend/kernels.js";
import { getDType } from "../../src/core/dtype/index.js";
import { BATCH } from "../../src/core/graph/batch.js";
import { Executable } from "../../src/core/runtime/executable/index.js";
import { defineReferenceKernel, getReferenceKernel } from "../../src/ops/reference/index.js";
import { defineOp } from "../../src/ops/registry.js";
import { caseList, check, same, rejects, throws, newGraph, compare, kernelsOf } from "./checks.js";

export const { cases, add } = caseList();

// An op that only the host has a kernel for, for the fallback policy.
defineOp({ "name": "testHalve", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x, "grad": (ops, inputs, outputs, [g]) => [ops.mul(g, 0.5)] });
defineReferenceKernel("testHalve", ([x], attrs, output) => {
    const result = output.data ?? new (getDType(output.dtype).array)(x.data.length);
    for (let i = 0; i < x.data.length; i++) {
        result[i] = x.data[i] / 2;
    }
    return result;
});
registerKernel({ "op": "testHalve", "backend": "js", "name": "js.testHalve.test", "create": (node) => ({ "run": (inputs, output) => getReferenceKernel("testHalve")(inputs, node.attrs, output) }) });

add("an op the GPU has no kernel for is a compile error, unless compile.fallback hands it to the host", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const fetches = [ops.mul(ops.testHalve(ops.mul(x, 3)), 2)];
    throws(
        () => new Executable(graph, { fetches }, { "backend": "webgpu", device }),
        (error) => error instanceof gw.errors.CompileError && /Backend "webgpu" has no kernel for: testHalve\. To run it on the CPU instead, set compile\.fallback to "resource:<id>"/.test(error.message),
        "without a fallback"
    );
    const results = await compare(device, graph, { fetches }, { "x": [[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]] }, { "fallback": "cpu", "exact": true });
    same(results[0], [3, 6, 9, 12, 15, 18, 21, 24], "the host halves between work on the GPU");
    const executable = new Executable(graph, { fetches }, { "backend": "webgpu", device, "fallback": "cpu" });
    check(executable.plan(2).nodes.some((node) => node.kernel === "js.testHalve.test"), "testHalve runs on the host");
    check(executable.notes.some((note) => note.code === "op-on-host" && note.op === "testHalve"), "diagnostics tell");
    executable.dispose();
});

// An op that only the host has a kernel for, which asks for scratch memory.
defineOp({ "name": "testScratch", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x });
defineReferenceKernel("testScratch", ([x], attrs, output) => Float32Array.from(x.data, (value) => value * 2));
registerKernel({
    "op": "testScratch", "backend": "js", "name": "js.testScratch.scratch", "cost": () => 0.01,
    "create": () => ({
        "scratch": 16,
        "run": ([x], output, scratch) => {
            if (!(scratch instanceof Uint8Array) || scratch.length < 16) {
                throw new Error("the kernel got no scratch memory");
            }
            return Float32Array.from(x.data, (value) => value * 2);
        }
    })
});

add("a host kernel in a step on the GPU gets the scratch memory it asks for", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const fetches = [ops.mul(ops.testScratch(ops.mul(x, 3)), 2)];
    const results = await compare(device, graph, { fetches }, { "x": [[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]] }, { "fallback": "cpu", "exact": true });
    same(results[0], [12, 24, 36, 48, 60, 72, 84, 96], "the host doubles with its scratch memory between work on the GPU");
});

add("the device reports invalid work, and allocations it cannot make", async ({ device }) => {
    // A kernel with a bug in its source is reported when its work is sent, not ignored, and its
    // pipeline, which does not compile, where it is used.
    const broken = device.pipeline("@compute @workgroup_size(1) fn main() { let x: u32 = 1.5; }");
    await rejects(device.submit(), (error) => /WebGPU reported an error on resource "test-gpu"/.test(error.message), "invalid shader");
    await device.compiled();
    throws(() => device.dispatch(broken, null, [1, 1, 1]), (error) => /WebGPU reported an error on resource "test-gpu"/.test(error.message), "a pipeline that did not compile");
    throws(() => device.allocate(2 ** 50), (error) => error instanceof gw.errors.OutOfMemoryError && error.resource === "test-gpu", "huge allocation");
    // The device still works.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    same(await compare(device, graph, { "fetches": [ops.mul(x, 2)] }, { "x": [[1, 2], [1, 2]] }), [[2, 4]], "afterwards");
});

add("float64 runs on the host, exactly as the reference, between work on the GPU", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const wide = ops.cast(ops.mul(x, 3), "float64");                       // on the host
    const back = ops.mul(ops.cast(ops.exp(wide), "float32"), x);          // on the GPU again
    const fetches = [wide, back, ops.reduceSum(ops.cast(back, "float64"))];
    const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
    check(kernels.some((kernel) => kernel.startsWith("js.")), kernels.join(", "));
    check(kernels.some((kernel) => kernel.startsWith("webgpu.")), kernels.join(", "));
    await compare(device, graph, { fetches }, { "x": [[1.5, -2, 4, 0.25, 7, -10], [2, 3]] });
});

add("variables on the GPU: reads see the start of the step, and swaps work", async ({ device }) => {
    const { graph, ops } = newGraph();
    const a = graph.addVariable("a", [40], { "initialValue": Array.from({ "length": 40 }, (_, index) => index) });
    const b = graph.addVariable("b", [40], { "initialValue": Array.from({ "length": 40 }, (_, index) => -index) });
    const small = graph.addVariable("small", [2], { "initialValue": [1, 2] });
    const counter = graph.addVariable("counter", [], { "dtype": "int32" });
    const narrow = graph.addVariable("narrow", [40], { "dtype": "fp8_e5m2", "initialValue": Array.from({ "length": 40 }, (_, index) => index / 4) });
    ops.assign(a, ops.read(b));
    ops.assign(b, ops.add(ops.read(a), 10));
    ops.assign(small, ops.mul(ops.read(small), ops.reduceSum(ops.read(a))));
    ops.assign(counter, ops.add(ops.read(counter), 1));
    // fp8 times a float32 scalar is float32; the cast rounds it back on the GPU.
    ops.assign(narrow, ops.cast(ops.mul(ops.read(narrow), 1.5), "fp8_e5m2"));
    const assigns = graph.nodes.filter((node) => node.op === "assign");
    await compare(device, graph, { "fetches": [ops.read(a), ops.read(b), ops.read(small), ops.read(counter), ops.read(narrow)], assigns });
});

add("assignments are made in place where nothing reads the old value after them, as the interpreter", async ({ device }) => {
    const values = (length, scale) => Array.from({ "length": length }, (_, index) => (index - length / 2) * scale);
    {
        const { graph, ops } = newGraph();
        const w = graph.addVariable("w", [64], { "initialValue": values(64, 0.5) });
        const m = graph.addVariable("m", [64], { "initialValue": values(64, -0.25) });
        const fresh = graph.addVariable("fresh", [64]);
        const late = graph.addVariable("late", [64], { "initialValue": values(64, 2) });
        const viewed = graph.addVariable("viewed", [8, 8], { "initialValue": values(64, 1) });
        const g = ops.input("g", [64]);
        // An optimizer's update: reads the variables it assigns, element by element (in place,
        // reading the old values through the bindings it writes).
        const moment = ops.add(ops.mul(ops.read(m), 0.9), ops.mul(g, 0.1));
        ops.assign(m, moment);
        ops.assign(w, ops.sub(ops.read(w), ops.mul(moment, 0.5)));
        // A new value that does not read the variable.
        ops.assign(fresh, ops.add(g, 1));
        // Read after its update (not in place: the read sees the value at the start of the step).
        ops.assign(late, ops.mul(ops.read(late), 3));
        const later = ops.reduceSum(ops.read(late));
        // Read through a view after its update.
        ops.assign(viewed, ops.add(ops.read(viewed), 1));
        const view = ops.mul(ops.reshape(ops.read(viewed), [64]), g);
        const assigns = graph.nodes.filter((node) => node.op === "assign");
        await compare(device, graph, { "fetches": [later, view], assigns }, { "g": [values(64, 0.125), [64]] });
    }
    // The new value of a variable of 1 MB takes no memory of the plan.
    {
        const { graph, ops } = newGraph();
        const big = graph.addVariable("big", [262144]);
        ops.assign(big, ops.add(ops.mul(ops.read(big), 0.5), 1));
        const assigns = graph.nodes.filter((node) => node.op === "assign");
        const { peakMemory } = kernelsOf(device, graph, { assigns });
        check(peakMemory < 262144 * 4, `the plan holds ${peakMemory} bytes`);
    }
});
