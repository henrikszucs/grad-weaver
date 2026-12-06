// GPU cases: fixed bugs of steps on a device with memory of its own (src/core/runtime/executable/),
// each kept by a case: what a step that assigns a variable reads of it, and steps that follow
// each other. They run on the backend of the devices they are given (`devices.backend`, default
// "webgpu"), so that the WebGL cases can run them too.

import { BATCH } from "../../src/core/graph/batch.js";
import { Executable } from "../../src/core/runtime/executable/index.js";
import { run } from "../../src/core/runtime/interpreter.js";
import { DeviceVariableStore, VariableStore } from "../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../src/core/tensor/index.js";
import { caseList, compare, newGraph, same } from "./checks.js";

export const { cases, add } = caseList();

const backendOf = (devices) => devices.backend ?? "webgpu";

// A graph with a variable `w` of 32 numbers, 0 to 31, which lives on the device (it is not small),
// and a step that adds 100 to it: { graph, ops, read, assigns }.
function updated() {
    const { graph, ops } = newGraph();
    const w = graph.addVariable("w", [32], { "initialValue": Array.from({ "length": 32 }, (_, index) => index) });
    const read = ops.read(w);
    ops.assign(w, ops.add(read, 100));
    return { graph, ops, read, "assigns": [graph.nodes.at(-1)] };
}

// A view of a variable shares the variable's buffer on the device. The step read it back after
// it had copied the variable's new value into that buffer, so the view was of the new value.
add("a fetched view of a variable is of its value at the start of the step that assigns it", async (devices) => {
    for (const view of ["reshape", "stopGradient"]) {
        const { graph, ops, read, assigns } = updated();
        const fetches = [view === "reshape" ? ops.reshape(read, [4, 8]) : ops.stopGradient(read)];
        const [first] = await compare(devices.device, graph, { fetches, assigns }, {}, { "backend": backendOf(devices), "exact": true });
        same(first.slice(0, 3), [0, 1, 2], `the ${view} of the variable, in the first step`);
    }
});

// The same for work on the host that reads such a view (float64, which a GPU does not hold).
add("host work on a view of a variable reads its value at the start of the step that assigns it", async (devices) => {
    const { graph, ops, read, assigns } = updated();
    const fetches = [ops.reduceSum(ops.cast(ops.reshape(read, [4, 8]), "float64"))];
    const [sum] = await compare(devices.device, graph, { fetches, assigns }, {}, { "backend": backendOf(devices), "exact": true });
    same(sum, [496], "the sum of 0 to 31");
});

// A result kept on the device is copied into its tensor at the end of the step: the read of a
// variable (and a view of it) was copied after the assignment, also where a fused unit had
// written the new value into the variable's buffer in place.
add("a variable's read kept on the device is its value at the start of the step that assigns it", async (devices) => {
    for (const view of [false, true]) {
        const { graph, ops, read, assigns } = updated();
        const fetches = [view ? ops.reshape(read, [4, 8]) : read];
        const expected = new VariableStore(graph);
        const variables = new DeviceVariableStore(graph, devices.device);
        const executable = new Executable(graph, { fetches, assigns }, { "backend": backendOf(devices), "device": devices.device, "resource": "step-edge-cases" });
        try {
            for (let round = 0; round < 2; round++) {
                const [reference] = run(graph, { fetches, "variables": expected, "assign": assigns });
                const [kept] = await executable.run({ variables, "keep": true });
                same(Array.from(await kept.data()), Array.from(reference[VALUES]), `the kept ${view ? "view" : "read"}, round ${round}`);
                same(Array.from(await variables.hostData("w")), Array.from(expected.get("w").data), `the variable, round ${round}`);
                kept.dispose();
                reference.dispose();
            }
        } finally {
            executable.dispose();
            variables.dispose();
        }
    }
});

// A step whose turn ends at its submit gives a variable on the host its new value afterwards (a
// metric's float64 sum, from what it reads back). A step of another kind started behind it took
// its turn and read the variable before that.
add("a step started behind others reads the variables they assign after their turns", async (devices) => {
    const { graph, ops } = newGraph();
    const sum = graph.addVariable("sum", [], { "dtype": "float64", "initialValue": [0] });
    const x = ops.input("x", [BATCH, 64]);
    ops.assign(sum, ops.add(ops.read(sum), ops.cast(ops.reduceSum(ops.mul(x, 2)), "float64")));
    const assigns = [graph.nodes.at(-1)];
    const options = { "backend": backendOf(devices), "device": devices.device, "resource": "step-edge-cases" };
    const adding = new Executable(graph, { "fetches": [], assigns }, options);
    const reading = new Executable(graph, { "fetches": [ops.mul(ops.read(sum), 1.5)] }, options);
    const variables = new DeviceVariableStore(graph, devices.device);
    const feeds = { "x": new Tensor(new Float32Array(128).fill(1), [2, 64]) };
    try {
        // As a pass does: each step started without waiting for the one before.
        const steps = [adding.run({ feeds, variables }), adding.run({ feeds, variables }), reading.run({ variables }), adding.run({ feeds, variables }), reading.run({ variables })];
        const results = await Promise.all(steps);
        same(Array.from(results[2][0][VALUES]), [768], "the sum of two steps, times 1.5");
        same(Array.from(results[4][0][VALUES]), [1152], "the sum of three steps, times 1.5");
        same(Array.from(await variables.hostData("sum")), [768], "the sum at the end");
        results.flat().forEach((tensor) => tensor.dispose());
    } finally {
        adding.dispose();
        reading.dispose();
        variables.dispose();
        feeds.x.dispose();
    }
});
