// GPU cases: fixed bugs of the "webgpu" backend, each kept by a case.

import gw from "../../src/index.js";
import webgpu from "../../src/backend/webgpu/index.js";
import { BATCH } from "../../src/core/graph/batch.js";
import { Executable } from "../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../src/core/runtime/variables/index.js";
import { caseList, check, newGraph, rejects } from "./checks.js";

export const { cases, add } = caseList();

// A step's reads are rejected with its submit's error where the submit fails; a step that stops
// at the failed submit never awaited them, and they were unhandled rejections: Node ended the
// test process with an error after its tests had passed (now and then, where a resource was
// removed during a step). The device marks them handled.
add("a step whose submit fails leaves none of its reads an unhandled rejection", async () => {
    const real = await webgpu.createDevice({ "resource": "edge-reads" });
    // The device as the step sees it, whose submit() removes it first: the reads that the step
    // queued are rejected, and so is the submit.
    const device = new Proxy(real, {
        get(target, name) {
            if (name === "submit") {
                return () => {
                    target.destroy();
                    return target.submit();
                };
            }
            const value = Reflect.get(target, name, target);
            return typeof value === "function" ? value.bind(target) : value;
        }
    });
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const executable = new Executable(graph, { "fetches": [ops.mul(x, 2), ops.add(x, 1)] }, { "backend": "webgpu", device, "resource": "edge-reads" });
    const unhandled = [];
    const onRejection = (reason) => unhandled.push(reason);
    const onEvent = (event) => {
        unhandled.push(event.reason);
        event.preventDefault();
    };
    globalThis.process?.on?.("unhandledRejection", onRejection);
    globalThis.addEventListener?.("unhandledrejection", onEvent);
    const tensor = new gw.data.Tensor(new Float32Array(8), [2, 4]);
    try {
        await rejects(executable.run({ "feeds": { "x": tensor }, "variables": new DeviceVariableStore(graph, device) }),
            (error) => error instanceof gw.errors.ResourceLostError, "the step");
        // Long enough for an unhandled rejection to be reported.
        await new Promise((resolve) => setTimeout(resolve, 50));
        check(unhandled.length === 0, `unhandled rejections: ${unhandled.map((reason) => reason?.message ?? reason).join("; ")}`);
    } finally {
        globalThis.process?.off?.("unhandledRejection", onRejection);
        globalThis.removeEventListener?.("unhandledrejection", onEvent);
        tensor.dispose();
        executable.dispose();
    }
});
