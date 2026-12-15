// The "wasm" backend's kernel generator: a fused group of element-wise instructions becomes a
// WebAssembly module of its own (elementwise-text.js) where it takes the group's ops and values,
// and the "js" generator's JavaScript (js/emit.js) otherwise. Both give bit for bit the results of
// the instructions one by one, so a group's results do not depend on which runs it. It fuses what
// the "js" generator fuses. Its modules compute the elements a range at a time, so that the
// threads of a device's pool share them as they share the JavaScript's (a job of their own).

import { canEmit, canGenerate, emitElementwise as emitJavaScript } from "../js/emit.js";
import { defineJob } from "../cpu/threads/jobs.js";
import { runJob } from "../cpu/threads/run.js";
import { registerGenerator } from "../kernels.js";
import { compileModule } from "./assembler/index.js";
import { elementwiseText } from "./elementwise-text.js";
import { exportsOf } from "./threads.js";
import { generatedTogether } from "./together.js";

// What an element costs, in the multiply-adds that THREAD_WORK (cpu/threads/run.js) counts: an op
// in f32x4 lanes, and a call of a Math function (on one lane: an element's own).
const OP_WORK = 1;
const CALL_WORK = 32;

/**
 * A group's job: { key, addresses, count, work }: the module's instance key, the addresses of the
 * group's inputs then its outputs, the elements of its result, and their work. Its units are
 * elements, in grains of 256, as the "js" generator's: every range but the last is whole f32x4s.
 */
defineJob("wasm.elementwise", {
    "grain": 256,
    "units": (job) => job.count,
    "work": (job) => job.work,
    "run": (job, start, end) => exportsOf(job.key).run(...job.addresses, start, end)
});

/**
 * Generates the kernel of a fused group for concrete shapes, as the "js" generator's
 * emitElementwise() does; on a device without WebAssembly memory, or for a group that
 * elementwise-text.js does not take, it is that one. Returns { run(inputs, outputs), source, name }.
 */
export function emitElementwise(group, values, shapes, device = null) {
    const module = typeof device?.instanceKey === "function" ? elementwiseText(group, values, shapes, device.shared) : null;
    if (module === null) {
        return { ...emitJavaScript(group, values, shapes, device), "name": "js.generated" };
    }
    const { text, calls, count } = module;
    const key = device.instanceKey(compileModule(text));
    // The group in JavaScript, for a call whose operands cannot be in one memory: made then.
    let apart = null;
    const inJavaScript = (inputs, outputs) => {
        apart ??= emitJavaScript(group, values, shapes, device);
        return apart.run(inputs, outputs);
    };
    const job = { key, "addresses": new Array(group.inputs.length + group.outputs.length).fill(0), count, "work": count * (OP_WORK * group.members.length + CALL_WORK * calls) };
    return {
        // Its operands are in the device's memory, as every kernel's of it (see
        // core/runtime/executable/host-memory.js), and in one memory of it (together.js), or
        // else the JavaScript computes the call.
        "run": generatedTogether(device, (inputs, outputs) => {
            job.key = device.keyFor(key, outputs[0]);
            inputs.forEach((array, k) => {
                job.addresses[k] = array.byteOffset;
            });
            outputs.forEach((array, k) => {
                job.addresses[inputs.length + k] = array.byteOffset;
            });
            // A Promise where the device's threads are waited for asynchronously (threads/pool.js).
            const done = runJob(device, "wasm.elementwise", job, outputs[0]);
            return done instanceof Promise ? done : undefined;
        }, inJavaScript),
        "source": text,
        "name": "wasm.generated"
    };
}

// Fused element-wise groups become WebAssembly, or else generated JavaScript.
registerGenerator("wasm", { canGenerate, canEmit, "emit": emitElementwise });
