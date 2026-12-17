// The plan of a step on a device whose memory is host memory ("js", "wasm"); host-run.js runs it.
//
// The device allocates the plan's buffers and makes the typed arrays over them (arrayOf()). A
// device whose memory grows ("wasm") has a `generation`, raised whenever the arrays over its
// memory went stale; a run makes the plan's arrays again when it has changed. Where the device's
// kernels need their operands in its memory, constants, inputs and variables are copied in
// (host-memory.js).

import { getDType } from "../../dtype/index.js";
import { resolveShape, sizeOf } from "../../graph/shape.js";
import { hostInPlace } from "./host-in-place.js";
import { needsOperandsInMemory, stageOperands } from "./host-memory.js";
import { BufferPool, lastUses } from "./memory.js";
import { describe, generatedStep, hostArrayKey, hostConstants, hostStep, passthroughStep, unitKernel, valueRecords } from "./units.js";

/**
 * Prepares a step for one batch size (undefined for a step without a batch dimension).
 * - side:      { backend, device, generator }, which runs every unit (see sides.js)
 * - overrides: op -> kernel name, forced
 * - buffers:   collects the buffers that the plan allocates on the device
 * A kernel may ask for scratch memory: create() returns `scratch` (bytes) next to run(), which
 * run(inputs, output, scratch) is given, as a Uint8Array. It is memory for the length of a run:
 * the steps run one after another, so the plan allocates one region, as large as the largest
 * request, which every kernel is given.
 * Returns { data, scratch, steps, external, buffers, arrays, generation, staging, inPlace, spare,
 * bytes, description }: a record per value, and one of the scratch memory if any, the steps that
 * run the units, the values that come from outside the step, the plan's memory, the typed arrays
 * over it, the device generation they were made in, the regions that values from outside are
 * copied into (null where nothing is), the values that a run may assign in place and the buffers
 * of those it does not (host-in-place.js), the plan's memory size, and a line per unit for plan().
 */
export function buildHostPlan(program, batch, { backend, device, generator }, overrides, buffers) {
    const { values, instructions, fetches, assigns } = program;

    // One record per value: { data, shape, dtype, constant, owned }. `data` of external
    // and passthrough values is set while the step runs; `owned` marks a buffer of the plan.
    const data = valueRecords(values);
    // The shapes known so far, by value, for the generator: kept as they become known, since
    // mapping the records for every unit would cost the program's size each time.
    const shapes = data.map((record) => record.shape);
    const shapeOf = (index) => {
        data[index].shape ??= resolveShape(values[index].shape, batch);
        shapes[index] = data[index].shape;
        return data[index].shape;
    };
    // The step's results: the values it fetches, and those it assigns to variables.
    const results = [...fetches, ...assigns.map((assign) => assign.value)];
    const used = new Set(results);
    instructions.forEach((unit) => unit.inputs.forEach((input) => used.add(input)));
    used.forEach(shapeOf);
    const external = [...used].filter((index) => values[index].kind === "input" || values[index].kind === "variable");

    // A value's buffer can be used again once the last unit that reads it has run. Free
    // buffers are kept by array type and length.
    let bytes = 0;
    // Each typed array of the plan, with its buffer and what it is made of: [{ array, buffer,
    // type, length }] (an array over a detached buffer has lost its length). The records of the
    // values that share a buffer share its array.
    const arrays = [];
    const newArray = (type, length) => {
        const buffer = device.allocate(length * type.BYTES_PER_ELEMENT);
        buffers.push(buffer);
        bytes += length * type.BYTES_PER_ELEMENT;
        const entry = { "array": device.arrayOf(buffer, type, length), buffer, type, length };
        arrays.push(entry);
        return entry;
    };
    const staging = needsOperandsInMemory(device) ? stageOperands(values, data, used, external, newArray) : null;
    const pool = new BufferPool(data, lastUses(instructions, results).lastUse, {
        "keyOf": (index) => hostArrayKey(values[index].dtype, sizeOf(shapeOf(index))),
        "allocate": (index) => newArray(getDType(values[index].dtype).array, sizeOf(shapeOf(index))).array
    });

    const inPlace = hostInPlace(program);
    const steps = [];
    const description = [];
    // The kernels' scratch memory, { data, owned }: one region, its data allocated once every
    // kernel has said how much it needs.
    const shared = { "data": null, "owned": true };
    let most = 0;
    instructions.forEach((unit, position) => {
        const layer = unit.scopes.join(", ");
        if (unit.passthrough) {
            // Same elements in the same order: the result is the input's memory.
            shapeOf(unit.output);
            steps.push(passthroughStep(unit, data));
            description.push(describe(unit, layer, "(shares memory)", values[unit.output].dtype));
        } else if (unit.fused) {
            // A value assigned in place has the variable's memory, which a run gives it.
            unit.outputs.filter((output) => !inPlace.has(output)).forEach((output) => pool.take(output));
            unit.members.forEach((member) => shapeOf(member.output));
            const kernel = generator.emit(unit, values, shapes, device);
            steps.push(generatedStep(kernel, unit.inputs.map((input) => data[input]), unit.outputs.map((output) => data[output])));
            const dtype = values[unit.members.at(-1).output].dtype;
            // A generator may hand a group to another's code ("wasm"'s to "js"'s): the kernel names it.
            description.push(describe(unit, layer, kernel.name ?? `${generator.backend}.generated`, dtype, generator.computeDType?.(dtype) ?? dtype));
        } else {
            pool.take(unit.output);
            const { run, "scratch": size, constants, line } = unitKernel(unit, values, shapeOf, { backend, device, overrides, layer });
            most = Math.max(most, size);
            steps.push(hostStep(run, unit.inputs.map((input) => data[input]), data[unit.output], size > 0 ? shared : null, hostConstants(constants)));
            description.push(line);
        }
        // A tool that times each step (its device's `timing`: tests/bench/kernels/webgpu-profile.mjs) is
        // given the step's line of the description and its time on the host.
        if (device.timing) {
            steps.push(timedStep(steps.pop(), description.at(-1), device.timing));
        }
        // Outputs are taken before inputs are given back, so a unit never writes into a
        // buffer it is still reading.
        pool.release(position);
    });

    if (most > 0) {
        shared.data = newArray(Uint8Array, most).array;
    }
    const scratch = most > 0 ? [shared] : [];
    // The arrays are made again at the first run: the plan's own allocations may have grown the
    // device's memory after some of them were made.
    return { data, scratch, steps, external, buffers, arrays, "generation": null, staging, inPlace, "spare": new Map(), bytes, description };
}

// A step that tells `timing` how long it took ({ record(label, ms) }), until its Promise settles
// where it returns one.
function timedStep(step, label, timing) {
    return () => {
        const start = performance.now();
        const pending = step();
        const done = () => timing.record(label, performance.now() - start);
        if (pending instanceof Promise) {
            return pending.then(done);
        }
        done();
        return pending;
    };
}
