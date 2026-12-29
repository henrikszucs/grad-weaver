// The plan of a step on a device with memory of its own (a GPU), for one batch size. Each unit
// runs on the device or on the host (compiler/placement.js), in phases (device-phases.js);
// kernels on the device only queue work. device-run.js runs the plan. Results match the
// interpreter within the device's precision, not bit for bit.

import { getReferenceKernel } from "../../../ops/reference/index.js";
import { HOST } from "../../compiler/placement.js";
import { resolveShape, sizeOf } from "../../graph/shape.js";
import { computedAfterDevice, finishPhases, planPhases, planTransfers, turnEndOf } from "./device-phases.js";
import { aliasesOf, inPlaceAssigns } from "./in-place.js";
import { BufferPool, hostArrayPool, lastUses } from "./memory.js";
import { fallbackStep } from "./fallback.js";
import { handedOver } from "./kept-results.js";
import { packedReads } from "./packed-reads.js";
import { castAround, describe, generatedStep, hostConstants, hostStep, kernelOfUnit, outputsOf, passthroughStep, unitKernel, unitsAt, valueRecords } from "./units.js";

/**
 * Prepares a step for one batch size (undefined for a step without a batch dimension).
 * - sides:     where each unit runs (sides.js)
 * - overrides: op -> kernel name, forced
 * - owned:     { buffers, fallbacks }: collect the buffers that the plan allocates on the device,
 *              and its steps on the fallback resource (fallback.js)
 * - keepResults: true where the results stay on the device (planTransfers())
 * - anyBatch:  true for a batch size other than the step's first: kernels are made to serve any
 *              batch size where they can (PreparedPlans)
 * - handOver:  true where the results kept on the device are made for each run (kept-results.js)
 * Returns { host, device, phases, assignPhase, endsTurn, inPlace, variablesOnHost, variablesOnDevice,
 * readAtStart, deviceAssigns, hostAssigns, hostInputs, kept, aside, inPlaceInputs, codeReads, handed,
 * rootOf, buffers, bytes, description }:
 * a record per value on each side, the phases with their steps and transfers, the phase of the
 * assignments on the device, where a run may end its turn early (turnEndOf(); not where results
 * stay on the device, which are copied at the end), the assignments made in place (in-place.js),
 * the variables read on each side, the names of those a run reads when it starts, the assignments
 * on each side, the inputs the host reads, the results that stay on the device, the buffers that
 * those of them that are a variable's memory are copied into before the variable is assigned, the
 * fetches read back as codes, the plan's device memory and its size, and a line per unit for plan().
 */
export function buildDevicePlan(program, batch, sides, overrides, { buffers, fallbacks }, { keepResults = false, anyBatch = false, handOver = false } = {}) {
    const { values, instructions, fetches, assigns } = program;
    const { device } = sides.onDevice;

    // One record per value on each side: { data, shape, dtype, constant, owned }. On the
    // host, `data` is a typed array; on the device, a buffer. `owned` marks memory of the plan.
    const host = valueRecords(values);
    const onDevice = values.map((value) => ({ "data": null, "shape": null, "dtype": value.dtype, "owned": false }));
    // The shapes known so far, by value, for the generator: kept as they become known, since
    // mapping the records for every unit would cost the program's size each time.
    const shapes = host.map((record) => record.shape);
    const shapeOf = (index) => {
        if (host[index].shape === null) {
            host[index].shape = resolveShape(values[index].shape, batch);
            onDevice[index].shape = host[index].shape;
            shapes[index] = host[index].shape;
        }
        return host[index].shape;
    };
    fetches.forEach(shapeOf);
    assigns.forEach((assign) => shapeOf(assign.value));

    // Where each value comes from: "constant", "input", "variable", HOST or DEVICE.
    const origin = values.map((value) => (value.kind === "computed" ? null : value.kind));

    // `dim` follows from shapes, which are known now: its result becomes a constant.
    const description = [];
    const units = [];
    for (const unit of instructions) {
        unit.inputs.forEach(shapeOf);
        outputsOf(unit).forEach(shapeOf);
        if (unit.fused) {
            unit.members.forEach((member) => shapeOf(member.output));
        }
        if (!unit.fused && unit.op === "dim") {
            const value = getReferenceKernel("dim")([{ "shape": shapeOf(unit.inputs[0]) }], unit.attrs);
            host[unit.output].data = value;
            host[unit.output].constant = value;
            origin[unit.output] = "constant";
            description.push(describe(unit, unit.scopes.join(", "), "(from shapes)", values[unit.output].dtype));
        } else {
            units.push(...unitsAt(unit, sides.onDevice, values, shapeOf, shapes));
        }
    }
    units.forEach((unit) => outputsOf(unit).forEach((output) => {
        origin[output] = sides.locationOf(unit);
    }));
    const schedule = planPhases(units, origin, sides);
    const { phases, phaseOf, order, endOf } = schedule;
    const { deviceAssigns, hostAssigns, variablesOnHost, variablesOnDevice, written, hostInputs, kept, inPlaceInputs, codeReads } = planTransfers(program, units, origin, schedule, sides, keepResults);
    // Variables taken as the device holds them, packed (packed-reads.js).
    const packed = packedReads(program, units, device, (unit) => sides.locationOf(unit) !== HOST, (unit) => {
        const { backend, "device": target } = sides.of(sides.locationOf(unit));
        return kernelOfUnit(unit, values, shapeOf, { backend, "device": target, overrides });
    });

    let bytes = 0;
    // Memory of the plan on the device, which keeps and counts it.
    const allocate = (byteLength) => {
        const buffer = device.allocate(byteLength);
        buffers.push(buffer);
        bytes += byteLength;
        return buffer;
    };
    // Memory that only this value uses, for the whole step.
    const dedicated = (index) => allocate(device.byteLength(values[index].dtype, sizeOf(shapeOf(index))));
    // A value written to the device has its own buffer: a write lands before all the work of
    // its phase, so a buffer that earlier work of that phase still used would be overwritten too
    // soon. Constants are written now, once.
    for (const index of written) {
        onDevice[index].data = dedicated(index);
        onDevice[index].owned = true;
        if (origin[index] === "constant") {
            device.write(onDevice[index].data, host[index].data, values[index].dtype);
        }
    }

    // Memory of results: as on host-memory devices (host-plan.js), but over the order in which
    // units run, and per side. A value that is read back or uploaded at the end of its phase is
    // kept until then. An assignment on the device whose value is itself a variable's buffer gets
    // a buffer of its own to copy it into (see device-run.js).
    const { lastUse, rootOf, keep } = lastUses(order, [...fetches, ...assigns.map((assign) => assign.value)]);
    phases.forEach((phase, number) => [...phase.uploads, ...phase.downloads].forEach((index) => keep(index, endOf[number] ?? -1)));
    for (const assign of deviceAssigns) {
        if (values[rootOf(assign.index)].kind === "variable") {
            assign.staging = dedicated(assign.index);
        }
    }
    // Values assigned in place have the variable's buffer, which the run gives them; not on a
    // device whose kernels cannot read the memory they write (`inPlace: false`, WebGL).
    const inPlace = device.inPlace === false ? [] : inPlaceAssigns(program, order, sides, deviceAssigns, rootOf, kept);
    const assignedInPlace = new Set(inPlace.map(({ index }) => index));
    // A result kept on the device that is a variable's buffer (its read, or a view of it) is
    // copied aside before the step assigns the variable: reads see the start of the step.
    const assignedOnDevice = new Set(deviceAssigns.map(({ variable }) => variable));
    const aside = new Map();
    for (const index of kept) {
        const root = values[rootOf(index)];
        if (root.kind === "variable" && assignedOnDevice.has(root.name)) {
            aside.set(index, dedicated(index));
        }
    }
    // The memory of the results a run makes and hands over is no buffer of the pool's.
    const handed = handOver ? handedOver(program, kept, rootOf, origin, new Set(deviceAssigns.map(({ index }) => rootOf(index)))) : new Set();
    const devicePool = new BufferPool(onDevice, lastUse, {
        "keyOf": (index) => device.byteLength(values[index].dtype, sizeOf(shapeOf(index))),
        "allocate": dedicated,
        "perRun": handed
    });
    // No array for host values on both sides of the device's work: a run that ended its turn early
    // computes its last ones while the next run computes its first.
    const hostPool = hostArrayPool(host, lastUse, values, shapeOf, computedAfterDevice(units, phases, phaseOf, sides));

    // A kernel's constants on the device: written now, once, each to a buffer of its own, which no
    // other kernel writes.
    const keepConstants = (constants) => constants.map(({ values: data, dtype }) => {
        const buffer = allocate(device.byteLength(dtype, data.length));
        device.write(buffer, data, dtype);
        return { "data": buffer, "shape": [data.length], dtype };
    });
    // The kernels' requests for scratch memory: { byteLength, layout, own }.
    const scratchRequests = [];
    // The steps of the units, each in its phase and on its side.
    order.forEach((unit, position) => {
        const location = sides.locationOf(unit);
        const { backend, "device": target, generator } = sides.of(location);
        const phase = phases[phaseOf.get(unit)];
        const steps = location === HOST ? phase.host : phase.device;
        const records = location === HOST ? host : onDevice;
        const pool = location === HOST ? hostPool : devicePool;
        const layer = unit.scopes.join(", ");
        if (unit.passthrough) {
            steps.push(passthroughStep(unit, records));
            description.push(describe(unit, layer, "(shares memory)", values[unit.output].dtype));
        } else if (location === HOST && sides.onFallback(unit, values)) {
            pool.take(unit.output);
            const { step, line } = fallbackStep(unit, values, shapeOf, records, { "fallback": sides.fallback, "owned": fallbacks, layer });
            steps.push(step);
            description.push(line);
        } else if (unit.fused) {
            unit.outputs.filter((output) => !assignedInPlace.has(output)).forEach((output) => pool.take(output));
            const aliases = location === HOST ? new Map() : aliasesOf(unit, inPlace);
            const own = new Map(unit.inputs.filter((input) => packed.has(input)).map((input) => [input, packed.get(input)]));
            const kernel = generator.emit(aliases.size > 0 || anyBatch || own.size > 0 ? { ...unit, aliases, anyBatch, "packed": own } : unit, values, shapes, target);
            const kept = location === HOST ? hostConstants(kernel.constants ?? []) : keepConstants(kernel.constants ?? []);
            steps.push(generatedStep(kernel, unit.inputs.map((input) => records[input]), unit.outputs.map((output) => records[output]), kept));
            const dtype = values[unit.members.at(-1).output].dtype;
            description.push(describe(unit, layer, kernel.name ?? `${generator.backend}.generated`, dtype, generator.computeDType?.(dtype) ?? dtype));
        } else {
            const output = unit.output;
            pool.take(output);
            // Inputs its kernel reads packed (packed-reads.js): position -> bits.
            const reads = location === HOST ? null : new Map(unit.inputs.flatMap((input, position) => (packed.has(input) ? [[position, packed.get(input)]] : [])));
            const { run, scratch, scratchLayout, constants, as, line } = unitKernel(unit, values, shapeOf, { backend, "device": target, overrides, layer, anyBatch, "packed": reads });
            const inputs = unit.inputs.map((input) => records[input]);
            if (location === HOST) {
                // A host kernel's scratch memory and constants, as host plans give them (host-plan.js).
                steps.push(hostStep(run, inputs, records[output], scratch > 0 ? { "data": new Uint8Array(scratch) } : null, hostConstants(constants)));
            } else {
                // Memory a device kernel asks for, of its own (partial sums, say): allocated
                // below, then handed to every run; and its constants.
                const own = { "buffer": null };
                if (scratch > 0) {
                    scratchRequests.push({ "byteLength": scratch, "layout": scratchLayout, own });
                }
                const kept = keepConstants(constants);
                // A kernel cast around writes memory of its own, rounded into the result.
                const widened = as === values[output].dtype ? null : castAround(records[output], as, { backend, device, allocate });
                steps.push(widened === null ? () => run(inputs, records[output], own.buffer, kept) : () => {
                    run(inputs, widened.record, own.buffer, kept);
                    widened.round();
                });
            }
            description.push(line);
        }
        // A tool that times the device's work (its `timing`: tests/bench/kernels/webgpu-profile.mjs) is
        // told what each step runs, the line of the plan's description.
        if (location !== HOST && target.timing) {
            const step = steps.pop();
            const label = description.at(-1);
            steps.push(() => {
                target.timing.label = label;
                return step();
            });
        }
        devicePool.release(position);
        hostPool.release(position);
    });

    // The kernels' scratch memory, kept with the plan, which counts it; in the layout each asks
    // for, where the device's memory is typed (WebGL's textures). A device that shares it among
    // kernels, which run one after another, says how (allocateScratch()); else a buffer each.
    if (device.allocateScratch && scratchRequests.length > 0) {
        const shared = device.allocateScratch(scratchRequests.map(({ byteLength, layout }) => ({ byteLength, layout })));
        scratchRequests.forEach((request, k) => {
            request.own.buffer = shared.buffers[k];
        });
        buffers.push(...shared.owned);
        bytes += shared.bytes;
    } else {
        for (const { byteLength, layout, own } of scratchRequests) {
            own.buffer = layout === undefined ? device.allocate(byteLength) : device.allocate(byteLength, layout);
            buffers.push(own.buffer);
            bytes += Math.ceil(byteLength / 4) * 4;
        }
    }

    const assignPhase = finishPhases(phases, deviceAssigns);
    const endsTurn = keepResults ? null : turnEndOf(phases, units, phaseOf, origin, { values, hostAssigns, variablesOnDevice, "canStore": (dtype) => device.canStore(dtype) });
    // The variables whose values a run takes when it starts (the others: after its submit).
    const readAtStart = [...new Set([...variablesOnDevice, ...variablesOnHost.filter((index) => !endsTurn?.later.has(index))].map((index) => values[index].name).concat(inPlace.map(({ variable }) => variable)))];
    return { host, "device": onDevice, phases, assignPhase, endsTurn, inPlace, variablesOnHost, variablesOnDevice, "packedReads": new Set(packed.keys()), readAtStart, deviceAssigns, hostAssigns, hostInputs, kept, aside, inPlaceInputs, codeReads, handed, rootOf, buffers, bytes, description };
}
