// The plan of a step on a device with memory of its own (a GPU), for one batch size. Each unit
// runs on the device or on the host (compiler/placement.js), in phases (device-phases.js);
// kernels on the device only queue work. device-run.js runs the plan. Results match the
// interpreter within the device's precision, not bit for bit.

import { computeDType, selectKernel } from "../../../backend/kernels.js";
import { getReferenceKernel } from "../../../ops/reference/index.js";
import { HOST } from "../../compiler/placement.js";
import { getDType } from "../../dtype/index.js";
import { resolveShape, sizeOf } from "../../graph/shape.js";
import { finishPhases, planPhases, planTransfers, turnEndOf } from "./device-phases.js";
import { aliasesOf, inPlaceAssigns } from "./in-place.js";
import { BufferPool, lastUses } from "./memory.js";
import { describe, generatedStep, hostStep, kernelNode, outputsOf } from "./steps.js";

/**
 * Prepares a step for one batch size (undefined for a step without a batch dimension).
 * - sides:     where each unit runs (sides.js)
 * - overrides: op -> kernel name, forced
 * - buffers:   collects the buffers that the plan allocates on the device
 * Returns { host, device, phases, assignPhase, endsTurn, inPlace, variablesOnHost,
 * variablesOnDevice, deviceAssigns, hostAssigns, buffers, bytes, description }: a record per
 * value on each side, the phases with their steps and transfers, the phase of the assignments on
 * the device, where a run may end its turn early (turnEndOf()), the assignments made in place
 * (in-place.js), the variables read on each side, the assignments on each side, the plan's
 * device memory and its size, and a line per unit for plan().
 */
export function buildDevicePlan(program, batch, sides, overrides, buffers) {
    const { values, instructions, fetches, assigns } = program;
    const { device } = sides.onDevice;

    // One record per value on each side: { data, shape, dtype, constant, owned }. On the
    // host, `data` is a typed array; on the device, a buffer. `owned` marks memory of the plan.
    const host = values.map((value) => {
        const constant = value.kind === "constant" ? value.data : null;
        return { "data": constant, "shape": null, "dtype": value.dtype, constant, "owned": false };
    });
    const onDevice = values.map((value) => ({ "data": null, "shape": null, "dtype": value.dtype, "owned": false }));
    const shapeOf = (index) => {
        if (host[index].shape === null) {
            host[index].shape = resolveShape(values[index].shape, batch);
            onDevice[index].shape = host[index].shape;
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
            units.push(unit);
        }
    }
    units.forEach((unit) => outputsOf(unit).forEach((output) => {
        origin[output] = sides.locationOf(unit);
    }));
    const schedule = planPhases(units, origin, sides);
    const { phases, phaseOf, order, endOf } = schedule;
    const { deviceAssigns, hostAssigns, variablesOnHost, variablesOnDevice, written } = planTransfers(program, units, origin, schedule, sides);

    let bytes = 0;
    // Memory that only this value uses, for the whole step.
    const dedicated = (index) => {
        const size = device.byteLength(values[index].dtype, sizeOf(shapeOf(index)));
        const buffer = device.allocate(size);
        buffers.push(buffer);
        bytes += size;
        return buffer;
    };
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
    // Values assigned in place have the variable's buffer, which the run gives them.
    const inPlace = inPlaceAssigns(program, order, sides, deviceAssigns, rootOf);
    const assignedInPlace = new Set(inPlace.map(({ index }) => index));
    const devicePool = new BufferPool(onDevice, lastUse, {
        "keyOf": (index) => device.byteLength(values[index].dtype, sizeOf(shapeOf(index))),
        "allocate": dedicated
    });
    const hostPool = new BufferPool(host, lastUse, {
        "keyOf": (index) => `${getDType(values[index].dtype).array.name}:${sizeOf(shapeOf(index))}`,
        "allocate": (index) => {
            const { array } = getDType(values[index].dtype);
            return new array(sizeOf(shapeOf(index)));
        }
    });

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
            const [source] = unit.inputs;
            const output = unit.output;
            steps.push(() => {
                records[output].data = records[source].data;
            });
            description.push(describe(unit, layer, "(shares memory)", values[output].dtype));
        } else if (unit.fused) {
            unit.outputs.filter((output) => !assignedInPlace.has(output)).forEach((output) => pool.take(output));
            const aliases = location === HOST ? new Map() : aliasesOf(unit, inPlace);
            const kernel = generator.emit(aliases.size > 0 ? { ...unit, aliases } : unit, values, host.map((record) => record.shape), target);
            steps.push(generatedStep(kernel, unit.inputs.map((input) => records[input]), unit.outputs.map((output) => records[output])));
            const dtype = values[unit.members.at(-1).output].dtype;
            description.push(describe(unit, layer, `${generator.backend}.generated`, dtype, generator.computeDType?.(dtype) ?? dtype));
        } else {
            const output = unit.output;
            pool.take(output);
            const node = kernelNode(unit, values, shapeOf);
            const kernel = selectKernel(node, backend, target, overrides);
            const { run, scratch = 0 } = kernel.create(node, target);
            const inputs = unit.inputs.map((input) => records[input]);
            if (location === HOST) {
                // A host kernel's scratch memory, as host plans give it (host-plan.js).
                steps.push(hostStep(run, inputs, records[output], scratch > 0 ? { "data": new Uint8Array(scratch) } : null));
            } else {
                // Memory a device kernel asks for, of its own (partial sums, say): kept with
                // the plan, which counts it, and handed to every run.
                let own = null;
                if (scratch > 0) {
                    own = device.allocate(scratch);
                    buffers.push(own);
                    bytes += Math.ceil(scratch / 4) * 4;
                }
                steps.push(() => run(inputs, records[output], own));
            }
            description.push(describe(unit, layer, kernel.name, node.output.dtype, computeDType(kernel, node.output.dtype)));
        }
        devicePool.release(position);
        hostPool.release(position);
    });

    const assignPhase = finishPhases(phases, deviceAssigns);
    const endsTurn = turnEndOf(phases, units, phaseOf, origin, { values, hostAssigns, variablesOnDevice, "hostOnly": (index) => !device.canStore(values[index].dtype) });
    return { host, "device": onDevice, phases, assignPhase, endsTurn, inPlace, variablesOnHost, variablesOnDevice, deviceAssigns, hostAssigns, buffers, bytes, description };
}
