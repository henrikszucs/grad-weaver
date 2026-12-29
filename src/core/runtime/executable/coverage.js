// The coverage check of a step's plan (see "Compilation pipeline" in
// docs/plans/2026-11-27-core-architecture.md): every unit must have a kernel where it runs,
// whatever the batch size turns out to be. A step that fails it cannot be created: it throws one
// CompileError that lists every problem.

import { generalKernels, kernelUsable, listKernels } from "../../../backend/kernels.js";
import { CompileError } from "../../../errors.js";
import { getOp } from "../../../ops/registry.js";
import { compileError } from "../../compiler/diagnostics.js";
import { DEVICE, HOST } from "../../compiler/placement.js";
import { fallbackProblems } from "./fallback.js";

/**
 * Checks that every unit of a step's parts (part.js: [{ program, sides }], one, or the kept part and
 * the rest) has a kernel on the side that runs it (sides.js). Only
 * *general* kernels count (those that accept every shape), so this can be decided now, and a
 * step that passes cannot fail to find a kernel later.
 *
 * A forced kernel is checked here as far as that is possible without shapes: it must
 * exist for the op, and handle the dtype of every node it is forced on with the features
 * of this device. If it has shape limits (`supports`), those are checked when a batch size
 * is prepared, where the shapes are known.
 * - overrides: op -> kernel name, forced
 * - fallback:  the resource that runs what the device's backend has no kernel for ({ backend,
 *              ... }; what runs on one other than "js", sides.fallback, is compiled there to
 *              check it, fallback.js), or null
 * - resource:  the resource id, for diagnostics
 */
export function checkCoverage(parts, { overrides, fallback, resource }) {
    const [{ sides }] = parts;
    const { backend } = sides.onDevice;
    // Each unit of the parts, with its program's values and its part's sides.
    const units = parts.flatMap((part) => part.program.instructions.map((unit) => ({ unit, "values": part.program.values, "sides": part.sides, "program": part.program })));
    const errors = [];
    const error = (code, message, details) => errors.push(compileError(code, message, { resource, ...details }));
    // On a device with memory of its own, a unit on the device must also have every value
    // in a dtype the device can hold (for it).
    const storable = ({ unit, sides: where, program }) => where.locationOf(unit) !== DEVICE || where.holdsOnDevice(unit, program);
    for (const [op, name] of Object.entries(overrides)) {
        const kernels = [...listKernels(backend, op), ...(sides.hostMemory ? [] : listKernels(sides.onHost.backend, op))];
        if (kernels.length === 0 && getOp(op).passthrough) {
            error("kernel-not-applicable", `Op "${op}" has no kernels to choose from: its result shares the memory of its input.`, { "ops": [op] });
            continue;
        }
        const forced = kernels.find((kernel) => kernel.name === name);
        if (!forced) {
            // On a device with memory of its own, the host's kernels can be forced too.
            const where = sides.hostMemory ? `backend "${backend}"` : `backend "${backend}", nor on the host ("${sides.onHost.backend}")`;
            error("kernel-not-found", `Kernel "${name}" cannot run op "${op}" on ${where}. Kernels that can: ${kernels.map((kernel) => kernel.name).join(", ") || "none"}.`, { "ops": [op] });
            continue;
        }
        const refused = new Set();
        for (const each of units) {
            const { unit, values } = each;
            if (!unit.fused && unit.op === op) {
                const side = each.sides.of(each.sides.locationOf(unit));
                if (!kernelUsable(forced, values[unit.output].dtype, side.device) || !storable(each)) {
                    refused.add(values[unit.output].dtype);
                }
            }
        }
        for (const dtype of refused) {
            error("kernel-not-usable", `Kernel "${name}" cannot run op "${op}" with dtype ${dtype} on this device.`, { "ops": [op], dtype });
        }
    }
    // backend -> "op (dtype)" -> op
    const missing = new Map();
    for (const { unit, values, sides: where } of units) {
        if (unit.fused || unit.passthrough || where.onFallback(unit, values)) {
            continue;
        }
        const dtype = values[unit.output].dtype;
        const side = where.of(where.locationOf(unit));
        if (generalKernels(side.backend, unit.op, dtype, side.device).length === 0) {
            missing.set(side.backend, (missing.get(side.backend) ?? new Map()).set(`${unit.op} (${dtype})`, unit.op));
        }
    }
    for (const [name, ops] of missing) {
        error("kernel-missing", `Backend "${name}" has no general kernel for: ${[...ops.keys()].join(", ")}.`, { "ops": [...new Set(ops.values())] });
    }
    // Ops that the device's backend has no kernel for at all run on the host only with a
    // fallback. (Placement puts work on the host on purpose too: dtypes the device cannot
    // hold or calculate exactly, small work, and `dim`; that is not a missing kernel. So an op
    // with a value the device cannot hold is not missing one either: it would run on the host
    // whatever kernels the backend had.)
    if (!sides.hostMemory && fallback === null) {
        const lacking = new Set();
        for (const { unit, values, sides: where } of units) {
            if (where.locationOf(unit) !== HOST) {
                continue;
            }
            for (const member of unit.fused ? unit.members : [unit]) {
                if (where.lacksKernel(member, values)) {
                    lacking.add(member.op);
                }
            }
        }
        if (lacking.size > 0) {
            error("kernel-missing", `Backend "${backend}" has no kernel for: ${[...lacking].join(", ")}. To run ${lacking.size === 1 ? "it" : "them"} on another resource instead, set compile.fallback to "resource:<id>" with its id (a "js" resource runs ${lacking.size === 1 ? "it" : "them"} on the CPU).`, { "ops": [...lacking] });
        }
    }
    if (sides.fallback !== null) {
        parts.forEach((part) => errors.push(...fallbackProblems(part.program, part.sides)));
    }
    if (errors.length > 0) {
        throw new CompileError(errors);
    }
}
