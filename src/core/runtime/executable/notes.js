// What the compiler notes about a step, for diagnostics (see compiler/diagnostics.js, which
// turns the notes of all steps into the list that model.diagnostics() shows): dtypes
// calculated in a wider one, and work that runs on the host because the device cannot hold
// its dtypes or has no kernel for it, or on the fallback resource (fallback.js).

import { generalKernels, kernelTakes } from "../../../backend/kernels.js";
import { HOST } from "../../compiler/placement.js";

/**
 * The notes of a step, one record per instruction: { code, dtype, computeDType, storageDType,
 * onHost, op, scope }, and `fallback`, the resource of an "op-on-fallback" note. Small work that
 * placement keeps on the host on purpose, and ops forced to a kernel, are not noted.
 * - sides:     where the units run (sides.js)
 * - overrides: op -> kernel name, forced
 */
export function findNotes(program, sides, overrides) {
    const { values, instructions } = program;
    const { device } = sides.onDevice;
    const notes = [];
    for (const unit of instructions) {
        if (unit.passthrough || (!unit.fused && unit.op === "dim")) {
            continue;
        }
        const location = sides.locationOf(unit);
        const side = sides.of(location);
        const onHost = !sides.hostMemory && location === HOST;
        // A finished product (compiler/epilogues.js), or a reduction of a group's work
        // (compiler/prologues.js), is noted as its kernel alone would be.
        const alone = unit.product ?? unit.reduction;
        for (const member of unit.fused ? [unit.product, ...unit.members, unit.reduction].filter(Boolean) : [unit]) {
            const dtype = values[member.output].dtype;
            const note = { "op": member.op, "scope": member.scopes[0] ?? null };
            const calculated = unit.fused && member !== alone ? (side.generator.computeDType?.(dtype) ?? dtype) : computeDTypeOf(side, member.op, dtype);
            if (calculated !== dtype) {
                const storageDType = onHost ? undefined : device.storageDType?.(dtype);
                notes.push({ ...note, "code": "dtype-widened", dtype, "computeDType": calculated, storageDType, onHost });
            }
            if (onHost && sides.onFallback(member, values)) {
                notes.push({ ...note, "code": "op-on-fallback", dtype, "fallback": sides.fallback.resource });
                continue;
            }
            if (onHost && !Object.hasOwn(overrides, member.op)) {
                const held = [...new Set([member.output, ...member.inputs].map((index) => values[index].dtype))];
                const unheld = held.filter((each) => !device.canStore(each));
                unheld.forEach((each) => notes.push({ ...note, "code": "dtype-on-host", "dtype": each }));
                if (unheld.length === 0 && !sides.canRunOnDevice(member, program)) {
                    notes.push({ ...note, "code": "op-on-host", dtype });
                }
            }
        }
    }
    return notes;
}

// The dtype that a side's general kernels calculate an op in, for a result of `dtype`.
function computeDTypeOf(side, op, dtype) {
    const [kernel] = generalKernels(side.backend, op, dtype, side.device).sort((a, b) => (a.name < b.name ? -1 : 1));
    return kernel ? kernelTakes(kernel, dtype, side.device).compute : dtype;
}
