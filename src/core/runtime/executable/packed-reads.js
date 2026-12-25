// The variables of a step that a device plan takes as the device holds them, packed (the int8
// and int4 weights that are not trained of "webgpu", "vulkan" and "cuda", backend/gpu/packed.js): where every unit that
// reads one on the device is a fused group of element-wise instructions, whose generator unpacks
// such an input as it loads it (wgsl/elementwise.js), or an op whose kernel reads that input
// packed (a kernel's `packed`: the products of a quantized weight), the step does not fetch it,
// and no step of the graph assigns it. A quantized file's codes are read so: each by a dequantize, or by the product
// that took its place (ops/rewrites.js). Others are given unpacked, in a buffer of the run's
// (variables/device-store.js).

/**
 * Value index -> bits, of the variables of `program` that `device` holds packed and every unit of
 * `units` on it (`onDevice(unit)`) that reads takes packed: a fused one, or one whose kernel
 * (`kernelOf(unit)`) reads packed the inputs at those positions.
 */
export function packedReads({ values, fetches, assigns }, units, device, onDevice, kernelOf = () => null) {
    const found = new Map();
    if (!device.packed) {
        return found;
    }
    values.forEach((value, index) => {
        // One that a step assigns is held plain (the store's rule too, variables/device-store.js).
        const bits = value.kind === "variable" && !value.assigned ? device.packed.bitsOf(value) : null;
        if (bits) {
            found.set(index, bits);
        }
    });
    for (const unit of units) {
        const reads = unit.inputs.some((input) => found.has(input));
        const kernel = reads && !unit.fused && !unit.passthrough && onDevice(unit) ? kernelOf(unit) : null;
        unit.inputs.forEach((input, position) => {
            if (found.has(input) && !(onDevice(unit) && (unit.fused || kernel?.packed.includes(position)))) {
                found.delete(input);
            }
        });
    }
    [...fetches, ...assigns.map((assign) => assign.value)].forEach((index) => found.delete(index));
    return found;
}
