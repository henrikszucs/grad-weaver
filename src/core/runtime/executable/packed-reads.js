// The variables of a step that a device plan takes as the device holds them, packed (WebGPU's int8
// and int4 weights that are not trained, backend/webgpu/device/packed.js): where every unit that
// reads one on the device is a fused group of element-wise instructions, whose generator unpacks
// such an input as it loads it (wgsl/elementwise.js), and the step neither fetches nor assigns it.
// A quantized file's codes are read so: each by a dequantize. Others are given unpacked, in a
// buffer of the run's (variables/device-store.js).

/**
 * Value index -> bits, of the variables of `program` that `device` holds packed and every unit of
 * `units` on it (`onDevice(unit)`) that reads takes packed.
 */
export function packedReads({ values, fetches, assigns }, units, device, onDevice) {
    const found = new Map();
    if (!device.packed) {
        return found;
    }
    values.forEach((value, index) => {
        const bits = value.kind === "variable" ? device.packed.bitsOf(value) : null;
        if (bits) {
            found.set(index, bits);
        }
    });
    for (const unit of units) {
        unit.inputs.filter((input) => found.has(input) && !(unit.fused && onDevice(unit))).forEach((input) => found.delete(input));
    }
    [...fetches, ...assigns.map((assign) => assign.value)].forEach((index) => found.delete(index));
    return found;
}
