// Products finished by the element-wise work after them (epilogues), after fusion (fusion.js): a
// product whose result only one fused unit reads, and nothing else (no fetch, no assignment),
// becomes one unit with it, which the backend's kernel computes as it stores the product's results:
// the result is never written to memory and read back. A dense layer's bias and activation, the
// residual added after a projection, an activation's gradient after the product of the gradient,
// a batch normalization of a prediction after a convolution: each a pass over the product's result
// less, and its write. The backend's generator decides which products it finishes (its
// canFinish(): the convolutions of float32 on "webgpu", "vulkan" and "cuda",
// backend/webgpu/kernels/finished.js; the products of 16-bit floats on the matrix units of
// "vulkan" and "cuda", backend/vulkan/kernels/finished-products.js), and at each batch size
// whether its kernel takes the sizes (finishes()): where not, the plan runs the two apart
// (core/runtime/executable/units.js).

/**
 * Returns the program with each product that `canFinish(product, unit)` allows joined with the
 * fused unit that alone reads its result: one unit
 * { fused: true, product, members, inputs, outputs, scopes, group }, the product's instruction, the
 * group's members and outputs, the product's inputs then the group's others, and the group's unit
 * as it was (to run apart), in the group's place.
 */
export function finishProducts(program, canFinish) {
    const { instructions, fetches, assigns } = program;
    const leaving = new Set([...fetches, ...assigns.map((assign) => assign.value)]);
    // Value -> the units that read it.
    const readers = new Map();
    for (const unit of instructions) {
        for (const input of new Set(unit.inputs)) {
            readers.set(input, [...(readers.get(input) ?? []), unit]);
        }
    }
    // Fused unit -> the product it finishes.
    const finished = new Map();
    for (const unit of instructions) {
        if (unit.fused || unit.passthrough || leaving.has(unit.output)) {
            continue;
        }
        const reading = readers.get(unit.output) ?? [];
        if (reading.length === 1 && reading[0].fused && !finished.has(reading[0]) && canFinish(unit, reading[0])) {
            finished.set(reading[0], unit);
        }
    }
    if (finished.size === 0) {
        return program;
    }
    const products = new Set(finished.values());
    const units = instructions.filter((unit) => !products.has(unit)).map((unit) => {
        const product = finished.get(unit);
        if (product === undefined) {
            return unit;
        }
        return {
            "fused": true,
            product,
            "members": unit.members,
            "inputs": [...product.inputs, ...unit.inputs.filter((input) => input !== product.output)],
            "outputs": unit.outputs,
            "scopes": [...new Set([...product.scopes, ...unit.scopes])],
            "group": unit
        };
    });
    return { ...program, "instructions": units };
}
