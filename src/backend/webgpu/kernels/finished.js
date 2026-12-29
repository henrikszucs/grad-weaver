// Convolutions and products of float32 finished by the element-wise work after them (core/
// compiler/epilogues.js), on the backends that write WGSL: which ones a generator finishes
// (canFinishOnShaders()), with which kernel at a batch size (finishingShader(): the one that
// selection gives the convolution or product alone, where that kernel takes a finish,
// ../shaders/finish.js), and "webgpu"'s generator's side of it: finishes() and its kernel
// (emitFinished()), which serves any batch size as its generated kernels do (batch-sizes.js).
// "vulkan" and "cuda" make the kernel with their own dispatches
// (../../vulkan/kernels/finished-shaders.js).

import { getDType } from "../../../core/dtype/index.js";
import { sameShape } from "../../../core/graph/shape.js";
import { selectKernel } from "../../kernels.js";
import { conv2dShader, conv2dTransposeShader, convTiledShader, depthwiseConvShader, finishOf, matmulShader } from "../shaders/index.js";
import { memberLines } from "../wgsl/index.js";
import { batchOf, generalPasses, shapesAtBatch } from "./batch-sizes.js";
import { bindingOf } from "./helpers.js";

const CONVOLUTIONS = ["conv2d", "conv2dBias", "conv2dTranspose"];
const PRODUCTS = ["matmul", "dense", "matmulTransposed"];

// The kernels that take a finish, by their names after the backend's ("conv2d.tiled"), with the
// function that builds the shader of one: shader(node, target, finish). Not the split ones, whose
// partial sums would be memory of their own for each, nor the phases of a strided transpose, nor
// the products of few rows (rows-product.js), whose kernel takes no finish.
const FINISHED = new Map([
    ...CONVOLUTIONS.flatMap((op) => [[`${op}.tiled`, convTiledShader], [`${op}.depthwise`, depthwiseConvShader]]),
    ["conv2d.direct", conv2dShader],
    ["conv2dBias.direct", conv2dShader],
    ["conv2dTranspose.direct", conv2dTransposeShader],
    ...PRODUCTS.map((op) => [`${op}.tiled`, matmulShader])
]);

/**
 * The generators' canFinish(product, unit, program, device) of the WGSL kernels: a conv2d,
 * conv2dBias or conv2dTranspose, or a matmul, dense or matmulTransposed, of float32 whose result
 * `unit`, a fused group of its shape, alone reads; the group writing no variable (in place) and
 * reading no variable of integers (which a plan may hold packed); the product's inputs, the
 * group's other inputs and its outputs within the device's bindings. Which kernel finishes it is
 * known only with the batch size: finishingShader().
 */
export function canFinishOnShaders(product, unit, { values, assigns }, device) {
    const shape = values[product.output].shape;
    const assigned = new Set(assigns.map((assign) => assign.value));
    return (CONVOLUTIONS.includes(product.op) || PRODUCTS.includes(product.op))
        && [...product.inputs, product.output].every((index) => values[index].dtype === "float32")
        && sameShape(values[unit.members[0].output].shape, shape)
        && unit.outputs.every((output) => !assigned.has(output))
        && unit.inputs.every((input) => values[input].kind !== "variable" || getDType(values[input].dtype).kind === "float")
        && product.inputs.length + unit.inputs.length - 1 + unit.outputs.length <= device.maxBindings;
}

// The node of a unit's product at concrete shapes, with their symbolic forms, as the plan gives a
// kernel its node (core/runtime/executable/units.js).
function productNode({ op, attrs, inputs, output }, values, shapes) {
    const record = (index) => ({ "shape": shapes[index], "dtype": values[index].dtype, "symbolic": values[index].shape });
    return { op, attrs, "inputs": inputs.map(record), "output": record(output) };
}

/**
 * The function of the shader that finishes a unit's convolution or product at these shapes on
 * `backend`'s `device`, shader(node, target, finish): of the kernel that selection gives it alone,
 * where it takes a finish (FINISHED); else null, and the plan runs the two apart. Finishing never
 * changes the kernel that works out the sums.
 */
export function finishingShader(unit, values, shapes, device, backend) {
    const kernel = selectKernel(productNode(unit.product, values, shapes), backend, device);
    return FINISHED.get(kernel.name.slice(backend.length + 1)) ?? null;
}

/**
 * The pass of a unit's finished convolution or product at `shapes`, of the shader `shader`
 * (finishingShader()), with the finish made by `memberLines` (the backend's emitter):
 * { source, workgroups, count, occupancy }.
 */
export function finishedPass(shader, unit, values, shapes, target, memberLines) {
    return shader(productNode(unit.product, values, shapes), target, finishOf(unit, values, shapes, memberLines));
}

/** "webgpu"'s finishes(unit, values, shapes, device): finishingShader() gives a kernel. */
export function finishes(unit, values, shapes, device) {
    return finishingShader(unit, values, shapes, device, "webgpu") !== null;
}

/**
 * "webgpu"'s kernel of a finished convolution or product at shapes that finishes() takes: the
 * shader binds the product's inputs, the group's other inputs, then its outputs (the unit's
 * inputs, then its outputs). In a plan for any batch size, a source that serves every one where it
 * can, its parameters the kernel's constant (batch-sizes.js), as the generated kernels' (helpers.js).
 */
export function emitFinished(unit, values, shapes, device) {
    const shader = finishingShader(unit, values, shapes, device, "webgpu");
    const indices = [...unit.inputs, unit.product.output, ...unit.members.map((member) => member.output)];
    const shapesAt = shapesAtBatch(indices, values);
    const [pass] = generalPasses(device, unit.anyBatch ? batchOf(indices.map((index) => [values[index].shape, shapes[index]])) : undefined, (batch) => {
        const { source, workgroups, count } = finishedPass(shader, unit, values, batch === undefined ? shapes : shapesAt(batch), device.target, memberLines);
        return { "passes": [{ source, workgroups, count }] };
    });
    const binding = unit.inputs.length + unit.outputs.length;
    const general = pass.general !== null && binding < device.maxBindings ? pass.general : null;
    const source = general === null ? pass.source : general.text(binding, 0);
    const pipeline = device.pipeline(source);
    const bind = bindingOf(device, pipeline);
    return {
        "run": (inputs, outputs, kept) => {
            if (pass.count === 0) {
                return;
            }
            const buffers = [...inputs, ...outputs];
            if (general !== null) {
                buffers.push(kept[0].data);
            }
            device.dispatch(pipeline, bind(buffers), pass.workgroups);
        },
        source,
        "constants": general === null ? [] : [{ "values": general.values, "dtype": "uint32" }]
    };
}
