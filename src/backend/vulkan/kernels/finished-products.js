// Products finished by element-wise work (core/compiler/epilogues.js): a matmul or matmulTransposed
// of 16-bit floats on the matrix units (matrix-product.js) whose result only one fused group of
// element-wise instructions reads, of its shape, with that group's work done as the product's
// results are stored, in place of their writing: a dense layer's bias and activation, the residual
// added after a projection, an activation's gradient. The result is never written out and read
// back. Each value is the product's rounded to its dtype, as the group would have read it, and the
// group's members are the element-wise emitter's (elementwise.js), so the values are those of the
// product and the group apart. Where the result's rows are of a multiple of 8 values, the work's
// inputs of the result's shape are read and its outputs written 8 values at a time, 16 or 32 bytes,
// as the product writes its own; its other inputs (a bias, a row's statistics) a value at a time.
// Values of 16-bit floats or of 32 bits only, so that each is a half or a whole word.

import { sameShape } from "../../../core/graph/shape.js";
import { broadcastSteps, offsetExpression } from "../../webgpu/wgsl/indexing.js";
import { layoutOf } from "../dtypes.js";
import { memberLines } from "./elementwise.js";
import { dispatcherOf, pipelineOf } from "./helpers.js";
import { matricesTake, matrixProductPasses, matrixProductWhole } from "./matrix-product.js";

const PRODUCTS = new Set(["matmul", "matmulTransposed"]);
// The device feature of the matrix units of each dtype (register.js).
const FEATURES = { "bfloat16": "bfloat16Matrix", "float16": "cooperativeMatrix" };
const WORDS = new Set(["f32", "i32", "u32"]);

// True if a value of `dtype` is a half of a word (bfloat16's top half) or a word, as `target` holds it.
function inWords(dtype, target) {
    const layout = layoutOf(dtype, target);
    return layout !== null && (layout.topHalf === true || WORDS.has(layout.storage));
}

/**
 * The generator's canFinish(product, unit, program, device): whether `device` can run the product
 * (an instruction) finished by the fused group `unit`, which alone reads its result: a product the
 * matrix units take, of the group's shape, whose work writes no variable (in place) and reads no
 * variable of integers (which a plan may hold packed); its values of the result's shape in words or
 * halves of them; its buffers within the device's bindings. Whether the sizes suit the kernel is
 * known only with the batch size: finishes().
 */
export function canFinish(product, unit, { values, assigns }, device) {
    const dtype = values[product.output].dtype;
    const shape = values[product.output].shape;
    const assigned = new Set(assigns.map((assign) => assign.value));
    const { target } = device;
    const read = (input) => {
        const value = values[input];
        if (value.kind === "variable" && !["float32", "bfloat16", "float16"].includes(value.dtype)) {
            return false;
        }
        return input === product.output || (sameShape(value.shape, shape) ? inWords(value.dtype, target) : layoutOf(value.dtype, target) !== null);
    };
    return PRODUCTS.has(product.op) && Object.hasOwn(FEATURES, dtype) && device.features.has(FEATURES[dtype])
        && product.inputs.every((input) => values[input].dtype === dtype)
        && sameShape(values[unit.members[0].output].shape, shape)
        && unit.outputs.every((output) => !assigned.has(output) && inWords(values[output].dtype, target))
        && unit.inputs.every(read)
        && product.inputs.length + unit.inputs.length - 1 + unit.outputs.length <= device.maxBindings;
}

// The node of a unit's product, for its kernel: concrete shapes.
function productNode({ op, attrs, inputs, output }, values, shapes) {
    const record = (index) => ({ "shape": shapes[index], "dtype": values[index].dtype });
    return { op, attrs, "inputs": inputs.map(record), "output": record(output) };
}

/**
 * The generator's finishes(unit, values, shapes, device): whether the kernel finishes the product
 * of a unit of canFinish() at these shapes: a product on the matrix units whose sum is not split
 * (matrix-passes.js). Else the plan runs the product and the group apart.
 */
export function finishes(unit, values, shapes, device) {
    const node = productNode(unit.product, values, shapes);
    return matricesTake(node, device) && matrixProductWhole(node);
}

// The value `j` of 8 (0 to 7) of words read as vec4<u32>s, `name` the first, `${name}b` the second
// where a value is a word; else the halves of `name`'s.
function eighth(name, j, layout) {
    if (layout.topHalf) {
        const word = `${name}[${j >> 1}]`;
        return `bitcast<f32>(${j % 2 === 0 ? `${word} << 16u` : `${word} & 0xffff0000u`})`;
    }
    const word = `${j < 4 ? name : `${name}b`}[${j % 4}]`;
    return layout.storage === "u32" ? word : `bitcast<${layout.storage}>(${word})`;
}

// The functions finish8() and finish1() of resultsOf() for a unit, in `shader` (the template's, so
// that the helpers they call are its), and the bindings of the work's inputs and outputs.
function finishOf(unit, values, shapes, vectors) {
    const { product } = unit;
    const shape = shapes[product.output];
    const dtype = values[product.output].dtype;
    const extras = unit.inputs.slice(product.inputs.length);
    const whole = (input) => vectors === 8 && sameShape(shapes[input], shape);
    return (shader) => {
        const layout = (index) => shader.layout(values[index].dtype);
        const bindings = [
            ...extras.map((input, k) => `@group(0) @binding(${2 + k}) var<storage, read> input${2 + k}: array<${whole(input) ? "vec4<u32>" : layout(input).storage}>;`),
            ...unit.outputs.map((output, k) => `@group(0) @binding(${2 + extras.length + k}) var<storage, read_write> output${k}: array<${vectors === 8 ? "vec4<u32>" : layout(output).storage}>;`)
        ];
        // The work on value `j` of the invocation's (its sum `sum`, its place `at`), its loads of
        // the inputs not read whole before it.
        const work = (j, sum, at) => {
            const operands = new Map([[product.output, { "name": `p${j}`, dtype }]]);
            const lines = [`    let p${j} = ${shader.round(sum, dtype)};`];
            extras.forEach((input, k) => {
                const name = `x${k}_${j}`;
                const steps = broadcastSteps(shapes[input], shape);
                const at0 = sameShape(shapes[input], shape) ? at : offsetExpression(at, shape, steps);
                lines.push(`    let ${name} = ${whole(input) ? eighth(`w${k}`, j, layout(input)) : shader.load(`input${2 + k}[${at0}]`, values[input].dtype)};`);
                operands.set(input, { name, "dtype": values[input].dtype });
            });
            lines.push(...memberLines(shader, unit.members, values, operands, `_${j}`));
            return { lines, operands };
        };
        const helpers = [];
        if (vectors === 8) {
            const lines = ["fn finish8(at: u32, low: vec4f, high: vec4f) {"];
            extras.forEach((input, k) => {
                if (whole(input)) {
                    const halves = layout(input).topHalf === true;
                    lines.push(`    let w${k} = input${2 + k}[at / ${halves ? 8 : 4}u];`, ...(halves ? [] : [`    let w${k}b = input${2 + k}[at / 4u + 1u];`]));
                }
            });
            const each = Array.from({ "length": 8 }, (_, j) => work(j, `${j < 4 ? "low" : "high"}.${"xyzw"[j % 4]}`, j === 0 ? "at" : `(at + ${j}u)`));
            each.forEach(({ lines: own }) => lines.push(...own));
            unit.outputs.forEach((output, k) => {
                const stored = (j) => shader.store(each[j].operands.get(output).name, values[output].dtype);
                if (layout(output).topHalf === true) {
                    // Rounded to bfloat16 already: the top halves of the f32s' bits.
                    const half = (j) => `bitcast<u32>(${each[j].operands.get(output).name})`;
                    const pair = (j) => `(${half(j)} >> 16u) | (${half(j + 1)} & 0xffff0000u)`;
                    lines.push(`    output${k}[at / 8u] = vec4<u32>(${[0, 2, 4, 6].map(pair).join(", ")});`);
                } else {
                    const word = (j) => (layout(output).storage === "u32" ? stored(j) : `bitcast<u32>(${stored(j)})`);
                    lines.push(`    output${k}[at / 4u] = vec4<u32>(${[0, 1, 2, 3].map(word).join(", ")});`, `    output${k}[at / 4u + 1u] = vec4<u32>(${[4, 5, 6, 7].map(word).join(", ")});`);
                }
            });
            helpers.push(...lines, "}");
        } else {
            const { lines, operands } = work(0, "sum", "at");
            helpers.push("fn finish1(at: u32, sum: f32) {", ...lines, ...unit.outputs.map((output, k) => `    output${k}[at] = ${shader.store(operands.get(output).name, values[output].dtype)};`), "}");
        }
        return { bindings, helpers };
    };
}

/**
 * The generator's kernel of a unit of a finished product, at shapes that finishes() takes: one
 * pass of the products' template, which binds the product's operands, the work's other inputs,
 * then its outputs (the unit's inputs, then its outputs, in order).
 */
export function emitFinished(unit, values, shapes, device) {
    const node = productNode(unit.product, values, shapes);
    const vectors = node.output.shape.at(-1) % 8 === 0 ? 8 : 1;
    const { passes: [pass] } = matrixProductPasses(node, device.target, finishOf(unit, values, shapes, vectors));
    const dispatch = pass.count === 0 ? null : dispatcherOf(device, pipelineOf(device, pass.source), pass.workgroups);
    return {
        "run": (inputs, outputs) => {
            if (dispatch !== null) {
                dispatch(inputs, outputs);
            }
        },
        "source": pass.source,
        "constants": []
    };
}
