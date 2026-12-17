// The gradient check of the conformance sweep: each differentiable op, in each of its cases (see
// build.js), on float64 inputs of numbers from a seed, differentiated by autodiff and by central
// differences. Free of Node; it reports mismatches as messages.

import { gradients } from "../../../src/core/compiler/autodiff.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { feedShape, randomNumbers, valuesOf } from "./values.js";

// Ops whose gradient is not the derivative of what they compute, by design, and why.
export const GRADIENT_EXEMPT = Object.freeze({
    "logicalAnd": "bools, which have no gradient",
    "logicalOr": "bools",
    "logicalXor": "bools",
    "logicalNot": "bools",
    "oneHot": "its input is class numbers",
    "randomUniform": "its input is a step number",
    "randomNormal": "its input is a step number",
    "stopGradient": "its gradient is 0, by design",
    "cast": "straight through: a rounding's gradient is taken as 1",
    "reduceWidened": "its cases cast to float32, which rounds the check's float64 inputs, as cast does (tests/unit/ops/autodiff.test.js checks it widened to float64)",
    "fakeQuantize": "straight through, as a cast",
    "quantize": "its results are codes, through which no gradient flows"
});

// The inputs that take positive numbers only: a logarithm's, a root's, a power's base, a divisor.
const POSITIVE = { "log": [0], "log1p": [0], "sqrt": [0], "rsqrt": [0], "reciprocal": [0], "pow": [0], "div": [1], "mod": [1] };

// The inputs differentiated: the swept ones, and those a case marks (`grad`, a quantization's scales).
const swept = (input) => input.dtype === "x" || input.dtype === "y" || input.grad === true;

// Numbers from a seed in [low, high], not on any grid, so that none falls on a kink (relu's 0).
function smooth(size, seed, [low, high]) {
    const next = randomNumbers(seed);
    return Array.from({ "length": size }, () => low + next() * (high - low));
}

// Runs the graph in the interpreter and gives each fetch's values.
function evaluate(graph, fetches, feeds) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, { dtype })]));
    const outputs = run(graph, { "feeds": tensors, fetches });
    const values = outputs.map((tensor) => Array.from(tensor[VALUES]));
    [...outputs, ...Object.values(tensors)].forEach((tensor) => tensor.dispose());
    return values;
}

/**
 * Builds the gradient of a case: its swept inputs float64, a loss of its outputs that weighs
 * each element differently (o · sin(1.3 o + 0.7), summed), and the gradient of each swept input.
 * Returns { graph, step, feeds, sources, loss }, or null where the case has no swept input, the
 * op does not take float64, or the case's dtypes leave float64 out.
 */
export function buildGradient(op, spec) {
    if (!spec.inputs.some(swept)) {
        return null;
    }
    // A case whose dtypes leave float64 out keeps its swept inputs at its first one; only the
    // inputs it marks are differentiated then.
    const fixed = spec.dtypes && !spec.dtypes.includes("float64") ? spec.dtypes[0] : null;
    const differentiated = (input) => (fixed ? input.grad === true : swept(input));
    const dtypeOf = (input) => (differentiated(input) ? "float64" : (swept(input) && input.grad !== true ? fixed : input.dtype));
    const graph = new Graph();
    const ops = createBuilder(graph);
    const given = spec.inputs.map((input, index) => ops.input(`input${index}`, input.shape, dtypeOf(input)));
    let outputs;
    try {
        outputs = graph.addNode(op, spec.prepare ? spec.prepare(ops, given) : given, spec.attrs ?? {});
    } catch (error) {
        if (error instanceof TypeError || error instanceof RangeError) {
            return null;
        }
        throw error;
    }
    let loss = null;
    for (const output of outputs) {
        const value = output.dtype === "float64" ? output : ops.cast(output, "float64");
        const term = ops.reduceSum(ops.mul(value, ops.sin(ops.add(ops.mul(value, 1.3), 0.7))));
        loss = loss ? ops.add(loss, term) : term;
    }
    const sources = given.filter((_, index) => differentiated(spec.inputs[index]));
    const grads = gradients(graph, ops, loss, sources);
    const feeds = {};
    spec.inputs.forEach((input, index) => {
        const shape = feedShape(input);
        const size = shape.reduce((product, length) => product * length, 1);
        const range = (POSITIVE[op] ?? []).includes(index) ? [0.5, 3] : [-3, 3];
        const dtype = dtypeOf(input);
        feeds[`input${index}`] = differentiated(input) ? [smooth(size, 104729 * (index + 1), range), shape, dtype] : [valuesOf(input, shape, dtype, 7919 * (index + 1)), shape, dtype];
    });
    const names = spec.inputs.map((_, index) => `input${index}`).filter((_, index) => differentiated(spec.inputs[index]));
    return { graph, "step": { "fetches": grads.filter((grad) => grad !== null) }, feeds, names, grads, loss };
}

/**
 * Compares each swept input's gradient with central differences of the loss, at up to `samples`
 * elements of each input spread over it. Returns the mismatches as messages.
 */
export function checkGradient(op, spec, built, { samples = 12, tolerance = 1e-5 } = {}) {
    const { graph, feeds, grads, loss, names } = built;
    const messages = [];
    names.forEach((name, source) => {
        const values = feeds[name][0];
        const analytic = grads[source] === null ? values.map(() => 0) : evaluate(graph, [grads[source]], feeds)[0];
        const step = Math.max(1, Math.ceil(values.length / samples));
        for (let element = 0; element < values.length; element += step) {
            const h = 1e-6 * Math.max(1, Math.abs(values[element]));
            const at = (delta) => {
                const moved = [...values];
                moved[element] += delta;
                return evaluate(graph, [loss], { ...feeds, [name]: [moved, feeds[name][1], "float64"] })[0][0];
            };
            const numeric = (at(h) - at(-h)) / (2 * h);
            const allowed = tolerance * Math.max(1, Math.abs(numeric), Math.abs(analytic[element]));
            if (!(Math.abs(numeric - analytic[element]) <= allowed)) {
                messages.push(`${op} (${spec.name}), ${name}[${element}]: autodiff gives ${analytic[element]}, differences ${numeric}`);
            }
        }
    });
    return messages;
}
