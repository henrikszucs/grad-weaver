// A conformance case called as an eager op (gw.ops.eager): the call of the op builder's method that
// a build (build.js) stands for, its attributes given by position, on the build's values as tensors,
// beside the interpreter's results of the build. Free of Node, so that the CPU's sweep
// (tests/conformance/eager.test.js) and the GPUs' (gpu.js) make the same calls.

import gw from "../../../src/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor } from "../../../src/core/tensor/index.js";

// The ops of cases that no eager op is, with why.
export const EAGER_EXEMPT = {
    "input": "a graph's input: an eager op's inputs are the tensors it is given",
    "constant": "a graph's constant: an eager op's are tensors",
    "read": "a variable's value: an eager op has no variables",
    "assign": "a variable's new value: an eager op has no variables",
    "dim": "a dimension of a graph's value: a tensor's shape has its dimensions"
};

// The tensors of a build's feeds, in the order of the op's inputs.
const tensorsOf = (feeds) => Object.values(feeds).map(([values, shape, dtype]) => new Tensor(values, shape, { dtype }));

// The values that a case's prepare() makes of the given ones (build.js), as tensors: the inputs of
// its op.
function prepared(spec, given) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const symbolic = given.map((tensor, index) => ops.input(`input${index}`, tensor.shape, tensor.dtype));
    const feeds = Object.fromEntries(given.map((tensor, index) => [`input${index}`, tensor]));
    return run(graph, { feeds, "fetches": spec.prepare(ops, symbolic) });
}

// True for an attribute that names the batch dimension (BATCH, or a multiple of it), which an eager
// op, of concrete shapes, has none of.
const ofBatch = (value) => typeof value === "symbol" || (Array.isArray(value) && value.some(ofBatch));

/**
 * The eager call of a build of `op` (its definition): { run(place) }, where `place(tensor)` gives,
 * or resolves to, the tensor that the eager op is given (the host's, or one moved to a GPU
 * resource). run() resolves to { expected, actual }: the interpreter's results of the build and the
 * eager op's, as tensors, for the caller to dispose. Null where the case has an attribute that the
 * builder takes only by name, or one of the batch dimension.
 */
export function eagerCall(op, built) {
    const { spec, feeds } = built;
    const attrs = spec.attrs ?? {};
    if (Object.keys(attrs).some((name) => attrs[name] !== undefined && (!op.args.includes(name) || ofBatch(attrs[name])))) {
        return null;
    }
    const positional = op.args.map((name) => attrs[name]);
    while (positional.length > 0 && positional.at(-1) === undefined) {
        positional.pop();
    }
    return {
        "run": async (place) => {
            const given = tensorsOf(feeds);
            const expected = run(built.graph, { "feeds": Object.fromEntries(given.map((tensor, index) => [`input${index}`, tensor])), "fetches": built.step.fetches });
            expected.splice(op.outputs.length).forEach((tensor) => tensor.dispose());
            const made = spec.prepare ? prepared(spec, given) : [];
            const host = spec.prepare ? made : given;
            const inputs = await Promise.all(host.map(place));
            try {
                const eager = gw.ops.eager;
                let result;
                if (op.name === "einsum") {
                    result = await eager.einsum(positional[0], ...inputs);
                } else if (op.variadic) {
                    result = await eager[op.name](inputs, ...positional);
                } else {
                    result = await eager[op.name](...inputs, ...positional);
                }
                return { expected, "actual": Array.isArray(result) ? result : [result] };
            } catch (error) {
                expected.forEach((tensor) => tensor.dispose());
                throw error;
            } finally {
                [...new Set([...given, ...made, ...inputs])].forEach((tensor) => tensor.dispose());
            }
        }
    };
}
