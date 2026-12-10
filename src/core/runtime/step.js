// What the interpreter (interpreter.js), the compiler (compiler/program/) and the executable
// (executable/) share about a step: the "assign" nodes that take effect, the nodes it needs,
// its batch size, and the checks of its fetches, of what is fed and of the variable store.

import { sameDType } from "../dtype/index.js";
import { BATCH, isBatch } from "../graph/batch.js";
import { SymbolicTensor } from "../graph/graph.js";
import { formatShape, resolveShape } from "../graph/shape.js";
import { PLACE, Tensor, VALUES } from "../tensor/index.js";

// Throws unless every fetch of a step is a value of its graph.
export function requireFetches(graph, fetches) {
    for (const fetch of fetches) {
        if (!(fetch instanceof SymbolicTensor) || fetch.graph !== graph) {
            throw new TypeError("A fetch must be a value of the graph that is run.");
        }
    }
}

// Throws if something is fed under a name that is no input of the graph.
export function requireInputs(graph, feeds) {
    for (const name of Object.keys(feeds)) {
        if (!graph.inputs.has(name)) {
            throw new Error(`The graph has no input named "${name}".`);
        }
    }
}

// The "assign" nodes that take effect in this run. No variable may be assigned twice:
// assignments are applied together at the end of the step, so the result would be ambiguous.
export function assignNodes(graph, assign) {
    let nodes = [];
    if (assign === true) {
        nodes = graph.nodes.filter((node) => node.op === "assign");
    } else if (assign) {
        nodes = [...assign];
    }
    const seen = new Set();
    for (const node of nodes) {
        if (node.op !== "assign" || graph.nodes[node.id] !== node) {
            throw new TypeError("The assignments to run must be \"assign\" nodes of the graph that is run.");
        }
        if (seen.has(node.attrs.variable)) {
            throw new Error(`Variable "${node.attrs.variable}" is assigned more than once in one step.`);
        }
        seen.add(node.attrs.variable);
    }
    return nodes;
}

// The nodes that the fetches and the assignments depend on.
export function neededNodes(fetches, assigned) {
    const needed = new Set();
    const pending = [...fetches.map((fetch) => fetch.node), ...assigned];
    while (pending.length > 0) {
        const node = pending.pop();
        if (!needed.has(node)) {
            needed.add(node);
            pending.push(...node.inputs.map((input) => input.node));
        }
    }
    return needed;
}

// The real size of the batch dimension, taken from the fed tensors.
export function batchSize(graph, feeds) {
    let batch;
    for (const [name, symbolic] of graph.inputs) {
        const tensor = feeds[name];
        if (!(tensor instanceof Tensor) || tensor.shape.length !== symbolic.shape.length) {
            continue;   // reported by feedValue() if this input is needed
        }
        symbolic.shape.forEach((dimension, axis) => {
            if (dimension !== BATCH) {
                return;
            }
            if (batch !== undefined && batch !== tensor.shape[axis]) {
                throw new RangeError(`Inputs disagree on the batch size: ${batch} and ${tensor.shape[axis]} (input "${name}").`);
            }
            batch = tensor.shape[axis];
        });
    }
    return batch;
}

// An error about a fed input also says what is wrong as data (`feed`), so that a caller can
// describe it in its own terms: { name, what: "tensor" | "shape" | "dtype", expected, actual }.
function feedError(ErrorType, message, feed) {
    return Object.assign(new ErrorType(message), { feed });
}

// For feedValue(): a tensor fed may be on any resource (a check that does not run).
const ANYWHERE = Symbol("gradweaver.step.anywhere");

/**
 * The value of an "input" node from the tensor fed to it: { data, shape, dtype, place }, `data`
 * its values on the host, or `place` where it is on `device` ({ resource, device, buffer }, see
 * core/tensor/), the device of the run, which a tensor on a resource must be on (or ANYWHERE).
 * Throws if the tensor does not fit the input. With `batch`, the size of the batch dimension, which
 * the caller knows, an input may have a multiple of it too.
 */
export function feedValue(node, tensor, device = null, batch = undefined) {
    const { name, dtype } = node.attrs;
    const shape = batch === undefined ? node.attrs.shape : resolveShape(node.attrs.shape, batch);
    if (!(tensor instanceof Tensor)) {
        throw feedError(TypeError, `Input "${name}" needs a Tensor.`, { name, "what": "tensor" });
    }
    // Only the batch dimension itself takes the size of what is fed; a multiple of it exists only
    // inside a graph (an input that lowering builds for a decomposition).
    if (shape.some((dimension) => isBatch(dimension) && dimension !== BATCH)) {
        throw feedError(RangeError, `Input "${name}" has a multiple of the batch dimension, ${formatShape(shape)}, which cannot be fed; a graph input takes the batch dimension itself.`,
            { name, "what": "shape", "expected": formatShape(shape), "actual": formatShape(tensor.shape) });
    }
    const fits = tensor.shape.length === shape.length
        && shape.every((dimension, axis) => dimension === BATCH || dimension === tensor.shape[axis]);
    if (!fits) {
        throw feedError(RangeError, `Input "${name}" expects shape ${formatShape(shape)}, but got ${formatShape(tensor.shape)}.`,
            { name, "what": "shape", "expected": formatShape(shape), "actual": formatShape(tensor.shape) });
    }
    // Two names of one layout are one dtype; the value takes the name of the input.
    if (!sameDType(tensor.dtype, dtype)) {
        throw feedError(TypeError, `Input "${name}" expects dtype ${dtype}, but got ${tensor.dtype}.`,
            { name, "what": "dtype", "expected": dtype, "actual": tensor.dtype });
    }
    const place = tensor[PLACE];
    if (place === null) {
        return { "data": tensor[VALUES], "shape": tensor.shape, dtype, place };
    }
    if (device !== ANYWHERE && place.device !== device) {
        throw new TypeError(`Input "${name}" is a tensor on resource "${place.resource}", which this step does not run on: move it with to() first.`);
    }
    return { "data": null, "shape": tensor.shape, dtype, place };
}

/**
 * Checks what is fed against the graph's inputs, as a run would, without running: each tensor fed
 * to an input of the graph must fit it (feedValue()), and their batch sizes must agree
 * (batchSize()). Throws the error the run would. For a run elsewhere (another instance's
 * resource), so that data that does not fit fails before the run is sent. `batch`: see feedValue().
 */
export function checkFeeds(graph, feeds, batch = undefined) {
    for (const [name, symbolic] of graph.inputs) {
        if (feeds[name] !== undefined) {
            feedValue(symbolic.node, feeds[name], ANYWHERE, batch);
        }
    }
    if (batch === undefined) {
        batchSize(graph, feeds);
    }
}

// The variable store of a step that reads or assigns variable `name`: throws if none was given.
export function requireVariables(variables, name) {
    if (!variables) {
        throw new Error(`The graph uses variable "${name}", but no variable store was given.`);
    }
    return variables;
}
