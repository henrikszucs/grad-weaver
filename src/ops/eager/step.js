// The step of a call of a Computation or an eager op: the graph that the call's function emits for
// its signature, with an input per tensor and number, compiled for the call's resource as a step
// that reads the tensors fed on the device where they are and hands its results over (Executable's
// `fedOnDevice` and `handOver`); and its runs, numbers fed as scalars.

import { getResource } from "../../backend/resources.js";
import { createBuilder } from "../../core/graph/builder.js";
import { Graph, SymbolicTensor } from "../../core/graph/graph.js";
import { Executable } from "../../core/runtime/executable/index.js";
import { Tensor } from "../../core/tensor/index.js";
import { withGradients } from "./gradients.js";

const nameOf = (position) => `input${position}`;

/**
 * Makes the step of a call: `build(ops, inputs)` emits its ops into a new graph (`ops`: the op
 * builder with gradients(), gradients.js), given an input per argument that is a tensor or a
 * number (undefined for any other), and returns what it gives: a symbolic tensor of that graph, or
 * an array of them. Returns the step: { executable, resource,
 * single, dtypes, onGpu, running, dropped } (`running`: the calls that run it now; `dropped`: true
 * once its cache let it go, cache.js).
 * - args:        the call's arguments
 * - resource:    the id of the resource it runs on
 * - onDevice:    per argument, true for a tensor fed on the device (signature.js placeOf())
 * - numberDType: (position) => the dtype of the scalar that a number there is fed as
 * - fallback:    the Executable's `fallback` ({ resource, backend, device }), or null
 * - what:        what gives the call, for messages
 * Throws what the op builder throws for the call (a shape or dtype an op does not take), or the
 * CompileError of an op the resource has no kernel for.
 */
export function makeStep(build, args, { resource, onDevice, numberDType, fallback = null, what }) {
    const graph = new Graph();
    // The op builder, and gradients() (gradients.js), which only a Computation's call() takes.
    const ops = withGradients(graph, createBuilder(graph));
    const dtypes = args.map((argument, position) => (typeof argument === "number" ? numberDType(position) : null));
    const inputs = args.map((argument, position) => {
        if (argument instanceof Tensor) {
            return ops.input(nameOf(position), [...argument.shape], argument.dtype);
        }
        return typeof argument === "number" ? ops.input(nameOf(position), [], dtypes[position]) : undefined;
    });
    const given = build(ops, inputs);
    const single = !Array.isArray(given);
    const fetches = single ? [given] : given;
    if (fetches.length === 0 || fetches.some((fetch) => !(fetch instanceof SymbolicTensor) || fetch.graph !== graph)) {
        throw new TypeError(`${what} must give a value made with the op builder it was given, or a non-empty array of them.`);
    }
    if (graph.inputs.size !== inputs.filter((input) => input !== undefined).length) {
        throw new TypeError(`${what} made an input of its own (ops.input()): its inputs are the tensors and numbers it is given.`);
    }
    if (graph.variables.size > 0 || graph.nodes.some((node) => node.op === "read" || node.op === "assign")) {
        throw new TypeError(`${what} reads or assigns a variable, which it has none of: ops.read() and ops.assign() are for layers and optimizers.`);
    }
    const { backend, device } = getResource(resource);
    const executable = new Executable(graph, { fetches }, {
        backend,
        device,
        resource,
        fallback,
        "fedOnDevice": args.flatMap((argument, position) => (onDevice[position] ? [nameOf(position)] : [])),
        "handOver": true
    });
    return { executable, resource, single, dtypes, "onGpu": device.hostMemory === false, "running": 0, "dropped": false };
}

/**
 * Runs a step on the arguments of a call of its signature. Resolves to its results, a tensor or
 * an array of them: on the step's resource where that is a GPU, else on the host. Numbers are fed
 * as scalars of their dtypes. A step that its cache let go of while it ran is disposed after.
 */
export async function runStep(step, args) {
    const feeds = {};
    const made = [];
    args.forEach((argument, position) => {
        if (argument instanceof Tensor) {
            feeds[nameOf(position)] = argument;
        } else if (typeof argument === "number") {
            const scalar = new Tensor([argument], [], { "dtype": step.dtypes[position] });
            made.push(scalar);
            feeds[nameOf(position)] = scalar;
        }
    });
    step.running += 1;
    try {
        const results = await step.executable.run({ feeds, "keep": step.onGpu });
        return step.single ? results[0] : results;
    } finally {
        made.forEach((scalar) => scalar.dispose());
        step.running -= 1;
        if (step.dropped && step.running === 0) {
            step.executable.dispose();
        }
    }
}
