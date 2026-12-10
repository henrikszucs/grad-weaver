// Builds a conformance case (see cases.js) for given dtypes: a graph with the op on inputs of those
// dtypes, the step that fetches its outputs, and the values to feed. Free of Node, so that the
// GPU pages can build the same graphs.

import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { feedShape, valuesOf } from "./values.js";

/**
 * A case:
 * - name: what it covers, in messages;
 * - inputs: one per input of the op (all of a variadic op's), each { shape, dtype, values?,
 *   range?, below?, feed? }: `dtype` is "x" for the swept dtype, "y" for the second one of a
 *   case with `pairs` (else the same as "x"), or a dtype's name; see valuesOf() for the rest;
 * - attrs: the op's attributes, by name;
 * - prepare(ops, given): optional, the op's inputs made from the given ones, for an op whose
 *   inputs must agree (reduceMaxGrad takes a reduceMax): those it makes are fetched too;
 * - pairs: sweep "y" over every dtype as well as "x";
 * - dtypes: the dtypes to sweep, where not every one (default: values.js's DTYPES).
 *
 * Returns { graph, step, feeds, label, spec, x, y }, or null where the op does not take these
 * dtypes (its rules refuse them).
 */
export function buildCase(op, spec, x, y = x) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const dtypeOf = (input) => (input.dtype === "x" ? x : (input.dtype === "y" ? y : input.dtype));
    const given = spec.inputs.map((input, index) => ops.input(`input${index}`, input.shape, dtypeOf(input)));
    let outputs;
    try {
        const inputs = spec.prepare ? spec.prepare(ops, given) : given;
        outputs = graph.addNode(op, inputs, spec.attrs ?? {});
        if (spec.prepare) {
            outputs = [...outputs, ...inputs.filter((input) => !given.includes(input))];
        }
    } catch (error) {
        if (error instanceof TypeError || error instanceof RangeError) {
            return null;
        }
        throw error;
    }
    const feeds = {};
    spec.inputs.forEach((input, index) => {
        const shape = feedShape(input);
        const dtype = dtypeOf(input);
        feeds[`input${index}`] = [valuesOf(input, shape, dtype, 7919 * (index + 1)), shape, dtype];
    });
    const dtypes = x === y ? x : `${x}, ${y}`;
    return { graph, "step": { "fetches": outputs }, feeds, "label": `${op} (${spec.name}) of ${dtypes}`, spec, x, y };
}

// The dtypes a case is built for: [x, y] pairs.
export function dtypePairs(spec, dtypes) {
    const swept = spec.dtypes ?? dtypes;
    return spec.pairs ? swept.flatMap((x) => swept.map((y) => [x, y])) : swept.map((x) => [x, x]);
}
