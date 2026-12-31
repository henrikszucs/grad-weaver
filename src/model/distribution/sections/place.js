// Which section of a model each node of its graph belongs to (see "Cutting the graph" in
// docs/plans/2026-12-10-distributed-training.md), from the section of each layer. The graph says
// enough: a forward node names its layer (its scope), a backward node is where the node it
// differentiates is (originOf()), and every other one (losses, metrics, clipping, the optimizer)
// goes where its inputs are. A variable belongs to one section, which reads and assigns it.

import { originOf } from "../../../core/compiler/autodiff.js";
import { getDType } from "../../../core/dtype/index.js";
import { resolveShape, sizeOf } from "../../../core/graph/shape.js";
import { neededNodes } from "../../../core/runtime/step.js";
import { ASSIGNED, GRADIENT } from "../../build/split.js";

// The place of a node that depends on nothing but constants and what is fed: it has no section of
// its own, and is calculated in each stage that uses it.
export const ANYWHERE = -1;

// The bytes of a value on the host, for a batch size.
export function bytesOfValue(value, batch = 1) {
    return sizeOf(resolveShape(value.shape, batch)) * getDType(value.dtype).array.BYTES_PER_ELEMENT;
}

/**
 * The names of a model's layers that calculate, in the order of its passes: those that its
 * outputs (and its phases' objectives), the losses layers add and what they assign depend on. A layer that emits no node (an
 * input) is not among them.
 */
export function layersOf({ parts }) {
    // Of a model with phases (build/phases.js), the layers of its objectives too.
    const objectives = parts.phases ? parts.losses.flatMap((loss) => [loss.training, loss.inference, loss.master]).filter(Boolean) : [];
    const values = [...Object.values(parts.outputs).flatMap((outputs) => outputs ?? []), ...objectives, ...parts.extraLosses];
    const nodes = [...neededNodes(values, parts.trainingAssigns)].sort((a, b) => a.id - b.id);
    return [...new Set(nodes.map((node) => node.scope).filter((scope) => scope !== null))];
}

/**
 * The resources that "distribution.layers" (`given`: layer name -> resource) gives `names`, the layers
 * that calculate (layersOf()): a layer's own, or that of the longest leading part of its name that
 * `given` names, a Nested layer, whose layers are named under it ("backbone/dense_1" goes with
 * "backbone"). A name that is no layer, and holds none, is refused.
 */
export function placedLayers(given, names) {
    const leading = (name) => name.split("/").map((_, index, parts) => parts.slice(0, index + 1).join("/"));
    const known = new Set(names.flatMap(leading));
    const unknown = Object.keys(given).filter((name) => !known.has(name));
    if (unknown.length > 0) {
        throw new RangeError(`"distribution.layers" names ${unknown.map((name) => `"${name}"`).join(", ")}, but the model's layers that calculate are: ${names.join(", ")}.`);
    }
    const placed = {};
    for (const name of names) {
        const named = leading(name).reverse().find((part) => Object.hasOwn(given, part));
        if (named !== undefined) {
            placed[name] = given[named];
        }
    }
    return placed;
}

// The section that a node's layer says, or the layer of the node it differentiates; undefined for
// a node of no layer.
function sectionByLayer(node, sectionOf) {
    for (let each = node; each !== undefined; each = originOf(each)) {
        if (sectionOf.has(each.scope)) {
            return sectionOf.get(each.scope);
        }
    }
    return undefined;
}

// The variable whose value a graph input of a split training step is (build/split.js: a gradient,
// or an assigned value), or undefined.
function variableFed(input) {
    const name = input.attrs.name;
    return [GRADIENT, ASSIGNED].map((prefix) => (name.startsWith(prefix) ? name.slice(prefix.length) : undefined)).find(Boolean);
}

// The section nearest to an "assign" node among what its value depends on: a node of a layer, the
// read of a variable that has a section, or the input of such a variable's gradient (so that the
// optimizer's state of a split step stays beside its weight). Undefined where there is none.
function nearestSection(assign, sectionOf, owners) {
    const seen = new Set([assign]);
    for (const node of seen) {
        const variable = node.op === "read" ? node.attrs.variable : node.op === "input" ? variableFed(node) : undefined;
        const section = variable !== undefined ? owners.get(variable) : sectionByLayer(node, sectionOf);
        if (section !== undefined) {
            return section;
        }
        // A Set is walked in the order of its additions: the nearest nodes first.
        node.inputs.forEach((input) => seen.add(input.node));
    }
    return undefined;
}

// Variable name -> its section: that of the first layer that uses it; the optimizer's state and
// the metrics' accumulators go where what they are calculated from is; what depends on no layer
// (a count of steps) to the first section.
function ownersOf(graph, sectionOf) {
    const owners = new Map();
    const uses = graph.nodes.filter((node) => node.op === "read" || node.op === "assign");
    for (const node of uses) {
        if (!owners.has(node.attrs.variable) && sectionOf.has(node.scope)) {
            owners.set(node.attrs.variable, sectionOf.get(node.scope));
        }
    }
    for (const node of uses) {
        if (node.op === "assign" && !owners.has(node.attrs.variable)) {
            const section = nearestSection(node, sectionOf, owners);
            if (section !== undefined) {
                owners.set(node.attrs.variable, section);
            }
        }
    }
    for (const name of graph.variables.keys()) {
        if (!owners.has(name)) {
            owners.set(name, 0);
        }
    }
    return owners;
}

/**
 * Where every node of a graph is calculated: { places, owners }, the section of each node by its
 * id (or ANYWHERE), and of each variable by its name. `sectionOf` is the section (0, 1, ...) of
 * each layer by its name.
 */
export function placeNodes(graph, sectionOf) {
    const owners = ownersOf(graph, sectionOf);
    const places = new Array(graph.nodes.length).fill(ANYWHERE);
    for (const node of graph.nodes) {
        if (node.op === "input" || node.op === "constant") {
            continue;
        }
        if (node.op === "read" || node.op === "assign") {
            places[node.id] = owners.get(node.attrs.variable);
            continue;
        }
        const origin = originOf(node);
        if (sectionOf.has(node.scope)) {
            places[node.id] = sectionOf.get(node.scope);
        } else if (origin !== undefined && places[origin.id] !== ANYWHERE) {
            places[node.id] = places[origin.id];
        } else {
            // Where most of the bytes it needs are; of equals, the first.
            let most = -1;
            for (const input of node.inputs) {
                const bytes = places[input.node.id] === ANYWHERE ? -1 : bytesOfValue(input);
                if (bytes > most) {
                    most = bytes;
                    places[node.id] = places[input.node.id];
                }
            }
        }
    }
    return { places, owners };
}
