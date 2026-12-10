// Cutting a model into sections: cutModel() makes a graph for each section, which holds its
// variables and its stages (stages.js) of every step of the model, so that a section is compiled
// and run as a model of its own, here or on another instance. A value that a stage needs from
// another one is an input of the section's graph, as the batch is. The nodes are the model's own,
// each calculated once (but for those that have no section, place.js), so a model cut in sections
// gives the results of the whole: on the CPU backends, bit for bit.

import { Graph } from "../../../core/graph/graph.js";
import { ANYWHERE, placeNodes } from "./place.js";
import { stagesOf } from "./stages.js";

// The name of the input that takes a value of the model's graph.
const CUT = "cut:";
const keyOf = (value) => `${CUT}${value.node.id}.${value.index}`;

// A section's graph while it is made: its variables, and the copies of the model's nodes.
class SectionGraph {
    graph = new Graph();
    #section;
    #places;

    constructor(section, places, variables) {
        this.#section = section;
        this.#places = places;
        variables.forEach((variable) => this.graph.variables.set(variable.name, variable));
    }

    /**
     * Adds a stage ({ nodes, gives }). Returns its step, { fetches, assigns }, and what it is fed:
     * `batch`, the model's own inputs, and `takes`, values of other stages, by their inputs' names.
     */
    add({ nodes, gives }) {
        const made = new Map();
        const batch = new Set();
        const takes = new Set();
        const valueOf = (value) => {
            const { node, index } = value;
            if (!made.has(node)) {
                const place = this.#places[node.id];
                if (node.op === "input") {
                    batch.add(node.attrs.name);
                    made.set(node, [this.#input(node.attrs.name, node.outputs[0])]);
                } else if (place === ANYWHERE || (node.op === "read" && place === this.#section)) {
                    made.set(node, this.#copy(node, valueOf));
                } else {
                    takes.add(keyOf(value));
                    return this.#input(keyOf(value), value);
                }
            }
            return made.get(node)[index];
        };
        const assigns = [];
        for (const node of nodes) {
            const outputs = this.#copy(node, valueOf);
            made.set(node, outputs);
            if (node.op === "assign") {
                assigns.push(this.graph.nodes.at(-1));
            }
        }
        return { "step": { "fetches": gives.map(valueOf), assigns }, "batch": [...batch], "takes": [...takes] };
    }

    #copy(node, valueOf) {
        const inputs = node.inputs.map(valueOf);
        this.graph.scope = node.scope;
        return this.graph.addNode(node.op, inputs, node.attrs, node.version);
    }

    // The graph input `name`, of a value's shape and dtype.
    #input(name, { shape, dtype }) {
        if (!this.graph.inputs.has(name)) {
            this.graph.scope = null;
            this.graph.addNode("input", [], { name, "shape": [...shape], dtype });
        }
        return this.graph.inputs.get(name);
    }
}

/**
 * Cuts a model's graph into `count` sections.
 * - steps:     the model's steps, name -> { fetches, assigns }
 * - sectionOf: the section of each layer, by its name (layersOf() in place.js)
 * Returns { sections, steps, owners }:
 * - sections: per section { graph, variables (names), steps: stage name -> { fetches, assigns } }
 * - steps:    per step { levels, fetches }: `fetches` the names of its results, in order, and
 *             `levels` arrays of stages that run at the same time, { section, name, batch, takes,
 *             gives }: the stage's name, the model inputs it is fed, the names of the values it
 *             takes from other stages, and of those it gives, in the order of its results
 * - owners:   the section of each variable, by its name
 */
export function cutModel(graph, steps, sectionOf, count) {
    const { places, owners } = placeNodes(graph, sectionOf);
    const graphs = Array.from({ "length": count }, (_, section) => new SectionGraph(section, places, [...graph.variables.values()].filter(({ name }) => owners.get(name) === section)));
    const sections = graphs.map(({ "graph": own }) => ({ "graph": own, "variables": [...own.variables.keys()], "steps": {} }));
    const cut = {};
    for (const [name, step] of Object.entries(steps)) {
        const levels = stagesOf(step, places).map((stages, level) => stages.map((stage) => {
            const { "step": own, batch, takes } = graphs[stage.section].add(stage);
            const stageName = `${name}/${level}`;
            sections[stage.section].steps[stageName] = own;
            return { "section": stage.section, "name": stageName, batch, takes, "gives": stage.gives.map(keyOf) };
        }));
        cut[name] = { levels, "fetches": step.fetches.map(keyOf) };
    }
    return { sections, "steps": cut, owners };
}
