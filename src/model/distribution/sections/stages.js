// The stages of a step that is cut into sections: which of its nodes run together. A node's level
// counts how often the values it needs have changed sections; the nodes of one section and level
// are a stage, a step of its own there. Stages run in the order of their levels, those of one
// level at the same time. Of a training step on a chain of layers this makes the forward pass
// through the sections, then, from the last one back, each section's backward pass with its
// update, without a rule for any of them.

import { neededNodes } from "../../../core/runtime/step.js";
import { ANYWHERE } from "./place.js";

// Each node's consumers in the step: id -> nodes.
function consumersOf(nodes) {
    const consumers = new Map(nodes.map((node) => [node.id, []]));
    nodes.forEach((node) => node.inputs.forEach((input) => consumers.get(input.node.id).push(node)));
    return consumers;
}

/**
 * The levels of a step's nodes: id -> level, for every node but those that are calculated where
 * they are used (reads of a section's own variables, what is placed ANYWHERE).
 * - nodes:   the nodes the step needs, in the graph's order
 * - fetched: the ids of the nodes whose values the step gives
 */
function levelsOf(nodes, places, fetched) {
    const levels = new Map();
    const levelOf = (node) => (node.op === "read" ? 0 : levels.get(node.id));
    for (const node of nodes) {
        if (places[node.id] !== ANYWHERE && node.op !== "read") {
            const needed = node.inputs.map(({ "node": source }) => {
                if (places[source.id] === ANYWHERE) {
                    return 0;
                }
                return levelOf(source) + (places[source.id] === places[node.id] ? 0 : 1);
            });
            levels.set(node.id, Math.max(0, ...needed));
        }
    }
    // A node whose results are used only in a later stage of its own section runs there: an
    // optimizer's work on its state needs nothing of the stages before, and would otherwise run
    // in the first one, its results kept until the last.
    const consumers = consumersOf(nodes);
    for (const node of [...nodes].reverse()) {
        const users = consumers.get(node.id);
        if (levels.has(node.id) && node.op !== "assign" && !fetched.has(node.id) && users.length > 0 && users.every((user) => places[user.id] === places[node.id])) {
            levels.set(node.id, Math.min(...users.map((user) => levels.get(user.id))));
        }
    }
    // A variable changes when the stage that assigns it ends, so that stage must be the last one
    // that reads it: every node of a step sees the values from before the step.
    const lastRead = new Map();
    for (const node of nodes) {
        if (node.op === "read") {
            const used = consumers.get(node.id).filter((user) => places[user.id] === places[node.id]).map((user) => levels.get(user.id));
            const { variable } = node.attrs;
            lastRead.set(variable, Math.max(lastRead.get(variable) ?? 0, ...used));
        }
    }
    for (const node of nodes) {
        if (node.op === "assign") {
            levels.set(node.id, Math.max(levels.get(node.id), lastRead.get(node.attrs.variable) ?? 0));
        }
    }
    return levels;
}

/**
 * The stages of a step ({ fetches, assigns }) in the order they run: an array per level of
 * { section, nodes, gives }, where `nodes` are those it calculates, in order (what they need of
 * reads and of nodes placed ANYWHERE comes with them), and `gives` the values that other stages
 * or the step's results need of it.
 */
export function stagesOf({ fetches, assigns = [] }, places) {
    const nodes = [...neededNodes(fetches, assigns)].sort((a, b) => a.id - b.id);
    const levels = levelsOf(nodes, places, new Set(fetches.map((value) => value.node.id)));
    const stages = new Map();
    const stageAt = (level, section) => {
        const key = `${level}/${section}`;
        if (!stages.has(key)) {
            stages.set(key, { level, section, "nodes": [], "gives": new Set() });
        }
        return stages.get(key);
    };
    // The stage that gives a value: its node's; a variable's value is given by the first stage of
    // its section; what is placed ANYWHERE (a model output that is an input) by the first of all.
    const giverOf = ({ node }) => stageAt(levels.get(node.id) ?? 0, places[node.id] === ANYWHERE ? 0 : places[node.id]);
    for (const node of nodes) {
        if (!levels.has(node.id)) {
            continue;
        }
        const stage = stageAt(levels.get(node.id), places[node.id]);
        stage.nodes.push(node);
        for (const input of node.inputs) {
            const { "node": source } = input;
            const here = places[source.id] === ANYWHERE || (source.op === "read" && places[source.id] === places[node.id]);
            if (!here && giverOf(input) !== stage) {
                giverOf(input).gives.add(input);
            }
        }
    }
    fetches.forEach((value) => giverOf(value).gives.add(value));
    const ordered = [];
    for (const { level, section, "nodes": own, gives } of [...stages.values()].sort((a, b) => a.level - b.level || a.section - b.section)) {
        (ordered[level] ??= []).push({ section, "nodes": own, "gives": [...gives] });
    }
    return ordered.filter(Boolean);
}
