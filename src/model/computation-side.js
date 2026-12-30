// What a Computation that names a model reads of it (ops/eager/models.js, predict.js;
// docs/plans/done/2026-12-30-models-in-computations.md): the nodes of its prediction pass, for a choice
// of weights; where its weights are, the primary's resource; its turn in the model's call queue,
// as predict() takes one, or as fit() does for a run that writes; the store its weights are read
// from (or the view of their averages); the training step count that a pass drawing random
// numbers is fed, as predict() feeds it; and what training it takes (computation-training.js).

import { getResource } from "../backend/resources.js";
import { RANDOM_STEP } from "./build/index.js";
import { weightsOf } from "./checks.js";
import { fallbackResource } from "./compile.js";
import { neededNodes } from "../core/runtime/step.js";
import { trainingSide } from "./computation-training.js";

const INPUT = "input:";
// Per model, a number that orders the models whose call queues one run takes (models.js inTurns()).
const orders = new WeakMap();
let ordered = 0;
// Per prediction step ({ fetches }): its pass (passOf()).
const passes = new WeakMap();

/**
 * The side of `model` ({ built, runner, queue, compile }: its parts) that a Computation reads.
 * Throws where the model was disposed.
 */
export function computationSide(model, { built, runner, queue, compile }) {
    if (queue.disposed) {
        throw new TypeError("A Computation cannot name a model that was disposed.");
    }
    if (!orders.has(model)) {
        orders.set(model, ++ordered);
    }
    return Object.freeze({
        model,
        "order": orders.get(model),
        get disposed() {
            return queue.disposed;
        },
        "pass": (weights) => passOf(built, weights),
        "resource": () => resourceOf(runner),
        // The resource of its compile.fallback, or null for "error".
        "fallback": () => fallbackResource(compile.fallback),
        // Runs `task` in the model's call queue, as predict() runs; one that `writes` alone, as fit() runs.
        "turn": (task, writes = false) => queue.enqueue(task, { "beside": !writes && runner.beside }),
        "storeOf": (weights) => storeOf(runner, weights),
        "randomStep": () => runner.counters.step,
        "onDisposed": (listener) => queue.onDisposed(listener),
        ...trainingSide(built, runner)
    });
}

/**
 * The prediction pass for options.weights `weights` (as predict()'s, checked): { graph, nodes,
 * inputs, fetches, random }: the model's graph; the nodes the pass needs but its inputs, in the
 * graph's order; per model input { name, input (its node's value), needed (whether the pass reads
 * it) }; the values that predict() gives, per output; and the input RANDOM_STEP's value where the
 * pass draws random numbers, else null.
 */
function passOf(built, weights) {
    const chosen = weightsOf({ weights }, "ops.predict()");
    if (chosen === "average" && built.averages === null) {
        throw new TypeError("ops.predict(): this model keeps no averages of its weights, which { \"weights\": \"average\" } reads. Give its optimizer \"ema\", e.g. { \"decay\": 0.999 }.");
    }
    const step = chosen === "master" && built.master ? built.master.predict : built.predict;
    if (!passes.has(step)) {
        const needed = neededNodes(step.fetches, []);
        const inputs = built.inputNames.map((name) => {
            const input = built.graph.inputs.get(name);
            return { "name": name.slice(INPUT.length), input, "needed": needed.has(input.node) };
        });
        const others = [...needed].filter((node) => node.op === "input" && !built.inputNames.includes(node.attrs.name));
        const unknown = others.find((node) => node.attrs.name !== RANDOM_STEP);
        if (unknown !== undefined) {
            throw new Error(`The prediction pass of this model reads the graph input "${unknown.attrs.name}", which ops.predict() does not feed.`);
        }
        const nodes = [...needed].filter((node) => node.op !== "input").sort((a, b) => a.id - b.id);
        passes.set(step, { "graph": built.graph, nodes, inputs, "fetches": step.fetches, "random": others.length > 0 ? others[0].outputs[0] : null });
    }
    return passes.get(step);
}

// The resource that the model's weights are read on: its primary. Throws in sections, and where
// the primary is another instance's.
function resourceOf(runner) {
    if (runner.inSections) {
        throw new TypeError("ops.predict() runs a model on one resource, but this model is in sections (distribution \"sections\"), its weights on several.");
    }
    const [primary] = runner.resources;
    if (getResource(primary).backend === "remote") {
        throw new TypeError(`ops.predict() runs a model where its weights are, but this model's primary resource, "${primary}", is another instance's ("remote").`);
    }
    return primary;
}

/**
 * Resolves to { store, dispose() }: the store that a pass reads for `weights`: the model's (its
 * primary's), or with "average" a view of it with each weight's average, where its optimizer has
 * updated at least once (as predict() reads them).
 */
async function storeOf(runner, weights) {
    if (weights === "average") {
        const names = await runner.averagedFor("average", "ops.predict()");
        if (names !== null) {
            const read = await runner.averagedStores(names);
            return { "store": read.stores[0], "dispose": read.dispose };
        }
    }
    return { "store": runner.variables, "dispose": () => {} };
}
