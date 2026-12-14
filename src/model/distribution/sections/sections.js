// A model in sections (distribution: "sections", see docs/plans/2026-12-10-distributed-training.md):
// each resource holds a part of its layers, with their weights and the optimizer's state, so that a
// model may be larger than the memory of any of them. plan.js decides which layers go where, and
// cut.js makes the sections' graphs; here their stages run, in order, and the values between them
// travel through the host. One section computes at a time. The surface of Single (model/single.js).

import { checkFeeds } from "../../../core/runtime/step.js";
import { Tensor, VALUES } from "../../../core/tensor/index.js";
import { OutOfMemoryError } from "../../../errors.js";
import { LEARNING_RATE } from "../../build/index.js";
import { batchFeeds, valuesOf } from "../../feeds.js";
import { withRandomStep } from "../../replica.js";
import { runTogether } from "../../together.js";
import { trainInParts } from "./microbatches.js";
import { makeSections } from "./plan.js";
import { runStage } from "./stage.js";
import { SectionVariables } from "./store.js";

// What becomes of a step's values: name -> { last, users, leaves }: the last level that uses it, the
// sections that do, and whether it is one of the step's results.
function usesOf({ levels, fetches }) {
    const uses = new Map();
    levels.forEach((stages, level) => stages.forEach(({ section, takes, gives }) => {
        gives.forEach((value) => uses.set(value, { "last": level, "users": new Set(), "leaves": fetches.includes(value) }));
        takes.forEach((value) => {
            uses.get(value).last = level;
            uses.get(value).users.add(section);
        });
    }));
    return uses;
}

export class Sections {
    #built;
    #resources;
    #compile;
    #options;
    // One replica per section, in the order of the model's layers: the runner's array.
    #replicas;
    // Step name -> { levels, fetches, uses } (cutModel(), usesOf()).
    #steps = {};
    // The layers' names and the memory of each section, for report().
    #parts = [];
    #owners = new Map();
    variables = null;

    /** `replicas` is filled by ready(); `options`: { layers, batch } (distribution/options.js). */
    constructor(built, replicas, resources, compile, options) {
        this.#built = built;
        this.#replicas = replicas;
        this.#resources = resources;
        this.#compile = compile;
        this.#options = options;
    }

    get batchesOn() {
        return null;
    }

    // Divides the model and compiles its sections. Rejects where it does not fit.
    async ready() {
        const { replicas, cut, parts } = await makeSections(this.#built, this.#resources, this.#compile, this.#options);
        this.#replicas.push(...replicas);
        this.#parts = parts;
        this.#owners = cut.owners;
        this.#steps = Object.fromEntries(Object.entries(cut.steps).map(([name, step]) => [name, { ...step, "uses": usesOf(step) }]));
        this.variables = new SectionVariables(this.#replicas, this.#owners);
    }

    weightsChanged() {}

    // Per section: its layers, and the memory it was planned with.
    report() {
        return this.#parts.map(({ layers, memory }) => ({ "layers": [...layers], memory }));
    }

    // The stores of a pass: each section's with the metrics' accumulators it owns.
    storesOf(names) {
        return this.#replicas.map((replica, section) => replica.variables.withOwn(names.filter((name) => this.#owners.get(name) === section)));
    }

    // The plan of a section's stages of the training step (or the prediction), as one.
    plan(index, batch) {
        const { levels } = this.#steps.train ?? this.#steps.gradients ?? this.#steps.predict;
        const plans = levels.flat().filter(({ section }) => section === index).map(({ name }) => this.#replicas[index].plan(name, batch));
        return { "nodes": plans.flatMap((plan) => plan.nodes), "peakMemory": plans.reduce((sum, plan) => sum + plan.peakMemory, 0) };
    }

    // As Single's step(); with microbatches, a training step in parts (microbatches.js).
    async step(name, batch, stores, { step, learningRate }) {
        const feeds = batchFeeds(batch, this.#built);
        const rate = learningRate === null || this.#built.split ? null : new Tensor([learningRate], [], { "dtype": "float64" });
        try {
            if (learningRate !== null && this.#built.split) {
                const run = (stepName, given, at, size, randomStep) => this.#run(stepName, given, at, size, randomStep);
                return await trainInParts(run, this.#built, batch, stores, { "parts": this.#options.microbatches, step, learningRate });
            }
            return valuesOf(await this.#run(name, rate === null ? feeds : { ...feeds, [LEARNING_RATE]: rate }, stores, batch.size, step));
        } catch (error) {
            if (error instanceof OutOfMemoryError && batch.size > this.#options.batch) {
                error.message += ` The model was divided for batches of ${this.#options.batch}, and this one has ${batch.size} samples: create it with "distribution": { "mode": "sections", "batch": ${batch.size} }.`;
            }
            throw error;
        } finally {
            rate?.dispose();
        }
    }

    metrics(stores) {
        return this.#run("metrics", {}, stores);
    }

    // A prediction of the step `name` on tensors on the host, one per model input.
    async predict(name, tensors, step) {
        const feeds = Object.fromEntries(this.#built.inputNames.map((input, index) => [input, tensors[index]]));
        checkFeeds(this.#built.graph, feeds);
        return this.#run(name, feeds, this.#replicas.map((replica) => replica.variables), tensors[0].shape[0], step);
    }

    /**
     * A step of generation ("decode" or "prefill", model/generation/), stage by stage: each layer's
     * states go to the section that holds it, and come back with the results, on the host.
     */
    decode(name, feeds) {
        const [first] = Object.values(feeds).filter((tensor) => tensor.shape.length > 0);
        return this.#run(name, feeds, this.#replicas.map((replica) => replica.variables), first?.shape[0]);
    }

    // Runs a step, stage by stage. Resolves to its results, tensors on the host.
    async #run(name, given, stores, batch, randomStep = 0) {
        const { levels, fetches, uses } = this.#steps[name];
        const { feeds, step } = withRandomStep(this.#built.graph, given, randomStep);
        // Value name -> { section, host, kept }: where it was made, and what runStage() gave.
        const values = new Map();
        const free = (value) => {
            const { host, kept } = values.get(value);
            [host, kept].forEach((each) => each?.dispose());
            values.delete(value);
        };
        const run = async ({ section, "name": stage, "batch": inputs, takes, gives }) => {
            const taken = takes.map((value) => {
                const made = values.get(value);
                return [value, made.section === section ? made.kept : made.host];
            });
            const results = await runStage(this.#replicas[section], stage, {
                "feeds": Object.fromEntries([...inputs.map((input) => [input, feeds[input]]), ...taken]),
                "variables": stores[section],
                batch,
                "stays": gives.map((value) => uses.get(value).users.has(section)),
                "leaves": gives.map((value) => uses.get(value).leaves || [...uses.get(value).users].some((user) => user !== section))
            }, randomStep);
            gives.forEach((value, index) => values.set(value, { section, ...results[index] }));
        };
        try {
            for (const [level, stages] of levels.entries()) {
                await runTogether(stages, ({ section }) => this.#replicas[section], run);
                [...values.keys()].filter((value) => uses.get(value).last <= level && !uses.get(value).leaves).forEach(free);
            }
            return fetches.map((value) => {
                const { host } = values.get(value);
                return new Tensor(host[VALUES].slice(), [...host.shape], { "dtype": host.dtype });
            });
        } finally {
            [...values.keys()].forEach(free);
            step?.dispose();
        }
    }
}
