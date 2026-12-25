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
import { trainPhases } from "../../phase-steps.js";
import { withRandomStep } from "../../replica.js";
import { runTogether } from "../../together.js";
import { evaluateInParts, predictInParts, trainInParts } from "./microbatches.js";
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
    // The parts a batch is cut into (microbatches.js): the option's, or the one chosen for "auto".
    #microbatches = 1;
    // The steps whose sums of gradients a batch in parts that failed left (microbatches.js).
    #stale = new Set();
    #owners = new Map();
    // Generation's states kept on their sections: the generator's stand-in tensor -> { section,
    // kept }, and the latest of each state input.
    #kept = new WeakMap();
    #current = new Map();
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
        const { replicas, cut, parts, sections } = await makeSections(this.#built, this.#resources, this.#compile, this.#options);
        this.#replicas.push(...replicas);
        this.#parts = sections;
        this.#microbatches = parts;
        this.#owners = cut.owners;
        this.#steps = Object.fromEntries(Object.entries(cut.steps).map(([name, step]) => [name, { ...step, "uses": usesOf(step) }]));
        this.variables = new SectionVariables(this.#replicas, this.#owners);
    }

    weightsChanged() {}

    // Per section: its layers, the memory it was planned with, and the parts a batch is cut into.
    report() {
        return this.#parts.map(({ layers, memory }) => ({ "layers": [...layers], memory, "microbatches": this.#microbatches }));
    }

    // The section that owns a variable; and each holds the optimizer's state of its own weights.
    ownerOf(name) {
        return this.#owners.get(name);
    }

    get holdsAll() {
        return true;
    }

    // The plan of a section's stages of the training step (or the prediction), as one.
    plan(index, batch) {
        const { levels } = this.#steps.train ?? this.#steps["train:0"] ?? this.#steps.gradients ?? this.#steps["gradients:0"] ?? this.#steps.predict;
        const plans = levels.flat().filter(({ section }) => section === index).map(({ name }) => this.#replicas[index].plan(name, batch));
        return { "nodes": plans.flatMap((plan) => plan.nodes), "peakMemory": plans.reduce((sum, plan) => sum + plan.peakMemory, 0) };
    }

    // As Single's step(); with microbatches, a training step in parts (microbatches.js).
    async step(name, batch, stores, { step, learningRate, runs = null }) {
        const feeds = batchFeeds(batch, this.#built);
        const rate = learningRate === null || this.#built.split || this.#built.phases ? null : new Tensor([learningRate], [], { "dtype": "float64" });
        try {
            const run = (stepName, given, at, size, randomStep) => this.#run(stepName, given, at, size, randomStep);
            // In parts: the split step's stages, of a model with phases each phase's in turn.
            if (learningRate !== null && (this.#built.split || this.#built.phases?.[0].split)) {
                return await trainInParts(run, this.#built, batch, stores, { "parts": this.#microbatches, step, learningRate, runs, "stale": this.#stale });
            }
            // Of a model with phases (build/phases.js): each phase's step in turn, a rate each.
            if (learningRate !== null && this.#built.phases) {
                return await trainPhases(this.#built, learningRate, feeds, (phase, fed) => this.#run(phase, fed, stores, batch.size, step), { "inTurn": true, runs });
            }
            if (learningRate === null && this.#microbatches > 1 && batch.size > 1) {
                return await evaluateInParts(run, name, this.#built, batch, stores, this.#microbatches);
            }
            return valuesOf(await this.#run(name, rate === null ? feeds : { ...feeds, [LEARNING_RATE]: rate }, stores, batch.size, step));
        } catch (error) {
            // By name too: an error of another instance is made again as a plain Error of its name.
            if ((error instanceof OutOfMemoryError || error?.name === "OutOfMemoryError") && batch.size > this.#options.batch) {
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

    // A prediction of the step `name` on `feeds`: tensors on the host by model input, of those
    // given (predict-inputs.js). With microbatches, in parts (microbatches.js).
    async predict(name, feeds, step, stores = this.#replicas.map((replica) => replica.variables)) {
        const names = Object.keys(feeds);
        const tensors = Object.values(feeds);
        const feedsOf = (given) => Object.fromEntries(names.map((input, index) => [input, given[index]]));
        checkFeeds(this.#built.graph, feeds);
        if (this.#microbatches > 1 && tensors[0].shape[0] > 1) {
            return predictInParts((stepName, fed, size, randomStep) => this.#run(stepName, fed, stores, size, randomStep), name, tensors, feedsOf, this.#microbatches, step);
        }
        return this.#run(name, feeds, stores, tensors[0].shape[0], step);
    }

    /**
     * A step of generation ("decode" or "prefill", model/generation/), stage by stage. The states
     * each layer leaves stay on the section that holds it: the generator is given an empty tensor
     * for each, which, fed back, stands for it there; a state is freed once a step has taken it, or
     * once another replaces it untaken. The model outputs come to the host.
     */
    async decode(name, feeds, stores = null) {
        const { decoding } = this.#built;
        const [first] = Object.values(feeds).filter((tensor) => tensor.shape.length > 0);
        const held = new Map(decoding.states.map(({ input }) => [input, this.#kept.get(feeds[input])]).filter(([, state]) => state !== undefined));
        const count = decoding.outputs.length;
        const keep = new Set(this.#steps[name].fetches.slice(count));
        let results;
        try {
            results = await this.#run(name, feeds, stores ?? this.#replicas.map((replica) => replica.variables), first?.shape[0], 0, { keep, held });
        } finally {
            held.forEach((state) => this.#forget(state));
        }
        return results.map((result, index) => {
            if (index < count) {
                return result;
            }
            const { input } = decoding.states[index - count];
            const standIn = new Tensor(new Float32Array(0), [0]);
            this.#forget(this.#current.get(input));
            this.#current.set(input, result);
            this.#kept.set(standIn, result);
            return standIn;
        });
    }

    // Frees a state kept on its section (decode()), once.
    #forget(state) {
        if (state !== undefined && !state.freed) {
            state.freed = true;
            state.kept.dispose();
        }
    }

    /**
     * Runs a step, stage by stage. Resolves to its results, tensors on the host; with `keep` (names
     * of results), those stay where they were made, as { section, kept }; `held` (input name ->
     * such a result) feeds what stayed.
     */
    async #run(name, given, stores, batch, randomStep = 0, { keep = new Set(), held = new Map() } = {}) {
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
            const fed = (input) => {
                const state = held.get(input);
                if (state !== undefined && state.section !== section) {
                    throw new Error(`A state of input "${input}" is on section ${state.section}, not on section ${section}, which takes it.`);
                }
                return state?.kept ?? feeds[input];
            };
            const results = await runStage(this.#replicas[section], stage, {
                "feeds": Object.fromEntries([...inputs.map((input) => [input, fed(input)]), ...taken]),
                "variables": stores[section],
                batch,
                "stays": gives.map((value) => uses.get(value).users.has(section) || keep.has(value)),
                "leaves": gives.map((value) => (uses.get(value).leaves && !keep.has(value)) || [...uses.get(value).users].some((user) => user !== section))
            }, randomStep);
            gives.forEach((value, index) => values.set(value, { section, ...results[index] }));
        };
        try {
            for (const [level, stages] of levels.entries()) {
                await runTogether(stages, ({ section }) => this.#replicas[section], run);
                [...values.keys()].filter((value) => uses.get(value).last <= level && !uses.get(value).leaves).forEach(free);
            }
            return fetches.map((value) => {
                const { host, section, kept } = values.get(value);
                if (keep.has(value)) {
                    // What stays is the caller's now: not freed with the step's other values (on a
                    // CPU, what stays and what came to the host are one tensor).
                    if (host !== kept) {
                        host?.dispose();
                    }
                    values.delete(value);
                    return { section, kept };
                }
                return new Tensor(host[VALUES].slice(), [...host.shape], { "dtype": host.dtype });
            });
        } finally {
            [...values.keys()].forEach(free);
            step?.dispose();
        }
    }
}
