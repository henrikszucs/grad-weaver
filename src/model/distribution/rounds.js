// Rounds (distribution { mode: "replicas", syncEvery }, step 8 of the distribution plan): every
// replica trains whole batches alone, with an optimizer state of its own, and after each round the
// replicas' weights (what evaluation and prediction read: batch normalization's statistics too) are
// averaged, weighted by the samples each trained on in it, and given to all. A round is `syncEvery`
// batches per replica; "auto" makes it as long as it must be for the exchange of the weights to
// take at most 15% of it, and at most a tenth of an epoch. A batch goes to the replica expected to
// have it done first (round-jobs.js), so a faster one trains on more of them; on another instance,
// it names the samples kept there (remote/rows.js). Evaluations and predictions are jobs, as in
// balanced.js. It is not the same training as one machine's, so it is off by default (syncEvery 1).

import { PLACE, Tensor } from "../../core/tensor/index.js";
import { averageVariables } from "../averages.js";
import { addedUp, namedSamples } from "../batch-shares.js";
import { BATCH_WEIGHT, LEARNING_RATE } from "../build/index.js";
import { replicatedVariables } from "../build/split.js";
import { batchFeeds, valuesOf } from "../feeds.js";
import { ownRuns } from "../phase-cycle.js";
import { trainPhases } from "../phase-steps.js";
import { copiesOf, giveTo, groupsOf, meanOfValues } from "../values.js";
import { requireCounted } from "./balanced.js";
import { RoundJobs } from "./round-jobs.js";
import { Router } from "./router.js";

// The part of a round the exchange of the weights may take with "auto", and the most of an epoch
// a round may be; before an epoch was counted, at most this many batches per replica.
const EXCHANGE = 0.15;
const EPOCH_PART = 0.1;
const FIRST_LIMIT = 16;

export class Rounds {
    #built;
    #replicas;
    #router;
    #training;
    #syncEvery;
    // The variables averaged, and their bytes (float32 each), for "auto".
    #weights;
    #bytes;
    // This round: batches started, samples each replica trained on, the jobs that run; a round
    // being closed; whether the others need the primary's weights first.
    #started = 0;
    #samples = new Map();
    #running = new Set();
    #syncing = null;
    #stale = true;
    // A pass's stores -> the replicas that counted metrics in them; the batches of the last epoch,
    // and of this one so far.
    #counted = new WeakMap();
    #epochBatches = null;
    #batches = 0;

    constructor(built, replicas, syncEvery) {
        this.#built = built;
        this.#replicas = replicas;
        this.#router = new Router(replicas);
        this.#training = new RoundJobs(replicas);
        this.#syncEvery = syncEvery;
        // With the weights' running averages (an optimizer's `ema`), which are read in their place.
        this.#weights = [...replicatedVariables([built.evaluate, { "assigns": [], ...built.predict }].filter((step) => step?.fetches), built.metricVariables), ...averageVariables(built)];
        this.#bytes = this.#weights.reduce((sum, name) => sum + 4 * built.graph.getVariable(name).shape.reduce((product, size) => product * size, 1), 0);
    }

    // A pass's batches are split on the host; training and evaluation give whole batches to replicas.
    get batchesOn() {
        return null;
    }

    get goesOn() {
        return true;
    }

    // Every replica holds its optimizer's state, the weights' averages too (model/averages.js).
    get holdsAll() {
        return true;
    }

    get jobs() {
        return this.#replicas.length + 1;
    }

    get trainingJobs() {
        return this.#training.width;
    }

    report() {
        return this.#replicas.map((replica) => ({ ...this.#training.report(replica), "syncEvery": this.#length() / Math.max(this.#live().length, 1) }));
    }

    weightsChanged() {
        this.#stale = true;
    }

    dropped() {}

    /** A training step on a whole batch, on the replica that is free; an evaluation's batch is a job. */
    async step(name, batch, stores, { step, learningRate }) {
        if (learningRate === null) {
            await this.#fresh();
            return this.#job(name, batch, stores, 0);
        }
        await this.#turn();
        const job = this.#job(name, batch, stores, step, learningRate);
        const tracked = job.catch(() => {}).finally(() => this.#running.delete(tracked));
        this.#running.add(tracked);
        return job;
    }

    #job(name, batch, stores, step, learningRate = null) {
        const task = async (replica) => {
            const made = [];
            const feeds = batchFeeds(batch, this.#built);
            const feed = (input, value) => made.push(feeds[input] = new Tensor([value], [], { "dtype": "float64" }));
            // Of a model with phases, every phase's step in turn (phase-steps.js), a rate each.
            const phased = learningRate !== null && this.#built.phases;
            if (learningRate !== null && !phased) {
                feed(LEARNING_RATE, learningRate);
                if (this.#built.graph.inputs.has(BATCH_WEIGHT)) {
                    feed(BATCH_WEIGHT, batch.size);
                }
            }
            // On another instance, the samples kept there are named, not sent.
            const samples = replica.rows === undefined ? undefined : namedSamples(batch, this.#built);
            const variables = stores[this.#replicas.indexOf(replica)];
            try {
                const sums = phased
                    ? await trainPhases(this.#built, learningRate, feeds, (phase, fed) => replica.run(phase, { "feeds": fed, variables, samples }, step), { "runs": ownRuns(this.#built, replica) })
                    : valuesOf(await replica.run(name, { feeds, variables, samples }, step));
                this.#counted.set(stores, (this.#counted.get(stores) ?? new Set()).add(replica));
                if (learningRate !== null) {
                    this.#samples.set(replica, (this.#samples.get(replica) ?? 0) + batch.size);
                }
                return sums;
            } finally {
                made.forEach((tensor) => tensor.dispose());
            }
        };
        return learningRate === null ? this.#router.run(name, batch.size, task) : this.#training.run(task);
    }

    // Waits until every replica holds the primary's weights where they changed outside a step (at
    // the start, a loaded model's; after setWeights()): an evaluation or a prediction reads them too.
    async #fresh() {
        while (this.#syncing !== null) {
            await this.#syncing;
        }
        if (this.#stale) {
            this.#stale = false;
            this.#syncing = this.#spread().finally(() => {
                this.#syncing = null;
            });
            await this.#syncing;
        }
    }

    // Waits until a batch may start in this round: where the round is full, after it is closed.
    async #turn() {
        await this.#fresh();
        while (this.#syncing !== null) {
            await this.#syncing;
        }
        if (this.#started >= this.#length()) {
            this.#syncing = this.#close().finally(() => {
                this.#syncing = null;
            });
            await this.#syncing;
            return this.#turn();
        }
        this.#started++;
        this.#batches++;
    }

    // Batches in a round, for every replica together.
    #length() {
        const live = Math.max(this.#live().length, 1);
        if (this.#syncEvery !== "auto") {
            return this.#syncEvery * live;
        }
        const exchange = Math.max(0, ...this.#live().map((replica) => {
            const link = replica.device?.link;
            return link ? 2 * (this.#bytes / link.bytesPerSecond + 2 * link.latency) : 0;
        }));
        const most = this.#epochBatches === null ? FIRST_LIMIT : Math.max(1, Math.floor(EPOCH_PART * this.#epochBatches / live));
        const seconds = this.#training.seconds;
        const needed = seconds === null ? 1 : Math.ceil(exchange / (EXCHANGE * seconds));
        return Math.min(Math.max(needed, 1), most) * live;
    }

    #live() {
        return this.#replicas.filter((replica) => replica.device.alive !== false);
    }

    // Closes a round: once its batches have run, the weights averaged by the samples trained on.
    async #close() {
        await Promise.all([...this.#running]);
        const trained = this.#live().filter((replica) => (this.#samples.get(replica) ?? 0) > 0);
        const sizes = trained.map((replica) => this.#samples.get(replica));
        this.#samples.clear();
        this.#started = 0;
        if (trained.length === 0) {
            return;
        }
        for (const names of groupsOf(this.#built.graph, this.#weights)) {
            const copies = await Promise.all(trained.map((replica) => copiesOf(replica.variables, names)));
            const means = names.map((_, index) => meanOfValues(copies.map((values) => values[index]), sizes));
            this.#live().forEach((replica) => giveTo(replica.variables, names, means));
        }
    }

    // Gives every replica the primary's weights (at the start, and after setWeights()).
    async #spread() {
        const [primary, ...others] = this.#live();
        for (const names of others.length === 0 ? [] : groupsOf(this.#built.graph, this.#weights)) {
            const values = await copiesOf(primary.variables, names);
            others.forEach((replica) => giveTo(replica.variables, names, values));
        }
    }

    // After a pass of training: its last round is closed, so that every replica holds the same weights.
    async afterPass(training) {
        if (training) {
            await this.#close();
            this.#epochBatches = this.#batches;
            this.#batches = 0;
        }
    }

    /** The current value of every metric: the replicas' accumulators added up, computed on the primary. */
    async metrics(stores) {
        const [[primary], names] = [this.#replicas, this.#built.metricVariables];
        requireCounted(this.#counted.get(stores));
        const merged = primary.variables.withOwn(names);
        try {
            const counted = stores.filter((_, index) => this.#replicas[index].device.alive !== false);
            const copies = await Promise.all(counted.map((store) => copiesOf(store, names)));
            names.forEach((name, index) => merged.set(name, addedUp(copies.map((values) => values[index]))));
            return await primary.run("metrics", { "variables": merged });
        } finally {
            merged.dispose();
        }
    }

    /** A prediction on the replica that is free; on the primary where an input is on a GPU. */
    async predict(name, inputs, predict) {
        if (!inputs.every((tensor) => !(tensor instanceof Tensor) || tensor.disposed || tensor[PLACE] === null)) {
            return predict(this.#replicas[0]);
        }
        await this.#fresh();
        return this.#router.run(name, inputs.find((tensor) => tensor !== null)?.shape?.[0] ?? 1, predict);
    }
}
