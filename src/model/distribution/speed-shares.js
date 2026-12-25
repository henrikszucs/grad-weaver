// Shares of a batch by measured speed (distribution: "replicas"), for model/parallel.js: how the
// next step divides its batch, and what the steps so far taught. The first steps measure: each
// replica computes its share alone, since a step on the host holds the thread, and the answer of a
// GPU or another instance that came meanwhile would look late; with two sizes of share each, which
// tells what a share costs however small it is from what each sample adds. Then the best division
// (balance()) is tried against the primary alone, whole steps with all they exchange, and the
// faster one stays. Now and then a step measures again, and the shares move if that gains enough;
// where the primary alone was faster, which a busy moment can feign, the division is tried again.
// Each other replica is weighed as the primary too: alone, without the exchange of gradients and
// weights that its share costs now (`exchange`); where that would be the fastest by GAIN, `move`
// names it (distribution/balanced.js moves the primary there).
// In groups (where what a step computes depends on how its batch is divided: balanced.js), a batch
// is cut as equal shares cut it, a group per replica, and each replica gets whole groups, which it
// computes one after another (equalGroups()): the division changes where a group is computed, never
// what. Then one size is measured, a group's, whose cost holds its fixed part; and the primary
// does not move, since the gradients of a primary with several groups leave its device too.

import { balance, costFrom, equalGroups, PARTS, sharesOf, stepTime } from "./shares.js";

// Each division is used for this many steps while it is measured; the first of them prepares the
// compiled steps for its sizes, and does not count.
const RUNS = 3;
// The steps between two measurements, and the part of a step's time that new shares must gain.
const STEPS_BETWEEN = 200;
const GAIN = 0.1;

export class SpeedShares {
    #blocks;
    // Whether a batch is in groups, a replica computing whole ones.
    #groups;
    // Parts of a batch per replica (#all() in all once they are chosen).
    #parts;
    // What is left of measuring: [{ parts(), alone, done(seconds) }], each for RUNS steps; `alone`
    // where the replicas compute one after another.
    #trials;
    #run = 0;
    // The batch size that is measured: the first one. Others (an epoch's last batch) do not count.
    #size = null;
    // Per replica its measurements [{ size, seconds }] of this trial, and of all.
    #current;
    #measured;
    #costs = null;
    // The best whole step of this trial.
    #best = Infinity;
    #since = 0;
    // The steps until the next measurement: twice as many after each trial the primary won alone.
    #between = STEPS_BETWEEN;
    #exchange;
    // The replica that would be the fastest primary, or null.
    #move = null;

    /**
     * `blocks`: per replica, whether its steps hold the host's thread (blocks() in together.js).
     * `exchange(index)`: the seconds a step of that replica spends exchanging gradients and
     * weights with the primary (0 for one of this process). `groups`: a batch in groups.
     */
    constructor(blocks, exchange = () => 0, groups = false) {
        this.#blocks = blocks;
        this.#exchange = exchange;
        this.#groups = groups;
        this.#measured = blocks.map(() => []);
        this.#current = blocks.map(() => Infinity);
        this.#parts = blocks.map(() => 1);
        const equal = { "alone": true, "parts": () => this.#blocks.map(() => 1), "done": () => {} };
        this.#trials = groups ? [{ ...equal, "done": () => this.#choose() }] : [equal, { "alone": true, "parts": () => this.#uneven(), "done": () => this.#choose() }];
    }

    // The parts of a batch in all: PARTS, or a group per replica.
    #all() {
        return this.#groups ? this.#blocks.length : PARTS;
    }

    // Goes on with the replicas `live` (indices), the others lost.
    keep(live) {
        const pick = (values) => live.map((index) => values[index]);
        this.#blocks = pick(this.#blocks);
        this.#measured = pick(this.#measured);
        this.#current = pick(this.#current);
        this.#parts = pick(this.#parts);
        this.#costs = this.#costs === null ? null : pick(this.#costs);
        // The replica to move samples from, by its new place, or none where it is lost.
        this.#move = this.#move === null || !live.includes(this.#move) ? null : live.indexOf(this.#move);
        if (this.#trials.length === 0) {
            this.#parts = balance(this.#costs, this.#size, this.#all());
        } else if (this.#parts.every((parts) => parts === 0)) {
            this.#parts = this.#parts.map(() => 1);
        }
    }

    /** How a step on a batch of `size` runs: { sizes, alone }: the samples of each replica's share,
     * and whether the replicas compute one after another, to be measured; in groups also `groups`,
     * [{ replica, size }] in the batch's order (equalGroups()). */
    next(size) {
        this.#size ??= size;
        const trial = size === this.#size ? this.#trials[0] : undefined;
        if (trial !== undefined) {
            this.#parts = trial.parts();
        }
        const again = trial === undefined && size === this.#size && this.#since >= this.#between;
        return { ...(this.#groups ? equalGroups(size, this.#parts) : { "sizes": sharesOf(size, this.#parts) }), "alone": trial?.alone ?? again };
    }

    /** What a step of next() took: `shares` per replica the seconds of its share (where it ran
     * alone and had one), and `seconds` the whole step. */
    record(size, sizes, shares, seconds) {
        if (size !== this.#size) {
            return;
        }
        if (this.#trials.length === 0) {
            this.#watch(sizes, shares);
            return;
        }
        this.#run++;
        if (this.#run > 1) {
            this.#best = Math.min(this.#best, seconds);
            shares.forEach((each, index) => {
                this.#current[index] = Math.min(this.#current[index], each ?? Infinity);
            });
        }
        if (this.#run === RUNS) {
            const [trial] = this.#trials.splice(0, 1);
            this.#current.forEach((each, index) => {
                if (trial.alone && each < Infinity) {
                    this.#measured[index].push({ "size": sizes[index], "seconds": each });
                }
            });
            const best = this.#best;
            this.#run = 0;
            this.#best = Infinity;
            this.#current = this.#blocks.map(() => Infinity);
            trial.done(best);
        }
    }

    /** The replica the primary would be fastest on, by GAIN, or null. */
    get move() {
        return this.#move;
    }

    /** Whether a batch is in groups (next() gives `groups`). */
    get grouped() {
        return this.#groups;
    }

    /** For model.distribution(): { shares, costs, measuring }: each replica's part of a batch, and
     * what a share costs there, { fixed, each } in seconds, or null before it is known. */
    report() {
        const total = this.#parts.reduce((sum, parts) => sum + parts, 0);
        return { "shares": this.#parts.map((parts) => parts / total), "costs": this.#costs?.map(({ fixed, each }) => ({ fixed, each })) ?? null, "measuring": this.#trials.length > 0 };
    }

    // The second division that is measured: other sizes than equal ones, the larger for the faster
    // half of the replicas.
    #uneven() {
        const rate = (index) => this.#measured[index].at(-1)?.seconds / this.#measured[index].at(-1)?.size;
        const order = this.#blocks.map((_, index) => index).sort((a, b) => (rate(a) || 0) - (rate(b) || 0));
        return this.#blocks.map((_, index) => (order.indexOf(index) < this.#blocks.length / 2 ? 3 : 1));
    }

    // Everything is measured: the best division, tried against the primary alone.
    #choose() {
        this.#costs = this.#measured.map((measurements, index) => ({ ...(measurements.length > 0 ? costFrom(measurements) : { "fixed": Infinity, "each": Infinity }), "blocks": this.#blocks[index] }));
        this.#parts = balance(this.#costs, this.#size, this.#all());
        this.#weighMove();
        this.#try(this.#parts);
    }

    // Whether another replica alone, as the primary, would beat both the best division (with the
    // weights it then sends out) and the primary alone: `move` names the fastest such one. Never in
    // groups.
    #weighMove() {
        if (this.#groups) {
            return;
        }
        const size = this.#size;
        const alone = (index) => this.#costs[index].fixed + this.#costs[index].each * size;
        const parts = balance(this.#costs, size);
        const sizes = sharesOf(size, parts);
        const sending = Math.max(0, ...sizes.map((count, index) => (index > 0 && count > 0 ? this.#exchange(index) : 0)));
        const now = Math.min(alone(0), stepTime(this.#costs, sizes) + sending);
        let best = null;
        for (let index = 1; index < this.#costs.length; index++) {
            const there = alone(index) - this.#exchange(index);
            if (there < (1 - GAIN) * now && (best === null || there < best.there)) {
                best = { index, there };
            }
        }
        this.#move = best?.index ?? null;
    }

    // Tries a division against the primary alone, unless it is that.
    #try(chosen) {
        if (chosen[0] === this.#all()) {
            return;
        }
        const primary = this.#blocks.map((_, index) => (index === 0 ? this.#all() : 0));
        let together;
        const fit = (parts) => (parts.length === this.#blocks.length ? parts : this.#parts);
        this.#trials = [
            { "alone": false, "parts": () => fit(chosen), "done": (seconds) => {
                together = seconds;
            } },
            { "alone": false, "parts": () => fit(primary), "done": (seconds) => {
                this.#parts = together < seconds ? fit(chosen) : fit(primary);
                this.#between = together < seconds ? STEPS_BETWEEN : 2 * this.#between;
            } }
        ];
    }

    // A step after the shares were chosen: every #between of them one is measured, what a
    // share costs is corrected by it, and the shares move where that gains enough.
    #watch(sizes, shares) {
        this.#since++;
        if (shares.every((each) => each === null)) {
            return;
        }
        this.#since = 0;
        shares.forEach((each, index) => {
            if (each !== null) {
                const cost = this.#costs[index];
                const factor = each / (cost.fixed + cost.each * sizes[index]);
                this.#costs[index] = { ...cost, "fixed": cost.fixed * factor, "each": cost.each * factor };
            }
        });
        const better = balance(this.#costs, this.#size, this.#all());
        this.#weighMove();
        // The primary alone was the faster whole step: only a trial shows otherwise.
        if (sizes[0] === this.#size) {
            this.#try(better);
            return;
        }
        if (stepTime(this.#costs, sharesOf(this.#size, better)) < (1 - GAIN) * stepTime(this.#costs, sizes)) {
            this.#parts = better;
        }
    }
}
