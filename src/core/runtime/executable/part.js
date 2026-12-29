// A part of an executable's step, compiled for its device: a program placed, fused and planned,
// with its prepared plans per batch size (prepared-plans.js), and a run of a plan on the host or
// the device. An executable has one part, or two where it keeps work on its weights between runs
// (kept-work.js): the kept part, and the rest.

import { hasBatch } from "../../graph/batch.js";
import { buildDevicePlan } from "./device-plan.js";
import { runDevicePlan } from "./device-run.js";
import { buildHostPlan } from "./host-plan.js";
import { runHostPlan } from "./host-run.js";
import { findNotes } from "./notes.js";
import { PreparedPlans } from "./prepared-plans.js";

export class Part {
    #sides;
    #device;
    #overrides;
    #resource;
    #handOver;
    #plans;
    // The program, placed and fused, and what the compiler noted about it (notes.js).
    program;
    notes;

    /**
     * Places a program on `sides` (sides.js) where the device has memory of its own, and fuses it.
     * - device, overrides, resource, handOver: the executable's (see its constructor)
     */
    constructor(program, sides, { device, overrides, resource, handOver = false }) {
        this.#sides = sides;
        this.#device = device;
        this.#overrides = overrides;
        this.#resource = resource;
        this.#handOver = handOver;
        if (!sides.hostMemory) {
            sides.placeOnDevice(program);
        }
        this.program = sides.fuseProgram(program);
        // True if any shape of the part depends on the batch size.
        const batched = this.program.values.some((value) => hasBatch(value.shape));
        this.#plans = new PreparedPlans(batched, (batch, keep, anyBatch) => this.#build(batch, keep, anyBatch), (plan) => this.#free(plan), resource);
        this.notes = findNotes(this.program, sides, overrides);
    }

    get sides() {
        return this.#sides;
    }

    // The prepared plan of a batch size (see PreparedPlans).
    prepare(batch, keep = false) {
        return this.#plans.prepare(batch, keep);
    }

    // What `look(plan)` returns for the plan of a batch size, prepared for it if it is not kept.
    inspect(batch, look) {
        return this.#plans.inspect(batch, look);
    }

    // The bytes that its prepared plans hold, on its device or the host, between runs.
    get bytes() {
        return this.#plans.bytes;
    }

    // Frees every prepared plan.
    clear() {
        this.#plans.clear();
    }

    // On a device whose memory is host memory: runs the plan of `batch` with the values from outside
    // (host-run.js outsideValues()). Returns the results, or a Promise of them.
    runOnHost(outside, variables, batch) {
        return runHostPlan(this.prepare(batch), this.program, outside, variables, this.#device);
    }

    // On a device with memory of its own: runs the plan of `batch` with what was fed (device-inputs.js
    // deviceFeeds()); `keep` and `release()` as runDevicePlan() takes them. Returns a Promise of the results.
    runOnDevice(fed, variables, { batch, keep = false, release = () => {} }) {
        return runDevicePlan(this.prepare(batch, keep), this.program, fed, variables, { "device": this.#device, "resource": this.#resource, "handOver": this.#handOver }, release);
    }

    // Prepares the plan of a batch size (see PreparedPlans).
    #build(batch, keep, anyBatch) {
        const buffers = [];
        // The steps of the plan on the fallback resource (fallback.js).
        const fallbacks = [];
        try {
            return this.#sides.hostMemory
                ? buildHostPlan(this.program, batch, this.#sides.onHost, this.#overrides, buffers)
                : { ...buildDevicePlan(this.program, batch, this.#sides, this.#overrides, { buffers, fallbacks }, { "keepResults": keep, anyBatch, "handOver": this.#handOver }), fallbacks };
        } catch (error) {
            // Nothing that was allocated for a plan that could not be finished stays behind.
            buffers.forEach((buffer) => this.#device.free(buffer));
            fallbacks.forEach((step) => step.dispose());
            throw error;
        }
    }

    #free(plan) {
        plan.buffers.forEach((buffer) => this.#device.free(buffer));
        plan.fallbacks?.forEach((step) => step.dispose());
    }
}
