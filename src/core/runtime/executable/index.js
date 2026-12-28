// The executable: one step of a graph, compiled for one device (see the class). This module is
// the orchestrator; its siblings are the parts it puts together. See "Compilation pipeline" in
// docs/plans/2026-11-27-core-architecture.md.

import { buildProgram } from "../../compiler/program/index.js";
import { rewriteProgram } from "../../compiler/rewrite.js";
// The built-in rewrite rules, which register themselves as they load.
import "../../../ops/rewrites.js";
import { hasBatch } from "../../graph/batch.js";
import { assignNodes, batchSize, requireFetches, requireInputs } from "../step.js";
import { inTurn } from "../turns.js";
import { checkCoverage } from "./coverage.js";
import { buildDevicePlan } from "./device-plan.js";
import { deviceFeeds } from "./device-inputs.js";
import { runDevicePlan } from "./device-run.js";
import { buildHostPlan } from "./host-plan.js";
import { outsideValues, runHostPlan } from "./host-run.js";
import { findNotes } from "./notes.js";
import { PreparedPlans } from "./prepared-plans.js";
import { Sides } from "./sides.js";

/**
 * One step of a graph, compiled for one device. Compiling has two parts, as in the plan:
 * - Planning, when the executable is created: the step's nodes become a simplified program
 *   (compiler/program/), and its element-wise instructions are fused (compiler/fusion.js).
 *   The batch dimension is still symbolic here.
 * - Preparation, at the first run with each batch size: shapes become concrete, a kernel is
 *   chosen or generated for every unit, and memory is planned. The result is kept, so later
 *   runs with the same batch size do no setup and allocate nothing. Only the plans of the
 *   batch sizes used most recently are kept; the memory of the others is given back.
 *
 * The step is fixed when the executable is created: its fetches, and the "assign" nodes that
 * take effect (none unless they are listed; the interpreter's default is all of the graph's).
 *
 * Devices come in two kinds:
 * - Devices whose memory is host memory ("js", "wasm"). Kernels run when they are called, and run()
 *   returns its results at once; where the device's threads are waited for asynchronously (a
 *   browser page's main thread, see backend/cpu/threads/pool.js), run() returns a Promise, and
 *   runs take turns. They are the interpreter's results, value for value (see the note on NaN in
 *   compiler/program/index.js). See host-plan.js and host-run.js.
 * - Devices with memory of their own (a GPU). Each instruction runs on the device or on the
 *   host (compiler/placement.js). Kernels on the device only queue work, so run() returns a
 *   Promise. The step is cut into *phases*: a phase runs its host work, writes the values the
 *   device needs, queues its device work and sends it. The step waits for the device only at
 *   the end of a phase, where host work of the next phase needs a value that the device
 *   computed, and at its end, for its results. Results match the interpreter within the
 *   device's precision, not bit for bit. See device-plan.js and device-run.js.
 */
export class Executable {
    #graph;
    #device;
    #overrides;
    // Where the step's work runs (sides.js).
    #sides;
    #program;
    // The resource id, which tensors kept on the device name.
    #resource;
    // The prepared plans, per batch size.
    #plans;
    #disposed = false;
    // The raw notes of the step (see compiler/diagnostics.js).
    #notes;
    // True where the step's results kept on the device are made for each run and handed over.
    #handOver;

    /**
     * @param graph   the graph
     * @param step    { fetches, assigns }: the values wanted and the "assign" nodes that take effect
     * @param options
     * - backend:  name of the backend whose kernels are used
     * - device:   the backend's device (see "Backend interface" in the plan)
     * - kernels:  op -> kernel name, to force a choice. A forced op is kept out of fusion. On a
     *             device with memory of its own, forcing a "js" kernel runs the op on the host.
     * - fusion:   false turns element-wise fusion off (for debugging and comparison)
     * - rewrites: false turns the rewrite rules off (for debugging and comparison)
     * - fallback: on a device with memory of its own, the resource that runs the ops the backend
     *             has no kernel for: { resource, backend, device }. "js" runs them on the host,
     *             with the rest of the host work; another backend each as a step of its own on
     *             that resource's device, values moving through the host (fallback.js). Null (the
     *             default) makes such an op a compile error. Work that placement puts on the host
     *             on purpose (dtypes the device cannot hold or calculate exactly, small work)
     *             needs none.
     * - resource: the resource id, for diagnostics
     * - smallOnHost: false places small work on the device too, where placement would keep it on
     *             the host (tests: the conformance sweep, whose cases are small)
     * - fedOnDevice: on a device with memory of its own, the names of the inputs that every run
     *             feeds a tensor on the device: placement counts them as there, and the step reads
     *             them where they are, as variables, not copied into its memory (eager ops and
     *             Computations, whose signatures say where their tensors are)
     * - handOver: on a device with memory of its own, true makes the results kept there (`keep`)
     *             in buffers of each run, which their tensors take, not copies of the plan's memory,
     *             and sends a run's work without waiting for the device's check of it where the run
     *             reads nothing back (kept-results.js, device-run.js)
     * Throws a CompileError, which lists every problem, if the step cannot run on the device.
     */
    constructor(graph, { fetches = [], assigns = [] } = {}, { backend, device, kernels = {}, fusion = true, rewrites = true, fallback = null, resource = null, smallOnHost = true, fedOnDevice = [], handOver = false } = {}) {
        requireFetches(graph, fetches);
        this.#graph = graph;
        this.#device = device;
        this.#overrides = kernels;
        this.#resource = resource;
        this.#handOver = handOver && device.hostMemory === false;
        // Each unit that runs on a fallback other than "js" is a step of its own there.
        const onFallback = fallback === null || fallback.backend === "js" ? null : {
            ...fallback,
            "compile": (part, step) => new Executable(part, step, { "backend": fallback.backend, "device": fallback.device, "resource": fallback.resource, fusion, rewrites })
        };
        const sides = new Sides({ backend, device, "overrides": kernels, fusion, smallOnHost, "fedOnDevice": new Set(device.hostMemory === false ? fedOnDevice : []), "fallback": onFallback });
        this.#sides = sides;
        let program = buildProgram(graph, { fetches, "assigns": assignNodes(graph, assigns) }, { "lower": (description) => !sides.keepsComposite(description), "recompute": !sides.hostMemory });
        // Patterns that the backend runs as one op (ops/rewrites.js), not where a kernel is forced.
        if (rewrites) {
            program = rewriteProgram(program, { "canRun": (description) => sides.keepsComposite(description), "keep": (op) => Object.hasOwn(kernels, op) });
        }
        if (!sides.hostMemory) {
            sides.placeOnDevice(program);
        }
        this.#program = sides.fuseProgram(program);
        // True if any shape of the step depends on the batch size.
        const batched = this.#program.values.some((value) => hasBatch(value.shape));
        this.#plans = new PreparedPlans(batched, (batch, keep, anyBatch) => this.#build(batch, keep, anyBatch), (plan) => this.#free(plan), resource);
        checkCoverage(this.#program, sides, { "overrides": kernels, fallback, resource });
        this.#notes = findNotes(this.#program, sides, kernels);
    }

    /**
     * What the compiler noted about the step, for diagnostics (see compiler/diagnostics.js), one
     * record per instruction: { code, dtype, computeDType, storageDType, onHost, op, scope }.
     */
    get notes() {
        return this.#notes.map((note) => ({ ...note }));
    }

    /**
     * Runs the step. See the interpreter's run() for the arguments and the result. On a
     * device with memory of its own, returns a Promise of the results, and `variables` must be
     * a DeviceVariableStore (or a store made from one with withOwn()); it may be fed tensors on
     * the device, and with `keep: true` gives its results there, as tensors on the resource
     * (those whose dtype the device can hold). On a CPU device whose threads are waited for
     * asynchronously (`device.asynchronous`), returns a Promise too. `batch` is the batch size of a
     * step that the caller knows it of: its inputs may then have multiples of the batch dimension,
     * or none at all (a stage of a model in sections, model/distribution/sections/).
     */
    run({ feeds = {}, variables = null, keep = false, batch } = {}) {
        if (!this.#sides.hostMemory) {
            // The feeds are checked now, not when the step's turn comes: a run that waits behind
            // others on a slow device would otherwise fail only after a caller that started the
            // next one meanwhile (fit() does, a batch ahead) had let that one train.
            let checked;
            try {
                checked = this.#checkDeviceFeeds(feeds, variables, batch);
            } catch (error) {
                return Promise.reject(error);
            }
            return inTurn(this.#device, (release) => this.#runOnDevice(checked, variables, keep, release));
        }
        if (this.#device.asynchronous) {
            // Its steps wait for the device's threads asynchronously, so other runs could start
            // meanwhile: they take turns, since two runs of a plan share its buffers.
            return inTurn(this.#device, () => this.#runOnHost(feeds, variables, batch));
        }
        return this.#runOnHost(feeds, variables, batch);
    }

    /**
     * What was chosen for each unit of the step, and the device memory the step needs, for a
     * batch size (default 1). Asking does not keep any memory allocated.
     */
    plan(batch = 1) {
        this.#requireLive();
        return this.#plans.inspect(batch, (prepared) => ({ "nodes": prepared.description.map((node) => ({ ...node })), "peakMemory": prepared.bytes }));
    }

    // The bytes that its prepared plans hold, on its device or the host, between runs.
    get heldBytes() {
        return this.#plans.bytes;
    }

    // Frees the device memory of every prepared plan. The executable cannot run afterwards.
    dispose() {
        this.#plans.clear();
        this.#disposed = true;
    }

    // On a device whose memory is host memory: the results, or a Promise of them (see run()).
    #runOnHost(feeds, variables, batch) {
        this.#requireLive();
        requireInputs(this.#graph, feeds);
        const outside = outsideValues(this.#program, feeds, variables, batch);
        const plan = this.#plans.prepare(batch ?? batchSize(this.#graph, feeds));
        return runHostPlan(plan, this.#program, outside, variables, this.#device);
    }

    // On a device with memory of its own, what a run is fed, checked before its turn: { fed,
    // batch }, the data of each input (deviceFeeds()) and the batch size.
    #checkDeviceFeeds(feeds, variables, batch) {
        this.#requireLive();
        requireInputs(this.#graph, feeds);
        return { "fed": deviceFeeds(this.#program, feeds, variables, this.#device, batch, this.#sides.fedOnDevice), "batch": batch ?? batchSize(this.#graph, feeds) };
    }

    // On a device with memory of its own, once the step's turn has come (see inTurn()), which
    // the run may end early with release().
    #runOnDevice({ fed, batch }, variables, keep, release) {
        this.#requireLive();
        const plan = this.#plans.prepare(batch, keep);
        return runDevicePlan(plan, this.#program, fed, variables, { "device": this.#device, "resource": this.#resource, "handOver": this.#handOver }, release);
    }

    #requireLive() {
        if (this.#disposed) {
            throw new Error("This executable has been disposed.");
        }
    }

    // Prepares the plan of a batch size (see PreparedPlans).
    #build(batch, keep, anyBatch) {
        const buffers = [];
        // The steps of the plan on the fallback resource (fallback.js).
        const fallbacks = [];
        try {
            return this.#sides.hostMemory
                ? buildHostPlan(this.#program, batch, this.#sides.onHost, this.#overrides, buffers)
                : { ...buildDevicePlan(this.#program, batch, this.#sides, this.#overrides, { buffers, fallbacks }, { "keepResults": keep, anyBatch, "handOver": this.#handOver }), fallbacks };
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
