// The executable: one step of a graph, compiled for one device (see the class). This module is
// the orchestrator; its siblings are the parts it puts together. See "Compilation pipeline" in
// docs/plans/2026-11-27-core-architecture.md.

import { buildProgram } from "../../compiler/program/index.js";
import { rewriteProgram } from "../../compiler/rewrite.js";
// The built-in rewrite rules, which register themselves as they load.
import "../../../ops/rewrites.js";
import { assignNodes, batchSize, requireFetches, requireInputs } from "../step.js";
import { inTurn } from "../turns.js";
import { checkCoverage } from "./coverage.js";
import { deviceFeeds } from "./device-inputs.js";
import { outsideValues } from "./host-run.js";
import { keepWork } from "./kept-work.js";
import { Part } from "./part.js";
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
 * Its work on its weights alone (constants, and variables that it does not assign) is kept between
 * runs: a part of its own, which runs again only after a write to a weight it reads, and whose
 * values the rest of the step reads as variables (kept-work.js; part.js is either part).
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
    // True where the device's memory is host memory; the inputs that runs feed on the device.
    #hostMemory;
    #fedOnDevice;
    // The step's work (part.js), and its work on its weights kept between runs (kept-work.js), or null.
    #rest;
    #kept;
    #disposed = false;
    // The raw notes of the step (see compiler/diagnostics.js).
    #notes;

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
     * - hoisting: false keeps no work on the weights between runs (kept-work.js): every run does
     *             all of the step's work
     * Throws a CompileError, which lists every problem, if the step cannot run on the device.
     */
    constructor(graph, { fetches = [], assigns = [] } = {}, { backend, device, kernels = {}, fusion = true, rewrites = true, fallback = null, resource = null, smallOnHost = true, fedOnDevice = [], handOver = false, hoisting = true } = {}) {
        requireFetches(graph, fetches);
        this.#graph = graph;
        this.#device = device;
        // Each unit that runs on a fallback other than "js" is a step of its own there.
        const onFallback = fallback === null || fallback.backend === "js" ? null : {
            ...fallback,
            "compile": (part, step) => new Executable(part, step, { "backend": fallback.backend, "device": fallback.device, "resource": fallback.resource, fusion, rewrites })
        };
        // Each part is placed on sides of its own.
        const sidesOf = () => new Sides({ backend, device, "overrides": kernels, fusion, smallOnHost, "fedOnDevice": new Set(device.hostMemory === false ? fedOnDevice : []), "fallback": onFallback });
        const sides = sidesOf();
        this.#hostMemory = sides.hostMemory;
        this.#fedOnDevice = sides.fedOnDevice;
        let program = buildProgram(graph, { fetches, "assigns": assignNodes(graph, assigns) }, { "lower": (description) => !sides.keepsComposite(description), "recompute": !sides.hostMemory });
        // Patterns that the backend runs as one op (ops/rewrites.js), not where a kernel is forced.
        if (rewrites) {
            program = rewriteProgram(program, { "canRun": (description) => sides.keepsComposite(description), "keep": (op) => Object.hasOwn(kernels, op) });
        }
        const compile = (part, where) => new Part(part, where, { device, "overrides": kernels, resource, "handOver": handOver && !sides.hostMemory });
        const split = hoisting ? keepWork(program, { graph, device, resource }, (kept) => compile(kept, sidesOf())) : { "kept": null, program };
        this.#kept = split.kept;
        try {
            this.#rest = compile(split.program, sides);
            const parts = this.#kept === null ? [this.#rest] : [this.#kept.part, this.#rest];
            checkCoverage(parts, { "overrides": kernels, fallback, resource });
            this.#notes = parts.flatMap((part) => part.notes);
        } catch (error) {
            this.#kept?.dispose();
            this.#rest?.clear();
            throw error;
        }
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
        if (!this.#hostMemory) {
            // The feeds are checked now, not when the step's turn comes: a run that waits behind
            // others on a slow device would otherwise fail only after a caller that started the
            // next one meanwhile (fit() does, a batch ahead) had let that one train.
            let checked;
            try {
                checked = this.#checkDeviceFeeds(feeds, variables, batch);
            } catch (error) {
                return Promise.reject(error);
            }
            return inTurn(this.#device, (release) => this.#runOnDevice(checked, keep, release));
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
     * batch size (default 1): { nodes, peakMemory, kept, keptMemory }. `kept` lists the units of
     * the work on the weights kept between runs apart, and `keptMemory` is what its values hold
     * now; `peakMemory` counts its plan's memory with the rest's. Asking does not keep any memory
     * allocated.
     */
    plan(batch = 1) {
        this.#requireLive();
        const look = (prepared) => ({ "nodes": prepared.description.map((node) => ({ ...node })), "peakMemory": prepared.bytes });
        const { nodes, peakMemory } = this.#rest.inspect(batch, look);
        const kept = this.#kept?.part.inspect(batch, look) ?? { "nodes": [], "peakMemory": 0 };
        return { nodes, "peakMemory": peakMemory + kept.peakMemory, "kept": kept.nodes, "keptMemory": this.#kept?.bytes ?? 0 };
    }

    // The bytes that its prepared plans and its values kept hold, on its device or the host, between runs.
    get heldBytes() {
        return this.#rest.bytes + (this.#kept === null ? 0 : this.#kept.part.bytes + this.#kept.bytes);
    }

    // Frees the device memory of every prepared plan, and the values kept that no other step reads.
    // The executable cannot run afterwards.
    dispose() {
        this.#rest.clear();
        this.#kept?.dispose();
        this.#kept = null;
        this.#disposed = true;
    }

    // On a device whose memory is host memory: the results, or a Promise of them (see run()).
    #runOnHost(feeds, variables, batch) {
        this.#requireLive();
        requireInputs(this.#graph, feeds);
        const store = this.#kept === null ? variables : this.#kept.storeFor(variables);
        const outside = outsideValues(this.#rest.program, feeds, store, batch);
        const size = batch ?? batchSize(this.#graph, feeds);
        const run = () => this.#rest.runOnHost(outside, store, size);
        return this.#kept === null ? run() : this.#kept.runOnHost(store, run);
    }

    // On a device with memory of its own, what a run is fed, checked before its turn: { fed,
    // batch, store }, the data of each input (deviceFeeds()), the batch size and the store of the
    // variables (with the values kept).
    #checkDeviceFeeds(feeds, variables, batch) {
        this.#requireLive();
        requireInputs(this.#graph, feeds);
        const store = this.#kept === null ? variables : this.#kept.storeFor(variables);
        return { "fed": deviceFeeds(this.#rest.program, feeds, store, this.#device, batch, this.#fedOnDevice), "batch": batch ?? batchSize(this.#graph, feeds), store };
    }

    // On a device with memory of its own, once the step's turn has come (see inTurn()), which
    // the run may end early with release(): the work kept first, where it is not current. The
    // rest's plan is prepared before that work runs: a device that compiles kernels in the
    // background ("webgpu", WebGL) then compiles both parts' side by side at a first run, not
    // the rest's only once the kept part has run (ResNet-18's first prediction in bfloat16 on
    // "webgpu" took 30 to 120 ms longer).
    #runOnDevice({ fed, batch, store }, keep, release) {
        this.#requireLive();
        const run = () => this.#rest.runOnDevice(fed, store, { batch, keep, release });
        if (this.#kept === null) {
            return run();
        }
        this.#rest.prepare(batch, keep);
        return this.#kept.runOnDevice(store, run);
    }

    #requireLive() {
        if (this.#disposed) {
            throw new Error("This executable has been disposed.");
        }
    }
}
