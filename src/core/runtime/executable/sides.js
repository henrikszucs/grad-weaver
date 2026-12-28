// Where the work of a step runs: on the device, and on a device with memory of its own (a GPU)
// also on the host, with the "js" kernels, and on the fallback resource (fallback.js). Decides
// which composite ops a step keeps, where each instruction runs (compiler/placement.js), which
// element-wise work each side fuses (compiler/fusion.js), which reductions the device works out
// through the work before them (compiler/prologues.js), which products it finishes with the
// work after them (compiler/epilogues.js), which of its small fused units it merges
// (compiler/siblings.js), and which slices its groups read where they are used (compiler/views.js).

import { generalKernels, getGenerator, kernelNode, kernelUsable, listKernels } from "../../../backend/kernels.js";
import { getOp } from "../../../ops/registry.js";
import { resolveShape } from "../../graph/shape.js";
import { finishProducts } from "../../compiler/epilogues.js";
import { fuse } from "../../compiler/fusion.js";
import { copiesForReductions, startReductions } from "../../compiler/prologues.js";
import { mergeSiblings } from "../../compiler/siblings.js";
import { joinStatistics } from "../../compiler/statistics.js";
import { readThroughViews } from "../../compiler/views.js";
import { DEVICE, HOST, place } from "../../compiler/placement.js";

// What host work runs on when the device has memory of its own: the "js" kernels, which
// require no device features.
const HOST_BACKEND = "js";
const HOST_DEVICE = Object.freeze({ "features": new Set() });

// True if some kernel of a side ({ backend, device }) takes `node` (its dtype, the device's
// features, the kernel's limits) at a cost other than Infinity, which says that the op's
// decomposition runs faster there. Another cost that is no number is the worst one as kernel
// selection counts it, not this. The kernels see the node at a batch of one sample, as shapes are
// when they are chosen: a step's program is built for any batch.
function pays({ backend, device }, { op, attrs, inputs, output }) {
    const sized = (value) => ({ ...value, "shape": resolveShape(value.shape, 1) });
    const node = { op, attrs, "inputs": inputs.map(sized), "output": sized(output) };
    return listKernels(backend, op).some((kernel) => {
        if (!kernelUsable(kernel, output.dtype, device)) {
            return false;
        }
        const seen = kernelNode(kernel, node, device);
        return (kernel.supports === null || kernel.supports(seen, device)) && kernel.cost(seen, device) !== Infinity;
    });
}

/**
 * The sides of an executable, each { backend, device, generator }: `onDevice` runs the work on
 * the device, `onHost` the work on the host. On a device whose memory is host memory
 * (`hostMemory`), they are one: all work is host work on that device. `generator` is the
 * side's kernel generator, or null if the side's work is not fused.
 */
export class Sides {
    #overrides;
    #smallOnHost;
    // On a device with memory of its own: instruction -> HOST or DEVICE, once placed.
    #where = null;

    /**
     * - backend, device: the executable's
     * - overrides:       op -> kernel name, to force a choice
     * - fusion:          false turns element-wise fusion off
     * - smallOnHost:     false places small work on the device too (see placement.js)
     * - fedOnDevice:     the names of the inputs that runs feed as tensors on the device
     * - fallback:        on a device with memory of its own, the resource that runs the ops its
     *                    backend has no kernel for, other than the host's "js" kernels:
     *                    { resource, backend, device, compile(graph, step) } (fallback.js), or null
     */
    constructor({ backend, device, overrides, fusion, smallOnHost = true, fedOnDevice = new Set(), fallback = null }) {
        this.#overrides = overrides;
        this.#smallOnHost = smallOnHost;
        this.fedOnDevice = fedOnDevice;
        // Fusion needs a backend that can generate kernels, in a runtime that allows it.
        const generatorOf = (name) => {
            const generator = getGenerator(name);
            return fusion && generator?.canGenerate() ? generator : null;
        };
        this.hostMemory = device.hostMemory !== false;
        this.onDevice = { backend, device, "generator": generatorOf(backend) };
        this.onHost = this.hostMemory ? this.onDevice : { "backend": HOST_BACKEND, "device": HOST_DEVICE, "generator": generatorOf(HOST_BACKEND) };
        this.fallback = this.hostMemory ? null : fallback;
    }

    // True if an instruction (not a fused group) is one the device's backend lacks a kernel for:
    // an op it has no kernel for at all, on values the device holds (work on others is the host's
    // on purpose, as `dim` is, and a passthrough needs none), without a kernel forced by name.
    lacksKernel(instruction, values) {
        const { op } = instruction;
        return !getOp(op).passthrough && op !== "dim" && !Object.hasOwn(this.#overrides, op) && listKernels(this.onDevice.backend, op).length === 0
            && [instruction.output, ...instruction.inputs].every((index) => this.onDevice.device.canStore(values[index].dtype));
    }

    // True if an instruction runs on the fallback resource: one the device's backend lacks a
    // kernel for (lacksKernel()), where there is such a resource.
    onFallback(instruction, values) {
        return this.fallback !== null && !instruction.fused && this.lacksKernel(instruction, values);
    }

    // The side that runs the work at a location, HOST or DEVICE.
    of(location) {
        return location === DEVICE ? this.onDevice : this.onHost;
    }

    // Where a unit (an instruction or a fused group) runs: HOST or DEVICE. On a host-memory
    // device, all work is host work.
    locationOf(unit) {
        return this.#where === null ? HOST : this.#where.get(unit.fused ? unit.members[0] : unit);
    }

    /**
     * True if a composite op is kept as it is rather than lowered to its decomposition: where its
     * work can run, there is a general kernel of its own for it (one without limits: the coverage
     * check needs one, and a kernel with limits, such as a plugin's for some shapes, runs the op
     * only next to it), or generated code for an element-wise one; and some kernel of the device
     * that takes the node is worth it (pays()): a cost of Infinity says that the decomposition runs
     * faster than that kernel (attention's row kernels at short lengths, rowsCost() of
     * ops/definitions/composite/attention.js). So an op whose only kernel has limits is its
     * decomposition, not a step that fails to compile. A kernel of a composite op
     * works in one dtype, so every input must have the result's,
     * unless the op says which inputs its kernels take (`kernelInputs`: quantizedMatmul's codes,
     * the head sizes of attention).
     * On a device with memory of its own, the device must run it, and the host only where the
     * device does not store its values: placement (placement.js) puts work on the host where the
     * device cannot do it, or where it is small and the host has a kernel of its own, so an op of
     * values the device holds needs no kernel on the host (max pooling's are the GPUs' alone). An
     * op with a kernel forced by name is kept, where its inputs are of dtypes its kernels take.
     * - description: { op, attrs, inputs: [{ shape, dtype }], output: { shape, dtype } }
     */
    keepsComposite(description) {
        const { op, inputs, output } = description;
        const { kernelInputs } = getOp(op);
        const takes = kernelInputs ? kernelInputs(inputs.map((input) => input.dtype), output.dtype, inputs.map((input) => input.shape)) : inputs.every((input) => input.dtype === output.dtype);
        if (!takes || Object.hasOwn(this.#overrides, op)) {
            return takes;
        }
        // The op as a program of one instruction, for an emitter to look at.
        const values = [...inputs, output];
        const instruction = { op, "attrs": description.attrs, "inputs": inputs.map((_, index) => index), "output": inputs.length };
        const generated = ({ generator }) => getOp(op).elementwise && generator !== null && generator.canEmit(instruction, { values });
        const runs = (side) => generalKernels(side.backend, op, output.dtype, side.device).length > 0 || generated(side);
        // Where the device does not store a value of it (float64 on a GPU without it), placement
        // puts the op on the host, which must then run it too.
        const held = () => values.every((value) => this.onDevice.device.canStore(value.dtype));
        return runs(this.onDevice) && (generated(this.onDevice) || pays(this.onDevice, description)) && (this.hostMemory || held() || runs(this.onHost));
    }

    // True if the device holds every value of an instruction of a program for it: of dtypes it
    // stores, or as the device says it holds others for it (holdsFor(): int32 on "webgl").
    holdsOnDevice(instruction, program) {
        const { device } = this.onDevice;
        return [instruction.output, ...instruction.inputs].every((index) => device.canStore(program.values[index].dtype))
            || device.holdsFor?.(instruction, program) === true;
    }

    // True if the device can run an instruction: it holds every value, and has a general kernel.
    canRunOnDevice(instruction, program) {
        const { backend, device } = this.onDevice;
        return this.holdsOnDevice(instruction, program) && generalKernels(backend, instruction.op, program.values[instruction.output].dtype, device).length > 0;
    }

    // Decides where each instruction of a program runs, on a device with memory of its own
    // (see compiler/placement.js).
    placeOnDevice(program) {
        const { backend, device } = this.onDevice;
        const canRun = (instruction) => this.canRunOnDevice(instruction, program);
        const forced = (instruction) => {
            const name = this.#overrides[instruction.op];
            if (name === undefined) {
                return undefined;
            }
            if (listKernels(backend, instruction.op).some((kernel) => kernel.name === name)) {
                return DEVICE;
            }
            return listKernels(HOST_BACKEND, instruction.op).some((kernel) => kernel.name === name) ? HOST : undefined;
        };
        const host = this.onHost;
        const hostCanRun = (instruction) => generalKernels(host.backend, instruction.op, program.values[instruction.output].dtype, host.device).length > 0;
        const location = place(program, { canRun, hostCanRun, "canStore": (dtype) => device.canStore(dtype), forced, "smallOnHost": this.#smallOnHost, "inputsOnDevice": this.fedOnDevice });
        this.#where = new Map(program.instructions.map((instruction, position) => [instruction, location[position]]));
    }

    /**
     * The program with its element-wise instructions fused into units, where the side that runs
     * them can generate code for them. A forced kernel keeps its op out of fusion. On a device
     * with memory of its own, each side's work is grouped on its own (after placeOnDevice()), a
     * group on the device is split to the device's binding limit. Then, where the device's
     * generator can (its canStart() and canFinish(); not for an op of a forced kernel), a
     * reduction on the device of a value that a group computes reads a copy of that work and is
     * fused again (compiler/prologues.js), and a product on the device whose result only a group
     * on it reads is joined with it (compiler/epilogues.js), and a value's mean and variance on it
     * are joined into one unit where the generator works both out in one pass (its
     * canJoinStatistics(): compiler/statistics.js). Last, small fused units on the device of one
     * shape that do not depend on each other are merged (compiler/siblings.js), and slices on it
     * that only its groups read are read where they are used, where its generator reads through
     * views (its canView(): compiler/views.js).
     */
    fuseProgram(program) {
        const forced = (instruction) => Object.hasOwn(this.#overrides, instruction.op);
        if (!this.hostMemory) {
            return this.#fuseOnDevice(program, forced);
        }
        const { generator } = this.onDevice;
        const canFuse = (instruction) => generator.canEmit(instruction, program) && !forced(instruction);
        return generator ? fuse(program, canFuse) : program;
    }

    // fuseProgram() on a device with memory of its own.
    #fuseOnDevice(program, forced) {
        const where = this.#where;
        const fuseOn = (step, keyOf) => fuse(step, (instruction) => {
            const { generator } = this.of(where.get(instruction));
            return generator !== null && generator.canEmit(instruction, step) && !forced(instruction) && !this.onFallback(instruction, step.values);
        }, { keyOf, "limitOf": (key) => (key === DEVICE ? this.onDevice.device.maxBindings : Infinity) });
        const { generator, device } = this.onDevice;
        const onDevice = (instruction, unit, values) => where.get(instruction) === DEVICE && this.locationOf(unit) === DEVICE && !forced(instruction) && !this.onFallback(instruction, values);
        let fused = fuseOn(program, (instruction) => where.get(instruction));
        if (typeof generator?.canStart === "function") {
            const finishable = (product, unit) => typeof generator.canFinish === "function" && onDevice(product, unit, program.values) && generator.canFinish(product, unit, fused, device);
            const copied = copiesForReductions(program, fused, (reduction, unit) => onDevice(reduction, unit, program.values) && generator.canStart(reduction, unit, program, device), finishable);
            if (copied !== null) {
                copied.keys.forEach((_, instruction) => where.set(instruction, DEVICE));
                fused = startReductions(fuseOn(copied.program, (instruction) => copied.keys.get(instruction) ?? where.get(instruction)), copied.keys);
            }
        }
        if (typeof generator?.canFinish === "function") {
            fused = finishProducts(fused, (product, unit) => onDevice(product, unit, fused.values) && generator.canFinish(product, unit, fused, device));
        }
        if (typeof generator?.canJoinStatistics === "function") {
            fused = joinStatistics(fused, (mean, variance) => onDevice(mean, mean, fused.values) && onDevice(variance, variance, fused.values) && generator.canJoinStatistics(mean, variance, fused, device));
        }
        fused = mergeSiblings(fused, (unit) => (this.locationOf(unit) === DEVICE ? DEVICE : unit), device.maxBindings);
        if (typeof generator?.canView === "function") {
            fused = readThroughViews(fused, (unit) => this.locationOf(unit) === DEVICE && generator.canView(unit), (instruction) => onDevice(instruction, instruction, fused.values));
        }
        return fused;
    }
}
