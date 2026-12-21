// The writer of PTX from SPIR-V, for the "cuda" backend (docs/plans/2026-12-15-cuda-backend.md,
// decision 11): the kernels of the "vulkan" backend, compiled from WGSL to SPIR-V by its compiler
// (../../vulkan/wgsl/), become PTX that NVIDIA's driver compiles, so every op runs on both from one
// source, in the same dtypes. reader.js reads the module; the entry point is written as one PTX
// kernel, every function it calls inlined (control.js), its values in registers (writer.js), its
// push constants (the buffers' addresses) its one parameter, its variables in registers, local
// or shared memory (globals.js, memory.js); then its small branches become predicated instructions
// (predicate.js, over its blocks, blocks.js; speculate.js).

import { blocksOf, linesOf } from "./blocks.js";
import { declareGlobals } from "./globals.js";
import { inline } from "./control.js";
import { predicate } from "./predicate.js";
import { readModule } from "./reader.js";
import { settersOf } from "./speculate.js";
import { Writer } from "./writer.js";

// The oldest PTX ISA that has a GPU's .target, by compute capability; a kernel is written at it,
// or at 7.0 where that is older, which every driver the backend takes compiles.
const TARGET_ISA = [[[12, 0], "8.7"], [[10, 0], "8.6"], [[8, 9], "7.8"], [[8, 7], "7.4"], [[8, 6], "7.1"], [[0, 0], "7.0"]];
const isaNumber = (isa) => Number(isa.replace(".", ""));

/** The PTX ISA a kernel for a GPU of `capability` is written at, given the newest the driver takes. */
export function isaFor([major, minor], newest) {
    const [, isa] = TARGET_ISA.find(([[a, b]]) => major > a || (major === a && minor >= b));
    if (isaNumber(isa) > isaNumber(newest)) {
        throw new Error(`PTX for sm_${major}${minor} needs ISA ${isa}, and the driver (or the "ptx" option) takes ${newest} at most.`);
    }
    return isa;
}

/**
 * PTX of a SPIR-V module's entry point, as kernel `main`: { ptx, workgroupSize, paramBytes } (its
 * workgroup's size, and the bytes of its one parameter, the push constants). `target` is
 * { capability: [major, minor], isa } of the device; `occupancy`, where the kernel asks for it,
 * the workgroups a multiprocessor should fit (Writer.text()).
 */
export function writePtx(words, target, occupancy = null) {
    const module = readModule(words);
    const w = new Writer(module, target.capability);
    declareGlobals(w);
    const entry = module.functions.find((fn) => fn.id === module.entry);
    inline(w, entry, []);
    // Small branches, which ptxas leaves as they are, as predicated instructions (predicate.js).
    w.lines = linesOf(predicate(w, blocksOf(w.lines), settersOf([...w.preamble, ...w.lines])));
    const pushConstants = [...module.variables.values()].find((variable) => variable.type.pointee.kind === "struct");
    const paramBytes = 8 * (pushConstants?.type.pointee.members.length ?? 0);
    const [major, minor] = target.capability;
    const ptx = [`.version ${isaFor(target.capability, target.isa)}`, `.target sm_${major}${minor}`, ".address_size 64", "", ...w.declarations, w.text("main", paramBytes, module.workgroupSize, occupancy), ""].join("\n");
    return { ptx, "workgroupSize": module.workgroupSize, paramBytes };
}
