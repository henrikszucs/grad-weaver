// The instructions of a SPIR-V function body that compute values, each given to the part of the
// PTX writer that writes it: memory (memory.js), arithmetic (arithmetic.js), conversions
// (conversions.js), composites (composites.js), GLSL.std.450 (glsl.js), cooperative matrices
// (matrices.js) and work on their elements (matrix-elements.js), the subgroup's (subgroups.js),
// atomics and fences (atomics.js). Control flow and calls are control.js's. An instruction no part writes is an
// error that names it: the writer covers what the "vulkan" backend's compiler writes, and no more.

import { Op } from "../../vulkan/spirv/enums.js";
import { arithmetic } from "./arithmetic.js";
import { atomicInstruction } from "./atomics.js";
import { composite } from "./composites.js";
import { conversion } from "./conversions.js";
import { glsl } from "./glsl.js";
import { matrixElementInstruction } from "./matrix-elements.js";
import { matrixInstruction } from "./matrices.js";
import { memoryInstruction } from "./memory.js";
import { subgroupInstruction } from "./subgroups.js";

const NAMES = new Map(Object.entries(Op).map(([name, value]) => [value, name]));

/** Writes one instruction of a function body into the kernel, in a scope (control.js). */
export function instruction(w, scope, each) {
    if (each.opcode === Op.ExtInst) {
        scope.values.set(each.result, { "type": w.module.types.get(each.type), "regs": glsl(w, scope, each) });
        return;
    }
    if (matrixInstruction(w, scope, each) || matrixElementInstruction(w, scope, each) || subgroupInstruction(w, scope, each) || memoryInstruction(w, scope, each) || atomicInstruction(w, scope, each) || arithmetic(w, scope, each) || conversion(w, scope, each) || composite(w, scope, each)) {
        return;
    }
    throw new Error(`SPIR-V to PTX: no instruction Op${NAMES.get(each.opcode) ?? each.opcode}.`);
}
