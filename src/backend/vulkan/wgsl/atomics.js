// The atomic built-ins of the WGSL compiler: atomicLoad, atomicStore and atomicAdd of an
// atomic<u32> or atomic<i32>, in a storage buffer (at the device's scope) or in workgroup memory (at
// the workgroup's), relaxed as WGSL has them; and the compiler's own deviceFence(), a fence of the
// invocation's accesses to storage buffers at the device's scope (acquire and release), which
// WGSL lacks. With both, the last workgroup of a dispatch to finish a part of the work (by a count
// that each adds to) can add up what the others wrote, where a second dispatch did: a split sum
// in one pass (docs/plans/done/2026-12-17-rest-of-the-gap.md). A device has the fence where its target
// says `deviceFence`; WebGPU's have none, and their kernels keep two passes.

import { MemorySemantics, Op, Scope, StorageClass } from "../spirv/enums.js";
import { barrierSemantics, coerce, materialize, typeOf } from "./builder.js";
import { WgslError } from "./lexer.js";
import { U32 } from "./types.js";

// The pointer of an atomic (a reference, &buffer[i]), and the scope of its memory.
function atomicOf(pointer, name) {
    if (!pointer?.reference || pointer.type.kind !== "atomic" || pointer.type.element.kind !== "scalar" || pointer.type.element.width !== 32) {
        throw new WgslError(`${name}() takes a pointer to an atomic<u32> or atomic<i32>.`);
    }
    const scope = pointer.storageClass === StorageClass.Workgroup ? Scope.Workgroup : Scope.Device;
    return { "element": pointer.type.element, scope };
}

// The ids of a scope and of relaxed semantics.
function scopeIds(context, scope) {
    const { m } = context.module;
    const uint = typeOf(context, U32);
    return [m.constant(uint, scope), m.constant(uint, MemorySemantics.None)];
}

export const ATOMICS = {
    "atomicLoad": (context, [pointer]) => {
        const { element, scope } = atomicOf(pointer, "atomicLoad");
        return { "type": element, "id": context.f.result(Op.AtomicLoad, typeOf(context, element), pointer.pointer, ...scopeIds(context, scope)) };
    },
    "atomicStore": (context, [pointer, value]) => {
        const { element, scope } = atomicOf(pointer, "atomicStore");
        context.f.emit(Op.AtomicStore, pointer.pointer, ...scopeIds(context, scope), materialize(context, coerce(context, value, element)));
        return { "type": null };
    },
    // The value before the addition.
    "atomicAdd": (context, [pointer, value]) => {
        const { element, scope } = atomicOf(pointer, "atomicAdd");
        const id = context.f.result(Op.AtomicIAdd, typeOf(context, element), pointer.pointer, ...scopeIds(context, scope), materialize(context, coerce(context, value, element)));
        return { "type": element, id };
    },
    // What the invocation wrote to storage buffers before the fence is seen, by an invocation that
    // sees a write it made after the fence (an atomic's) and then fences, before what it reads after.
    "deviceFence": (context) => {
        if (!context.module.target.deviceFence) {
            throw new WgslError("deviceFence() needs a device whose target has the fence (its \"deviceFence\").");
        }
        const { m } = context.module;
        const uint = typeOf(context, U32);
        context.f.emit(Op.MemoryBarrier, m.constant(uint, Scope.Device), m.constant(uint, barrierSemantics(context, MemorySemantics.UniformMemory)));
        return { "type": null };
    }
};
