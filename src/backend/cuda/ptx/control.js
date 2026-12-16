// A SPIR-V function written into the kernel (writer.js): its blocks as labels, its branches as
// PTX's, its calls inlined where they are made (a scope of their own: the callee's ids, labels
// and phis), so that the kernel is one function of registers. SPIR-V's structured control flow
// needs no more than its branches: its merge and loop instructions say nothing PTX needs. A phi is
// a register set from a temporary at the start of its block, the temporary set at the end of each
// block that branches there, so that phis that read each other (a loop's swaps) read the values
// of before the branch.

import { Op } from "../../vulkan/spirv/enums.js";
import { instruction } from "./instructions.js";
import { declareVariable } from "./globals.js";
import { bitType } from "./types.js";
import { scalarsOf } from "./writer.js";

const pairsOf = (operands) => Array.from({ "length": operands.length / 2 }, (_, k) => [operands[2 * k], operands[2 * k + 1]]);

// Copies each register of `from` (a value) into `to`.
export function copy(w, type, to, from) {
    scalarsOf(type).forEach((scalar, k) => w.emit(`mov.${bitType(scalar)} ${to[k]}, ${from[k]};`));
}

/**
 * Writes a function into the kernel where it is called, `args` the values of its parameters:
 * returns its result (the registers it sets where it returns), or null.
 */
export function inline(w, fn, args) {
    const scope = { "values": new Map(), "labels": new Map(), "phis": new Map(), "current": null, "exit": w.newLabel(), "returns": null, fn };
    fn.params.forEach((param, k) => scope.values.set(param.id, args[k]));
    if (fn.type.returns.kind !== "void") {
        scope.returns = { "type": fn.type.returns, "regs": w.regsOf(fn.type.returns) };
    }
    for (const block of fn.blocks) {
        scope.labels.set(block.label, w.newLabel());
        const phis = block.instructions.filter((each) => each.opcode === Op.Phi).map((each) => {
            const type = w.module.types.get(each.type);
            const phi = { type, "regs": w.regsOf(type), "temps": w.regsOf(type), "incoming": pairsOf(each.operands) };
            scope.values.set(each.result, { type, "regs": phi.regs });
            return phi;
        });
        scope.phis.set(block.label, phis);
    }
    for (const block of fn.blocks) {
        block.instructions.filter((each) => each.opcode === Op.Variable).forEach((each) => declareVariable(w, scope, each));
    }
    for (const block of fn.blocks) {
        scope.current = block.label;
        w.label(scope.labels.get(block.label));
        for (const phi of scope.phis.get(block.label)) {
            copy(w, phi.type, phi.regs, phi.temps);
        }
        for (const each of block.instructions) {
            if (each.opcode !== Op.Phi && each.opcode !== Op.Variable && !control(w, scope, each)) {
                instruction(w, scope, each);
            }
        }
    }
    w.label(scope.exit);
    return scope.returns;
}

// Sets the temporaries of the phis of `target` from the values they take from the current block.
function leaving(w, scope, target) {
    for (const phi of scope.phis.get(target)) {
        const incoming = phi.incoming.find(([, parent]) => parent === scope.current);
        if (incoming !== undefined) {
            copy(w, phi.type, phi.temps, w.value(scope, incoming[0]).regs);
        }
    }
}

// Writes an instruction of control flow, or a call; false for any other.
function control(w, scope, { opcode, operands, result }) {
    switch (opcode) {
        case Op.SelectionMerge:
        case Op.LoopMerge:
            return true;
        case Op.Branch:
            leaving(w, scope, operands[0]);
            w.emit(`bra ${scope.labels.get(operands[0])};`);
            return true;
        case Op.BranchConditional: {
            const [condition, yes, no] = operands;
            leaving(w, scope, yes);
            leaving(w, scope, no);
            w.emit(`@${w.value(scope, condition).regs[0]} bra ${scope.labels.get(yes)};`);
            w.emit(`bra ${scope.labels.get(no)};`);
            return true;
        }
        case Op.Switch: {
            const [selector, fallback, ...rest] = operands;
            const targets = pairsOf(rest);
            [...new Set([fallback, ...targets.map(([, target]) => target)])].forEach((target) => leaving(w, scope, target));
            const value = w.value(scope, selector).regs[0];
            for (const [literal, target] of targets) {
                const hit = w.reg({ "kind": "bool" });
                w.emit(`setp.eq.b32 ${hit}, ${value}, ${literal >>> 0};`);
                w.emit(`@${hit} bra ${scope.labels.get(target)};`);
            }
            w.emit(`bra ${scope.labels.get(fallback)};`);
            return true;
        }
        case Op.Return:
            w.emit(`bra ${scope.exit};`);
            return true;
        case Op.ReturnValue:
            copy(w, scope.returns.type, scope.returns.regs, w.value(scope, operands[0]).regs);
            w.emit(`bra ${scope.exit};`);
            return true;
        case Op.Unreachable:
            w.emit("trap;");
            return true;
        case Op.FunctionCall: {
            const callee = w.module.functions.find((fn) => fn.id === operands[0]);
            const returned = inline(w, callee, operands.slice(1).map((id) => w.value(scope, id)));
            if (returned !== null) {
                scope.values.set(result, returned);
            }
            return true;
        }
        default:
            return false;
    }
}
