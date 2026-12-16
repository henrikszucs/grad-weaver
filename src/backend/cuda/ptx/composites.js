// Composites in the PTX writer (writer.js): vectors, arrays and structs are their scalars'
// registers in order, so extracting, constructing, inserting and shuffling move no data, but a
// dynamic index into a vector, which selects among its components. Also dot products.

import { Op } from "../../vulkan/spirv/enums.js";
import { bitType, opType, scalarOf } from "./types.js";
import { scalarsOf } from "./writer.js";

// The registers of a composite's part at constant `indices`: [start, count] in its scalars.
function partOf(type, indices) {
    let start = 0;
    let part = type;
    for (const index of indices) {
        if (part.kind === "struct") {
            start += part.members.slice(0, index).reduce((sum, member) => sum + scalarsOf(member).length, 0);
            part = part.members[index];
        } else {
            part = part.kind === "vector" ? part.element : part.element;
            start += index * scalarsOf(part).length;
        }
    }
    return { start, "count": scalarsOf(part).length, part };
}

/** Writes an instruction of composites; false for any other. */
export function composite(w, scope, { opcode, type, result, operands }) {
    const resultType = w.module.types.get(type);
    const define = (regs) => scope.values.set(result, { "type": resultType, regs });
    switch (opcode) {
        case Op.CompositeExtract: {
            const whole = w.value(scope, operands[0]);
            const { start, count } = partOf(whole.type, operands.slice(1));
            define(whole.regs.slice(start, start + count));
            return true;
        }
        case Op.CompositeConstruct:
            define(operands.flatMap((id) => w.value(scope, id).regs));
            return true;
        case Op.CompositeInsert: {
            const [object, whole] = [w.value(scope, operands[0]), w.value(scope, operands[1])];
            const { start, count } = partOf(whole.type, operands.slice(2));
            define([...whole.regs.slice(0, start), ...object.regs, ...whole.regs.slice(start + count)]);
            return true;
        }
        case Op.CopyObject:
            define(w.value(scope, operands[0]).regs);
            return true;
        case Op.VectorShuffle: {
            const all = [...w.value(scope, operands[0]).regs, ...w.value(scope, operands[1]).regs];
            define(operands.slice(2).map((component) => all[component === 0xffffffff ? 0 : component]));
            return true;
        }
        case Op.VectorExtractDynamic: {
            const vector = w.value(scope, operands[0]);
            const index = w.value(scope, operands[1]);
            const scalar = scalarOf(vector.type);
            const reg = w.reg(scalar);
            w.emit(`mov.${bitType(scalar)} ${reg}, ${vector.regs[0]};`);
            vector.regs.slice(1).forEach((each, k) => {
                const hit = w.reg({ "kind": "bool" });
                w.emit(`setp.eq.${bitType(scalarOf(index.type))} ${hit}, ${index.regs[0]}, ${k + 1};`);
                w.emit(`@${hit} mov.${bitType(scalar)} ${reg}, ${each};`);
            });
            define([reg]);
            return true;
        }
        case Op.Dot:
        case Op.VectorTimesScalar: {
            const [a, b] = [w.value(scope, operands[0]), w.value(scope, operands[1])];
            const of = opType(scalarOf(a.type));
            const products = a.regs.map((reg, k) => {
                const product = w.reg(scalarOf(a.type));
                w.emit(`mul.rn.${of} ${product}, ${reg}, ${b.regs[opcode === Op.Dot ? k : 0]};`);
                return product;
            });
            if (opcode === Op.VectorTimesScalar) {
                define(products);
            } else {
                products.slice(1).forEach((product) => w.emit(`add.rn.${of} ${products[0]}, ${products[0]}, ${product};`));
                define([products[0]]);
            }
            return true;
        }
        default:
            return false;
    }
}
