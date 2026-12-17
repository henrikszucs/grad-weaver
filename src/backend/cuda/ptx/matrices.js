// SPIR-V's cooperative matrices (SPV_KHR_cooperative_matrix, the subgroup matrices of the WGSL
// compiler: ../../vulkan/wgsl/matrices.js) in the PTX writer, as the fragments of the tensor cores'
// mma.sync.aligned.m16n8k16 (compute capability 8.0 and later): a warp is the subgroup, and each of
// its 32 lanes holds its part of a matrix in registers. Matrices of 16 x 16, of float16 or bfloat16
// into float32 sums:
// - a left matrix (A, M x K), 4 registers of 2 values: of rows g and g + 8 and columns 2t, 2t + 1
//   and those + 8, where g is the lane / 4 and t the lane % 4 (PTX's fragment of A);
// - a right one (B, K x N), as two fragments of 16 x 8 (columns 0-7 and 8-15), 2 registers each:
//   rows 2t, 2t + 1 (and + 8) of column g;
// - a result (16 x 16 of f32), 8 registers: of each half, rows g and g + 8, columns 2t and 2t + 1.
// A multiply-add is two mma.sync, one a half. A matrix of 16-bit floats is loaded from shared
// memory by ldmatrix.x4 (with .trans where its pairs lie across memory's lines), each lane giving
// the address of a line of 16 bytes, where they are aligned to 16 bytes; else, and from global
// memory, value by value. A result is stored value by value. Strides and layouts must be
// constants, as the compiler writes them.

import { CooperativeMatrixLayout, Op } from "../../vulkan/spirv/enums.js";
import { layoutOf } from "./types.js";

const U32 = { "kind": "int", "width": 32, "signed": false };
const U64 = { "kind": "int", "width": 64, "signed": false };
const F32 = { "kind": "float", "width": 32 };
export const USE = { "left": 0, "right": 1, "result": 2 };
const SIZE = 16;

/** The registers of a matrix type a lane holds (writer.js scalarsOf()): see the file's comment. */
export function matrixScalars(type) {
    if (type.rows !== SIZE || type.columns !== SIZE) {
        throw new Error(`SPIR-V to PTX: cooperative matrices of ${SIZE} x ${SIZE} only, not ${type.rows} x ${type.columns}.`);
    }
    if (type.use === USE.result) {
        if (type.component.kind !== "float" || type.component.width !== 32) {
            throw new Error("SPIR-V to PTX: a cooperative matrix's sums are f32.");
        }
        return Array(8).fill(F32);
    }
    if (type.component.kind !== "float" || type.component.width !== 16) {
        throw new Error("SPIR-V to PTX: cooperative matrices of float16 or bfloat16 only.");
    }
    return Array(4).fill(U32);
}

// The lane's registers, made once in the preamble: its index, g, t, and its line and block bits
// for ldmatrix (a lane gives line lane % 8 of sub-matrix lane / 8).
const lanes = new WeakMap();
export function laneOf(w) {
    if (!lanes.has(w)) {
        const lane = w.reg(U32);
        const made = { lane, "g": w.reg(U32), "t": w.reg(U32), "line": w.reg(U32), "low": w.reg(U32), "high": w.reg(U32) };
        w.preamble.push(
            `    mov.u32 ${lane}, %laneid;`,
            `    shr.u32 ${made.g}, ${lane}, 2;`,
            `    and.b32 ${made.t}, ${lane}, 3;`,
            `    and.b32 ${made.line}, ${lane}, 7;`,
            `    bfe.u32 ${made.low}, ${lane}, 3, 1;`,
            `    shr.u32 ${made.high}, ${lane}, 4;`
        );
        lanes.set(w, made);
    }
    return lanes.get(w);
}

// The value (or literal) of a constant operand; an error for any other.
function constantOf(w, id, what) {
    const found = w.module.constants.get(id);
    if (found === undefined || Array.isArray(found.value)) {
        throw new Error(`SPIR-V to PTX: a cooperative matrix's ${what} must be a constant.`);
    }
    return Number(found.value);
}

// An address register of a pointer's space: base + the sum of terms [register, factor].
function addressOf(w, pointer, terms) {
    const wide = pointer.space !== "shared" && pointer.space !== "local";
    let address = pointer.address;
    if (pointer.offset !== 0) {
        const moved = w.reg(wide ? U64 : U32);
        w.emit(`add.${wide ? "u64" : "u32"} ${moved}, ${address}, ${pointer.offset};`);
        address = moved;
    }
    for (const [reg, factor] of terms) {
        const sum = w.reg(wide ? U64 : U32);
        w.emit(wide ? `mad.wide.u32 ${sum}, ${reg}, ${factor}, ${address};` : `mad.lo.u32 ${sum}, ${reg}, ${factor}, ${address};`);
        address = sum;
    }
    return address;
}

// A matrix's layout in memory: the bytes between its lines, a value's bytes, and whether its lines
// are its rows (row-major) or its columns.
function layoutIn(w, pointer, type, layoutId, strideId) {
    const elementBytes = layoutOf(pointer.type).size;
    return {
        "lineBytes": constantOf(w, strideId, "stride") * elementBytes,
        "valueBytes": type.component.width / 8,
        "rowMajor": constantOf(w, layoutId, "layout") === CooperativeMatrixLayout.RowMajorKHR
    };
}

// Value p (0 or 1) of register q of a lane's fragment of a matrix of `use`, as [row, column]
// offsets from the lane's own [g, t] terms: { row: [gFactor, tFactor, constant], column: ... }.
export function placeOf(use, q, p) {
    if (use === USE.left) {
        return { "row": [1, 0, 8 * (q & 1)], "column": [0, 2, 8 * (q >> 1) + p] };
    }
    if (use === USE.right) {
        return { "row": [0, 2, 8 * (q & 1) + p], "column": [1, 0, 8 * (q >> 1)] };
    }
    const j = q & 3;
    return { "row": [1, 0, 8 * (j >> 1)], "column": [0, 2, 8 * (q >> 2) + (j & 1)] };
}

// The bytes of a place's [g, t, constant] terms in memory: rows and columns become lines and
// places in a line by the layout.
function bytesOf(layout, place, k) {
    const [line, along] = layout.rowMajor ? [place.row, place.column] : [place.column, place.row];
    return line[k] * layout.lineBytes + along[k] * layout.valueBytes;
}

// The lane's address of its values of a fragment of `use` (g and t move each alike), to which
// each value adds its constant offset, offsetOf().
function laneAddress(w, pointer, layout, use) {
    const { g, t } = laneOf(w);
    const place = placeOf(use, 0, 0);
    return addressOf(w, pointer, [[g, bytesOf(layout, place, 0)], [t, bytesOf(layout, place, 1)]].filter(([, by]) => by !== 0));
}
const offsetOf = (layout, use, q, p) => bytesOf(layout, placeOf(use, q, p), 2);

// A lane's fragment of a 16-bit matrix by ldmatrix.x4: each lane gives line lane % 8 of sub-matrix
// lane / 8, which covers rows (lane / 8) % 2 and columns lane / 16 of 8 (both of A's and B's
// fragments); transposed where the pairs a register holds lie across lines.
function loadLines(w, pointer, use, layout, regs) {
    const { line, low, high } = laneOf(w);
    const [lineBlock, alongBlock] = layout.rowMajor ? [low, high] : [high, low];
    const address = addressOf(w, pointer, [[line, layout.lineBytes], [lineBlock, 8 * layout.lineBytes], [alongBlock, 8 * layout.valueBytes]]);
    const pairsAlongRows = use === USE.right;
    const trans = pairsAlongRows === layout.rowMajor ? ".trans" : "";
    w.emit(`ldmatrix.sync.aligned.m8n8.x4${trans}.shared.b16 {${regs.join(", ")}}, [${address}];`);
}

function loadMatrix(w, scope, type, pointer, layout) {
    const regs = w.regsOf(type);
    const aligned = (value) => value % 16 === 0;
    if (type.use !== USE.result && pointer.space === "shared" && aligned(layout.lineBytes) && pointer.align >= 16 && aligned(pointer.offset)) {
        loadLines(w, pointer, type.use, layout, regs);
        return { type, regs };
    }
    const { space } = pointer;
    const address = laneAddress(w, pointer, layout, type.use);
    regs.forEach((reg, q) => {
        if (type.use === USE.result) {
            w.emit(`ld.${space}.f32 ${reg}, [${address}+${offsetOf(layout, type.use, q, 0)}];`);
            return;
        }
        const halves = [0, 1].map((p) => {
            const half = w.reg({ "kind": "float", "width": 16 });
            w.emit(`ld.${space}.b16 ${half}, [${address}+${offsetOf(layout, type.use, q, p)}];`);
            return half;
        });
        w.emit(`mov.b32 ${reg}, {${halves.join(", ")}};`);
    });
    return { type, regs };
}

function storeMatrix(w, value, pointer, layout) {
    if (value.type.use !== USE.result) {
        throw new Error("SPIR-V to PTX: only a cooperative matrix of sums is stored.");
    }
    const address = laneAddress(w, pointer, layout, USE.result);
    value.regs.forEach((reg, q) => w.emit(`st.${pointer.space}.f32 [${address}+${offsetOf(layout, USE.result, q, 0)}], ${reg};`));
}

// left x right + result: an mma.sync for each half of 8 columns.
function multiplyAdd(w, type, a, b, c) {
    const component = a.type.component.encoding === 0 ? "bf16" : "f16";
    const regs = w.regsOf(type);
    for (let h = 0; h < 2; h++) {
        const d = regs.slice(4 * h, 4 * h + 4);
        w.emit(`mma.sync.aligned.m16n8k16.row.col.f32.${component}.${component}.f32 {${d.join(", ")}}, {${a.regs.join(", ")}}, {${b.regs[2 * h]}, ${b.regs[2 * h + 1]}}, {${c.regs.slice(4 * h, 4 * h + 4).join(", ")}};`);
    }
    return { type, regs };
}

/** Writes an instruction of cooperative matrices, or a matrix's construction; false for any other. */
export function matrixInstruction(w, scope, { opcode, type, result, operands }) {
    const resultType = type === undefined ? null : w.module.types.get(type);
    switch (opcode) {
        case Op.CooperativeMatrixLoadKHR: {
            const pointer = w.value(scope, operands[0]);
            scope.values.set(result, loadMatrix(w, scope, resultType, pointer, layoutIn(w, pointer, resultType, operands[1], operands[2])));
            return true;
        }
        case Op.CooperativeMatrixStoreKHR: {
            const pointer = w.value(scope, operands[0]);
            const value = w.value(scope, operands[1]);
            storeMatrix(w, value, pointer, layoutIn(w, pointer, value.type, operands[2], operands[3]));
            return true;
        }
        case Op.CooperativeMatrixMulAddKHR:
            scope.values.set(result, multiplyAdd(w, resultType, ...operands.slice(0, 3).map((id) => w.value(scope, id))));
            return true;
        case Op.CompositeConstruct: {
            if (resultType?.kind !== "matrix") {
                return false;
            }
            // A matrix filled with one value: each register of sums it, or pairs of it.
            const [fill] = w.value(scope, operands[0]).regs;
            if (resultType.use === USE.result) {
                scope.values.set(result, { "type": resultType, "regs": Array(8).fill(fill) });
            } else {
                const pair = w.reg(U32);
                w.emit(`mov.b32 ${pair}, {${fill}, ${fill}};`);
                scope.values.set(result, { "type": resultType, "regs": Array(4).fill(pair) });
            }
            return true;
        }
        default:
            return false;
    }
}
