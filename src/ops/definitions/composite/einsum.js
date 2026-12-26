// einsum: the products and sums of one or two operands that an equation names, as torch.einsum and
// ONNX's Einsum read it ("bhqd,bhkd->bhqk"), for the products that are a matmul after transposes.
// Of two operands, the letters of both and of the result are batches, of both alone summed, of one
// and the result its rows or columns: each operand moved to [batches, rows, sums] and [batches,
// sums, columns], made three-dimensional, multiplied, and the result moved to the equation's
// order. Of one operand, a transpose, its letters missing from the result summed. "..." stands for
// the axes the letters leave, aligned from the last; without "->", the result is "..." and then
// the letters named once, in alphabetical order (capitals first), as PyTorch has it. Refused by
// name: a letter twice in one operand (a diagonal), a letter of one operand alone summed beside a
// second operand, sizes of a letter that differ (PyTorch broadcasts a size of 1; this does not),
// and more than two operands.

import { batchCount, batchFactor, batchTimes, isBatch } from "../../../core/graph/batch.js";
import { formatDimension, formatShape, sameShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { arithmetic, arithmeticOf } from "../rules.js";

const LETTERS = /^[A-Za-z]*$/;

// The equation's terms as lists of labels: its letters, and "..." made labels of its own (".0",
// ".1", ...), as many as the widest operand's ellipsis takes, each operand's aligned from the last.
// Returns { terms, output, sizes } (sizes: label to size), or throws what is wrong.
function parse(equation, shapes) {
    const fail = (why) => new RangeError(`einsum ${why} ("${equation}").`);
    if (shapes.length > 2) {
        throw fail(`multiplies one or two operands, not ${shapes.length}`);
    }
    const [left, given, ...more] = equation.replaceAll(" ", "").split("->");
    const inputs = left.split(",");
    if (more.length > 0 || [...inputs, given ?? ""].some((term) => term.split("...").length > 2 || !term.split("...").every((part) => LETTERS.test(part)))) {
        throw fail("needs terms of letters and at most one \"...\" each, and one \"->\" at most");
    }
    if (inputs.length !== shapes.length) {
        throw fail(`names ${inputs.length} operand(s), but got ${shapes.length}`);
    }
    const lettersOf = (term) => term.replace("...", "").length;
    const spans = inputs.map((term, index) => {
        const span = shapes[index].length - lettersOf(term);
        if (term.includes("...") ? span < 0 : span !== 0) {
            throw fail(`names ${lettersOf(term)} axes of operand ${index + 1}, which has ${shapes[index].length} (${formatShape(shapes[index])})`);
        }
        return term.includes("...") ? span : 0;
    });
    const widest = Math.max(0, ...spans);
    const ellipsis = Array.from({ "length": widest }, (_, index) => `.${index}`);
    const expand = (term, span) => {
        const [before, after = ""] = term.split("...");
        return [...before, ...(term.includes("...") ? ellipsis.slice(widest - span) : []), ...after];
    };
    const terms = inputs.map((term, index) => expand(term, spans[index]));
    if (terms.some((term) => new Set(term).size !== term.length)) {
        throw fail("takes a diagonal: a letter twice in one operand");
    }
    const named = terms.flat();
    const output = given === undefined
        ? [...ellipsis, ...[...new Set(named)].filter((label) => !label.startsWith(".") && named.filter((each) => each === label).length === 1).sort()]
        : expand(given, widest);
    if (new Set(output).size !== output.length || output.some((label) => !named.includes(label))) {
        throw fail("names a letter of the result twice, or one that no operand has");
    }
    const sizes = new Map();
    terms.forEach((term, index) => term.forEach((label, axis) => {
        const size = shapes[index][axis];
        if (sizes.has(label) && sizes.get(label) !== size) {
            const name = label.startsWith(".") ? "an axis of \"...\"" : `the letter "${label}"`;
            throw fail(`has ${name} of size ${formatDimension(sizes.get(label))} and ${formatDimension(size)}, which it does not broadcast`);
        }
        sizes.set(label, size);
    }));
    return { terms, output, sizes };
}

// Of two operands' labels: the batches (of both and the result), the rows (of the first alone),
// the sums (of both alone) and the columns (of the second alone), each with a label of the batch
// dimension first, so that reshape can merge it with those behind it.
function groupsOf([a, b], output, sizes, equation) {
    if ([...a, ...b].some((label) => !output.includes(label) && !(a.includes(label) && b.includes(label)))) {
        throw new RangeError(`einsum sums a letter of one operand alone ("${equation}"), where products after transposes are computed.`);
    }
    const batchFirst = (labels) => [...labels.filter((label) => isBatch(sizes.get(label))), ...labels.filter((label) => !isBatch(sizes.get(label)))];
    const groups = {
        "batches": batchFirst(output.filter((label) => a.includes(label) && b.includes(label))),
        "rows": batchFirst(a.filter((label) => !b.includes(label))),
        "sums": batchFirst(a.filter((label) => b.includes(label) && !output.includes(label))),
        "columns": batchFirst(b.filter((label) => !a.includes(label)))
    };
    // A multiple of the batch dimension holds whole samples: none merged with a size of 0.
    if (Object.values(groups).some((labels) => labels.some((label) => isBatch(sizes.get(label))) && labels.some((label) => sizes.get(label) === 0))) {
        throw new RangeError(`einsum cannot merge the batch dimension with an axis of size 0 ("${equation}").`);
    }
    return groups;
}

// The product of sizes, one of which may be the batch dimension: a number, or a multiple of it.
function merged(sizes) {
    const batch = sizes.find(isBatch);
    const rest = sizes.filter((size) => !isBatch(size)).reduce((product, size) => product * size, 1);
    return batch === undefined ? rest : batchTimes(batchFactor(batch) * rest);
}

/**
 * einsum(equation, a, b?) in the op builder (core/graph/builder.js), as torch.einsum takes it:
 * a variadic op of one or two operands. A float result sums as matmul's does (in float64, rounded
 * once), and has matmul's dtype (reduceSum's of one operand).
 */
defineOp({
    "name": "einsum",
    "inputs": ["operands"],
    "variadic": true,
    "attrs": { "equation": { "type": "string" } },
    "args": ["equation"],
    "shape": (shapes, { equation }) => {
        const { terms, output, sizes } = parse(equation, shapes);
        if (terms.length === 2) {
            groupsOf(terms, output, sizes, equation);
        }
        const result = output.map((label) => sizes.get(label));
        if (batchCount(result) > 1) {
            throw new RangeError(`einsum would give a result with two batch dimensions, ${formatShape(result)} ("${equation}").`);
        }
        return result;
    },
    "dtype": (dtypes) => (dtypes.length === 2 ? arithmetic(dtypes[0], dtypes[1]) : arithmeticOf(dtypes)),
    "decompose": (ops, operands, { equation }) => {
        const { terms, output, sizes } = parse(equation, operands.map((operand) => operand.shape));
        const moved = (x, from, to) => {
            const axes = to.map((label) => from.indexOf(label));
            return axes.every((axis, index) => axis === index) ? x : ops.transpose(x, axes);
        };
        const reshaped = (x, shape) => (sameShape(x.shape, shape) ? x : ops.reshape(x, shape));
        const shapeOf = (labels) => labels.map((label) => sizes.get(label));
        if (operands.length === 1) {
            const [term] = terms;
            const summed = term.filter((label) => !output.includes(label));
            const reduced = summed.length === 0 ? operands[0] : ops.reduceSum(operands[0], summed.map((label) => term.indexOf(label)), false);
            const result = moved(reduced, term.filter((label) => output.includes(label)), output);
            // A transpose of bools keeps them: the result is int32 (arithmeticOf).
            const dtype = arithmeticOf([operands[0].dtype]);
            return result.dtype === dtype ? result : ops.cast(result, dtype);
        }
        const { batches, rows, sums, columns } = groupsOf(terms, output, sizes, equation);
        // matmul takes no batch dimension as its second matrix's columns: then the operands swap
        // places, the same products summed in the same order.
        const swap = columns.some((label) => isBatch(sizes.get(label)));
        const [first, second] = swap ? [operands[1], operands[0]] : operands;
        const [firstTerm, secondTerm] = swap ? [terms[1], terms[0]] : terms;
        const [left, right] = swap ? [columns, rows] : [rows, columns];
        const lead = batches.length > 0 ? [merged(shapeOf(batches))] : [];
        const a = reshaped(moved(first, firstTerm, [...batches, ...left, ...sums]), [...lead, merged(shapeOf(left)), merged(shapeOf(sums))]);
        const b = reshaped(moved(second, secondTerm, [...batches, ...sums, ...right]), [...lead, merged(shapeOf(sums)), merged(shapeOf(right))]);
        const product = reshaped(ops.matmul(a, b), shapeOf([...batches, ...left, ...right]));
        return moved(product, [...batches, ...left, ...right], output);
    }
});
