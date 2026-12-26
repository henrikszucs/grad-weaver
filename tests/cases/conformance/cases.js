// The conformance cases of every op (see build.js for a case's form): made from the definition
// for the element-wise ops (elementwise.js), and written for the others, a family a file. Free of
// Node, so that the GPU pages run the same ones.

import { castCases, elementwiseCases } from "./elementwise.js";
import { INDEXING_CASES } from "./indexing.js";
import { PRODUCT_CASES } from "./products.js";
import { REDUCTION_CASES } from "./reductions.js";
import { SEQUENCE_CASES } from "./sequences.js";
import { SHAPE_CASES } from "./shapes.js";
import { SORTING_CASES } from "./sorting.js";

// Ops the sweep does not run alone, and why.
export const EXEMPT = Object.freeze({
    "input": "every case feeds its inputs through it",
    "constant": "every scalar of a case is one, and constants are folded before kernels run",
    "read": "a variable's read is checked by the training tests, which compare whole steps",
    "assign": "as read"
});

// The cases written for an op, by name; the element-wise ops without any get theirs made.
const WRITTEN = new Map([
    ["cast", castCases()],
    ...SHAPE_CASES,
    ...REDUCTION_CASES,
    ...PRODUCT_CASES,
    ...SEQUENCE_CASES,
    ...INDEXING_CASES,
    ...SORTING_CASES
]);

/**
 * The cases of an op (its definition from the registry), or null for an exempt one. An op that
 * is neither element-wise nor has cases written has none: the test that every op has cases
 * fails for it, so that a new op gets cases.
 */
export function casesOf(op) {
    if (Object.hasOwn(EXEMPT, op.name)) {
        return null;
    }
    if (WRITTEN.has(op.name)) {
        return WRITTEN.get(op.name);
    }
    return op.elementwise ? elementwiseCases(op) : [];
}
