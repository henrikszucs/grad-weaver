// First part of compiling a step: from the graph to a *program*, a flat list of instructions
// that computes exactly what the step needs. See "Compilation pipeline" in
// docs/plans/2026-11-27-core-architecture.md (steps 1 and 2).
//
// While the program is built (build-program.js), it is simplified. All simplifications are
// exact: the program gives the results of running the graph as it is, value for value, for
// every dtype, including -0 and NaN. One thing is outside that promise: *which* NaN. JavaScript
// does not define the bits of a NaN that a calculation stores in a typed array, so a NaN that an
// op passes on unchanged here (x * 1) may differ in its payload bits from the NaN the
// interpreter calculates. Tensor.bytes() can show that; no value comparison can.
// - Only nodes that the step's fetches and assignments depend on are kept.
// - Duplicate work is merged: two nodes with the same op, attributes and inputs become one
//   (program-builder.js).
// - Work on constants is done now instead of at every step (constant folding, fold.js).
// - Ops that do nothing are removed: x * 1, x / 1, x - 0, a cast to the same dtype, a reshape
//   to the same shape, a transpose that undoes another, -(-x) (simplify.js).
//
// Composite ops (ops/definitions/composite/) that the backend cannot run itself are lowered:
// replaced by their decomposition, op by op, which goes through the same simplifications. The
// interpreter runs the decomposition too, so lowering changes no result. A composite op whose
// inputs are all constants is lowered as well, so that it is folded (lower.js).
//
// A program has
// - values:       [{ kind, shape, dtype, ... }] where kind is "input" (name), "constant" (data),
//                 "variable" (name) or "computed"; shapes may contain BATCH
// - instructions: [{ op, attrs, inputs: [value index], output: value index, scopes }]
// - fetches:      [value index]
// - assigns:      [{ variable, value: value index }]

export { buildProgram, usedInstructions } from "./build-program.js";
