// Data types (see "Data types" in docs/plans/2026-11-27-core-architecture.md): the registry,
// promotion and casting. Native dtypes have a typed array (float32, int8, ..., and bool, stored as
// 0 or 1); packed dtypes have 1 to 32 bits per element and no typed array: floats of any layout,
// integers of any width and codebooks, coded by core/packed/. 64-bit integers are not supported:
// kernels cannot mix their BigInts with numbers. Every function that takes a dtype accepts its name
// or an object with a `name`.

// The built-in dtypes, registered as this component loads, and so before any other.
import "./builtin.js";

export { codebookBits } from "./build.js";
export { promote, sameDType } from "./promote.js";
export { defineDType, getDType, hasDType, inferDType, listDTypes } from "./registry.js";
export { isScaledWeight, scaledProblem } from "./scaled.js";
export { castValues, integerRange, isTypedArray, numberArrayType, requireNumbers, valuesFrom } from "./values.js";
