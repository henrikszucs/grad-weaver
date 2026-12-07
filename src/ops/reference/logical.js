// Reference kernels of the ops of ops/definitions/logical.js, whose results are bools (0 or 1). A
// bool is true where it is not 0, as select's condition is.

import { defineReferenceKernel } from "./registry.js";
import { binary, unary } from "./util.js";

defineReferenceKernel("equal", binary((a, b) => (a === b ? 1 : 0)));
defineReferenceKernel("logicalAnd", binary((a, b) => (a !== 0 && b !== 0 ? 1 : 0)));
defineReferenceKernel("logicalOr", binary((a, b) => (a !== 0 || b !== 0 ? 1 : 0)));
defineReferenceKernel("logicalNot", unary((x) => (x === 0 ? 1 : 0)));
defineReferenceKernel("isNaN", unary((x) => (x !== x ? 1 : 0)));
defineReferenceKernel("isFinite", unary((x) => (Number.isFinite(x) ? 1 : 0)));
