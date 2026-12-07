// Reference kernels of the element-wise ops of ops/definitions/math.js: Math's functions where it
// has them, the others from functions.js. Each calculates in doubles on the values as stored, and
// the result is rounded to its dtype once, as it is stored.

import { defineReferenceKernel } from "./registry.js";
import { erf, remainder, roundEven } from "./functions.js";
import { binary, unary } from "./util.js";

defineReferenceKernel("pow", binary(Math.pow));
defineReferenceKernel("sin", unary(Math.sin));
defineReferenceKernel("cos", unary(Math.cos));
defineReferenceKernel("floor", unary(Math.floor));
defineReferenceKernel("ceil", unary(Math.ceil));
defineReferenceKernel("round", unary(roundEven));
defineReferenceKernel("sign", unary(Math.sign));
defineReferenceKernel("mod", binary(remainder));
defineReferenceKernel("erf", unary(erf));
defineReferenceKernel("log1p", unary(Math.log1p));
defineReferenceKernel("expm1", unary(Math.expm1));
