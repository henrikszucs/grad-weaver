// The rule that the "js" kernels of composite ops follow, and compositeKernel(), which registers
// such a kernel. The reference of a composite op is its decomposition, so a kernel does its
// arithmetic, in the same order: it rounds to the dtype where the decomposition stores a value
// (Math.fround for float32), and adds the elements of each sum in the order the reference
// reduceSum and reduceMean add them, in double precision. That keeps compiled steps bit-for-bit
// equal to the interpreter, while a kernel needs no buffer of the size of its input on the way.

import { registerKernel } from "../../kernels.js";

// They handle float32 and float64, with inputs of the dtypes that the op's `kernelInputs`
// accepts (by default, every input has the result's dtype). Elsewhere the compiler lowers the
// op to its decomposition (see core/runtime/executable/sides.js).
const DTYPES = ["float32", "float64"];

// What storing a value of the dtype does to a number.
const roundingOf = (dtype) => (dtype === "float32" ? Math.fround : (value) => value);

// Registers the kernel `name` of the composite op `op`: run(inputs, output, attrs, round, device)
// writes the result into output.data and returns it, with `round` doing what storing a value does.
export function compositeKernel(op, name, run) {
    registerKernel({
        op,
        "backend": "js",
        name,
        "dtypes": DTYPES,
        "cost": () => 0.25,
        "create": (node, device) => {
            const round = roundingOf(node.output.dtype);
            return { "run": (inputs, output) => run(inputs, output, node.attrs, round, device) };
        }
    });
}
