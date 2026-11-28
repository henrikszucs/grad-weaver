// Promotion: whether two dtypes are one, and the dtype of a result that combines two.

import { KIND_ORDER } from "./build.js";
import { getDType, listDTypes } from "./registry.js";

// A packed dtype takes part in promotion as the native dtype that holds all its values.
function widened(dtype) {
    return dtype.packed ? getDType(dtype.widen) : dtype;
}

/**
 * True if two dtypes are one: the same dtype, or two names of one layout ("fp8_e4m3" and
 * "float8_e4m3_nan"). Values of either are values of the other, in the same host array, so
 * they can be fed, assigned and stacked as each other.
 */
export function sameDType(a, b) {
    const first = getDType(a);
    const second = getDType(b);
    return first === second || (first.layout !== undefined && first.layout === second.layout);
}

/**
 * The dtype of a result that combines two dtypes:
 * - the same dtype twice: that dtype (so arithmetic on a narrow dtype stays narrow); for two
 *   names of one layout, the one defined first, whatever the order of the operands: the
 *   industry name ("fp8_e4m3", not "float8_e4m3_nan");
 * - a packed dtype with anything else: it first widens to float32 (small floats and codebooks)
 *   or to the integer type that holds it;
 * - different kinds: the later kind wins, with its own width (int32 with float32 is float32);
 * - same kind: the wider one;
 * - a signed with an unsigned integer: the smallest signed integer that holds both
 *   (uint8 with int8 is int16), or the widest float if there is none (uint32 with int32).
 */
export function promote(a, b) {
    if (sameDType(a, b)) {
        const [x, y] = [getDType(a).name, getDType(b).name];
        // In the order the dtypes were defined.
        const order = listDTypes();
        return order.indexOf(x) <= order.indexOf(y) ? x : y;
    }
    const first = widened(getDType(a));
    const second = widened(getDType(b));
    const order = KIND_ORDER.indexOf(first.kind) - KIND_ORDER.indexOf(second.kind);
    if (order !== 0) {
        return order > 0 ? first.name : second.name;
    }
    if (first.signed === second.signed) {
        return first.bits >= second.bits ? first.name : second.name;
    }
    const [signed, unsigned] = first.signed ? [first, second] : [second, first];
    if (signed.bits > unsigned.bits) {
        return signed.name;
    }
    const natives = listDTypes().map((name) => getDType(name)).filter((dtype) => !dtype.packed);
    const holdsBoth = natives
        .filter((dtype) => dtype.kind === "int" && dtype.signed && dtype.bits > unsigned.bits)
        .sort((x, y) => x.bits - y.bits)[0];
    const widestFloat = natives.filter((dtype) => dtype.kind === "float").sort((x, y) => y.bits - x.bits)[0];
    return (holdsBoth ?? widestFloat).name;
}
