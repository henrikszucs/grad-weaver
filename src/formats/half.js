// float16's bits as a number, for the readers of files that hold float16 (HDF5, NumPy's,
// TensorFlow.js's), which give them as float32: every float16 is one, exactly.

/** The value of the float16 whose bits are `bits`: subnormals, -0, the infinities and NaN too. */
export function half(bits) {
    const exponent = (bits >> 10) & 0x1f;
    const fraction = bits & 0x3ff;
    const sign = bits & 0x8000 ? -1 : 1;
    if (exponent === 0x1f) {
        return fraction ? NaN : sign * Infinity;
    }
    return sign * (exponent === 0 ? fraction * 2 ** -24 : (1 + fraction / 1024) * 2 ** (exponent - 15));
}
