// The built-in dtypes: the native ones, then the industry's packed formats. They are registered
// as the dtype component loads (index.js), before any other, so listDTypes() lists them first
// and promote() prefers their names ("fp8_e4m3" over "float8_e4m3_nan").

import { defineDType } from "./registry.js";

// --- Native dtypes ----------------------------------------------------------------------------

// Float16Array is recent (Node 24, current browsers); without it, float16 is not available.
if (typeof Float16Array === "function") {
    defineDType({ "name": "float16", "kind": "float", "bits": 16, "array": Float16Array, "infer": true });
}
defineDType({ "name": "float32", "kind": "float", "bits": 32, "array": Float32Array, "infer": true });
defineDType({ "name": "float64", "kind": "float", "bits": 64, "array": Float64Array, "infer": true });

defineDType({ "name": "int8", "kind": "int", "bits": 8, "array": Int8Array, "infer": true });
defineDType({ "name": "int16", "kind": "int", "bits": 16, "array": Int16Array, "infer": true });
defineDType({ "name": "int32", "kind": "int", "bits": 32, "array": Int32Array, "infer": true });
defineDType({ "name": "uint8", "kind": "int", "bits": 8, "signed": false, "array": Uint8Array, "infer": true });
defineDType({ "name": "uint16", "kind": "int", "bits": 16, "signed": false, "array": Uint16Array, "infer": true });
defineDType({ "name": "uint32", "kind": "int", "bits": 32, "signed": false, "array": Uint32Array, "infer": true });

// One byte per value, 0 or 1. Stored in a Uint8Array, but never inferred from one.
defineDType({ "name": "bool", "kind": "bool", "bits": 8, "array": Uint8Array });

// --- Packed dtypes ----------------------------------------------------------------------------

// The industry formats have short names of their own. They are also reachable by layout:
// fp4_e2m1 is float4_e2m1, fp8_e4m3 is float8_e4m3_nan and fp8_e5m2 is float8_e5m2_ieee. Both
// names stay valid and a tensor keeps the one it was given; sameDType() and promote() know that
// they are one layout. bfloat16's layout name, float16_e8m7_ieee, is bfloat16 itself (registry.js),
// as the native floats' are: rules that name bfloat16 hold for it.

// 4-bit float of the OCP Microscaling (MX) formats: +-{0, 0.5, 1, 1.5, 2, 3, 4, 6}.
defineDType({ "name": "fp4_e2m1", "format": { "exponentBits": 2, "mantissaBits": 1 } });
// 8-bit floats of the OCP FP8 formats. E4M3: more precision, largest value 448.
defineDType({ "name": "fp8_e4m3", "format": { "exponentBits": 4, "mantissaBits": 3, "nan": true } });
// E5M2: more range (largest value 57344), with infinity.
defineDType({ "name": "fp8_e5m2", "format": { "exponentBits": 5, "mantissaBits": 2, "infinity": true, "nan": true } });
// The upper 16 bits of a float32: float32's range with 8 bits of precision.
defineDType({ "name": "bfloat16", "format": { "exponentBits": 8, "mantissaBits": 7, "infinity": true, "nan": true } });

defineDType({ "name": "int4", "kind": "int", "bits": 4 });
defineDType({ "name": "uint4", "kind": "int", "bits": 4, "signed": false });
