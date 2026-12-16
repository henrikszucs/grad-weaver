// How the "cuda" backend holds each dtype: as the "vulkan" backend holds it on a device with every
// optional feature (../vulkan/dtypes.js), each in its own width: float64, float16 and the 8- and
// 16-bit integers too; bool a byte; the narrow floats in float16; the packed integers in int32.
// The two hold them alike so that their kernels can be the same
// (docs/plans/2026-12-15-cuda-backend.md). PTX has every one of these types.

import { layoutOf as layoutOn, nativeDTypes, storageDTypeOf } from "../vulkan/dtypes.js";

// What a "vulkan" device with every optional feature has, which every GPU the backend takes has.
const EVERY = Object.freeze({ "float64": true, "float16": true, "int16": true, "int8": true });

/** The layout of a dtype on the device (../vulkan/dtypes.js layoutOf()), or null where only the host holds it. */
export const layoutOf = (dtype) => layoutOn(dtype, EVERY);

/** The dtype a device stores a dtype in (itself if native), or null where only the host holds it. */
export const storageDType = (dtype) => storageDTypeOf(dtype, EVERY);

/** The dtypes the device calculates in itself; the others are widened to them. */
export const NATIVE_DTYPES = nativeDTypes(EVERY);
