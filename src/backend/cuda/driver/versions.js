// The versions the "cuda" backend works with: the driver's (cuDriverGetVersion(), major * 1000 +
// minor * 10: 13050 is CUDA 13.5), the profile of its functions it takes (functions.js), and the
// newest PTX ISA it compiles. A driver compiles PTX of its own ISA and every older one, and
// refuses a newer one (CUDA_ERROR_UNSUPPORTED_PTX_VERSION): seen on this machine's 13.5 driver,
// which compiled 6.0 to 9.5 and refused 9.6 (docs/plans/2026-12-15-cuda-backend.md).

import { CUDA_13 } from "./functions.js";

// The oldest driver the backend takes: CUDA 12.0 (R525). Drivers of CUDA 12 wait for their profile.
export const FLOOR = 12000;

// The PTX ISA of CUDA releases, from NVIDIA's release notes; between two, the older one's, which
// the newer driver compiles too.
const ISA = [[12000, "8.0"], [12040, "8.4"], [12080, "8.7"], [12090, "8.8"], [13000, "9.0"], [13050, "9.5"]];

/** The newest PTX ISA a driver of `version` compiles, as "major.minor". */
export function isaOf(version) {
    let found = null;
    for (const [since, isa] of ISA) {
        if (version >= since) {
            found = isa;
        }
    }
    return found;
}

/** The CUDA version of a driver's number, for people: 13050 is "13.5". */
export const versionText = (version) => `${Math.floor(version / 1000)}.${(version % 1000) / 10}`;

/**
 * The profile of functions for a driver of `version`: { profile } (the newest profile takes a
 * newer driver), or { missing }, why there is none.
 */
export function profileFor(version) {
    if (version < FLOOR) {
        return { "missing": `its NVIDIA driver is of CUDA ${versionText(version)}, and the backend needs CUDA 13 (a driver of R580 or later)` };
    }
    if (version < 13000) {
        return { "missing": `CUDA 12 drivers are not supported yet (this one is of CUDA ${versionText(version)}): update the driver to R580 or later, or use "vulkan" or "webgpu"` };
    }
    return { "profile": CUDA_13 };
}
