// Public gw.backend.registerKernel(): a kernel of a plugin (or of the user's own) for an op on a
// backend, which kernel selection then weighs against the built-in ones by cost (see "Kernel
// registry" in docs/plans/2026-11-27-core-architecture.md). It declares the version of the backend
// interface it was written for (interface.js), since what a kernel sees of a device belongs to
// that interface: a kernel for another version is refused, with the reason. The device contracts
// of version 1 are described in the declarations (backend.KernelInstance).

import { getOp } from "../ops/registry.js";
import { INTERFACE_VERSION, requireInterfaceVersion } from "./interface.js";
import { registerKernel as registerInternal } from "./kernels.js";
import { kernelBackends } from "./registry.js";

export { INTERFACE_VERSION as interfaceVersion };

// What a definition may hold.
const FIELDS = ["op", "backend", "name", "version", "interfaceVersion", "dtypes", "requires", "supports", "cost", "create"];

/** Registers a kernel. See the declarations (backend.KernelDefinition) for its fields. */
export function registerKernel(definition) {
    if (definition === null || typeof definition !== "object") {
        throw new TypeError("backend.registerKernel() takes a kernel's definition, an object.");
    }
    const { name, op, backend, interfaceVersion, dtypes } = definition;
    const label = `Kernel "${String(name)}"`;
    for (const field of Object.keys(definition)) {
        if (!FIELDS.includes(field)) {
            throw new TypeError(`${label}: unknown field "${field}". A kernel's definition has ${FIELDS.join(", ")}.`);
        }
    }
    requireInterfaceVersion(label, interfaceVersion);
    if (!kernelBackends().includes(backend)) {
        throw new TypeError(`${label}: there is no backend "${String(backend)}" that runs kernels in this version of GradWeaver; there are ${kernelBackends().map((name) => `"${name}"`).join(", ")}.`);
    }
    // An unknown op is reported by name.
    getOp(op);
    if (dtypes !== undefined && !(Array.isArray(dtypes) && dtypes.every((dtype) => typeof dtype === "string"))) {
        throw new TypeError(`${label}: "dtypes" must be an array of dtype names.`);
    }
    registerInternal(Object.fromEntries(Object.entries(definition).filter(([field]) => field !== "interfaceVersion")));
}
