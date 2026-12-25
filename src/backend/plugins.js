// Public gw.backend.registerKernel(): a kernel of a plugin (or of the user's own) for an op on a
// backend, which kernel selection then weighs against the built-in ones by cost (see "Kernel
// registry" in docs/plans/2026-11-27-core-architecture.md). It declares the version of the backend
// interface it was written for (interface.js), since what a kernel sees of a device belongs to
// that interface: a kernel for another version is refused, with the reason. The device contracts
// of version 1 are described in the declarations (backend.KernelInstance).

import { hasDType } from "../core/dtype/index.js";
import { getOp } from "../ops/registry.js";
import { INTERFACE_VERSION, requireInterfaceVersion } from "./interface.js";
import { registerKernel as registerInternal } from "./kernels.js";
import { kernelBackends } from "./registry.js";

export { INTERFACE_VERSION as interfaceVersion };

// What a definition may hold.
const FIELDS = ["op", "backend", "name", "version", "interfaceVersion", "dtypes", "requires", "supports", "cost", "create"];

// The roles of a dtype entry (backend/kernel-dtypes.js).
const ROLES = ["storage", "compute", "accumulate"];

// True for a dtype, by name or gw.dtypes object.
const isDType = (dtype) => (typeof dtype === "string" || (dtype !== null && typeof dtype === "object")) && hasDType(dtype);

// Checks an entry of a kernel's `dtypes`: a dtype, or { storage, compute, accumulate } of dtypes,
// storage given.
function checkEntry(entry, label) {
    if (isDType(entry)) {
        return;
    }
    if (entry === null || typeof entry !== "object" || !Object.hasOwn(entry, "storage")) {
        throw new TypeError(`${label}: ${typeof entry === "string" ? `"${entry}"` : String(entry)} in "dtypes" is neither a dtype nor an entry with a "storage" dtype.`);
    }
    for (const [role, dtype] of Object.entries(entry)) {
        if (!ROLES.includes(role)) {
            throw new TypeError(`${label}: an entry of "dtypes" has ${ROLES.map((name) => `"${name}"`).join(", ")}, not "${role}".`);
        }
        if (!isDType(dtype) && !(role !== "storage" && dtype === undefined)) {
            throw new TypeError(`${label}: the "${role}" dtype of an entry of "dtypes", ${typeof dtype === "string" ? `"${dtype}"` : String(dtype)}, is not a dtype.`);
        }
    }
}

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
    const { requires } = definition;
    if (requires !== undefined && !(Array.isArray(requires) && requires.every((feature) => typeof feature === "string" && feature !== ""))) {
        throw new TypeError(`${label}: "requires" must be an array of the names of device features.`);
    }
    if (dtypes !== undefined && typeof dtypes !== "function") {
        if (!Array.isArray(dtypes)) {
            throw new TypeError(`${label}: "dtypes" must be an array of dtypes and entries ({ storage, compute, accumulate }), or a function of a dtype's name that returns one of those or null.`);
        }
        dtypes.forEach((entry) => checkEntry(entry, label));
    }
    registerInternal(Object.fromEntries(Object.entries(definition).filter(([field]) => field !== "interfaceVersion")));
}
