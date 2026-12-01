// The version of the backend interface: what a backend module, its device, and the kernels that
// run on it agree on (see "Backend interface" in docs/plans/2026-11-27-core-architecture.md). The
// built-in backends implement it, and a plugin's kernel declares the version it was written for
// (gw.backend.registerKernel()); the library refuses one written for another, and says why. It is
// raised when the device contract that kernels see changes in a way that breaks them.

export const INTERFACE_VERSION = 1;

/**
 * Throws unless `version` is the backend interface version: what `what` (a backend or a kernel,
 * named) was written for.
 */
export function requireInterfaceVersion(what, version) {
    if (version !== INTERFACE_VERSION) {
        const declared = version === undefined ? "declares no version of the backend interface" : `was written for version ${JSON.stringify(version)} of the backend interface`;
        throw new TypeError(`${what} ${declared}, but this version of GradWeaver implements version ${INTERFACE_VERSION} (gw.backend.interfaceVersion).`);
    }
}
