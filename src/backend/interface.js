// The version of the backend interface: what a backend module, its device, and the kernels that
// run on it agree on (see "Backend interface" in docs/plans/2026-11-27-core-architecture.md). The
// built-in backends implement it, and a plugin's kernel declares the version it was written for
// (gw.backend.registerKernel()); the library refuses one written for another, and says why. It is
// raised when the device contract that kernels see changes in a way that breaks them.

export const INTERFACE_VERSION = 1;

// What the library expects of a backend and its device at this version: the contract a new
// backend (WebGL, say) implements.
//
// A backend module, listed in registry.js: { name, interfaceVersion, isAvailable({ auto })
// resolving to true where this runtime can use it (`auto` is true when "auto" asks, which a
// backend can refuse where another is faster, as WebGL on a software renderer does),
// createDevice({ resource, device, options }) resolving to its device, and runsKernels: false
// where it runs no kernels here (as "remote") }; a GPU backend also has listDevices(), resolving
// to the GPUs `device` chooses from (backend/devices.js), and its device a `name`.
//
// Every device:
// - hostMemory: true if its buffers are host memory, which kernels read as typed arrays ("js",
//   "wasm"); false if it has memory of its own, reached with read() and write(), whose steps'
//   runs return Promises (a GPU; "remote").
// - features: a Set of the optional features kernels may require (such as "shader-f16"); dtypes:
//   the dtypes it calculates in itself (undefined: every one); threads: a CPU's computing threads.
// - alive: false once it was removed or lost, and then optionally `reason`, why (a
//   ResourceLostError says it); destroy() frees everything.
// - allocate(bytes) gives a buffer, counted in gw.memory(), or throws OutOfMemoryError;
//   free(buffer).
//
// A device of host memory also has arrayOf(buffer, type, length), the typed array over a buffer,
// and `asynchronous`, true where a step's run returns a Promise (threads on a page's main thread).
// It holds every dtype, in the dtype's host array, so it has none of what follows.
// One whose memory is a region that can grow, or several ("wasm"), adds contains(array), whether
// an array is in it; `generation`, raised each time it grows (arrays over it are made again);
// settle(), called before a step runs, for what it put off while one ran (growing a memory); and
// holdsVariables, which keeps a model's variables in it.
//
// A device with memory of its own also has byteLength(dtype,
// count), the bytes `count` values of `dtype` take there; allocatedBytes(buffer), what a buffer
// really takes (a dataset's cache counts it); canStore(dtype), false for a dtype it cannot hold
// exactly, whose work placement puts on the host (core/compiler/placement.js); and
// write(buffer, data, dtype), copy(from, to, bytes,
// fromOffset, toOffset) (offsets in bytes, of whole values; 0 by default),
// read(buffer, dtype, count, codes), which resolves to the values once the work recorded so far
// has run (with `codes`, those of a packed dtype that it stores as itself, storageDType(), resolve
// to its codes as the host packs them, bytes() of a tensor, its NaNs the format's quiet NaN),
// submit(), which sends that work and resolves once it is checked for errors and every read has
// its values (without a read, that can be before the device has run it), and maxBindings, the
// buffers one kernel may take (fused groups are split to it). Optional: abandon(reason), which
// gives up unsent the work recorded since the last submit; storageDType(dtype), the dtype its
// buffers hold a dtype's values in; holdsFor(instruction, program), true where it holds for an
// instruction values of a dtype it does not store, which placement then puts on it (int32 as
// indices on "webgl"; core/runtime/executable/sides.js); compiled(), which resolves once the kernels' code made so far
// is compiled; inPlace: false where a kernel cannot write the memory it reads (WebGL), so
// that assignments are not made in place (core/runtime/executable/in-place.js); where its
// memory is typed (WebGL), allocate(bytes, layout), which makes a kernel's scratch memory in the
// layout its KernelInstance asks for (scratchLayout); and allocateScratch(requests), which makes
// the scratch memory of a plan's kernels at once ([{ byteLength, layout }] -> { buffers, owned,
// bytes }), shared among them where it can be, since they run one after another (WebGL).
//
// What kernels see of a device is in KernelInstance (src/types/backend.d.ts), by backend.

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
