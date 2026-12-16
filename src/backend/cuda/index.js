// The "cuda" backend: runs on an NVIDIA GPU through its driver, reached from JavaScript by the
// runtime's FFI (driver/, ../gpu/ffi.js), with no addon and nothing of the CUDA toolkit: the
// driver compiles the backend's PTX itself. This is the backend module (backend/interface.js);
// the plan is docs/plans/2026-12-15-cuda-backend.md. The device (device/), with its context,
// stream, memory and transfers; and the probe, PTX written by hand (probe.js). It has no kernels
// yet (the plan's step 2), so a step with work runs it on another resource (compile.fallback);
// "auto" passes over it until the plan's step 6.

// The ops must exist before kernels can be registered for them, and the host work of a step
// on this device runs on the "js" backend's kernels.
import "../../ops/definitions/index.js";
import "../js/index.js";
import { CudaDevice } from "./device/index.js";
import { gpuFor, listCudaDevices, listGpus } from "./device/instance.js";
import { openDriver } from "./driver/index.js";
import "./kernels.js";
import { requireCapable } from "./probe.js";

// A PTX ISA, as the "ptx" option gives it: "major.minor".
const ISA = /^(\d+)\.(\d)$/;
const isaNumber = (isa) => Number(isa.replace(".", ""));

export default {
    "name": "cuda",
    "interfaceVersion": 1,
    // True where NVIDIA's driver of CUDA 13 has a GPU here; never for "auto" yet.
    async isAvailable({ auto = false } = {}) {
        if (auto) {
            return false;
        }
        const gpus = await listGpus();
        return Array.isArray(gpus) && gpus.length > 0;
    },
    // The GPUs NVIDIA's driver has here (gw.backend.listDevices()).
    listDevices() {
        return listCudaDevices();
    },
    /**
     * - device:  the GPU: an index into listDevices(), or a name; default: the first
     * - options: { ptx }: the newest PTX ISA its kernels may use ("major.minor", at most the
     *            driver's; default the driver's), as an older driver would take: for tests
     * A device that calculates below what the backend needs is refused (probe.js).
     */
    async createDevice({ resource, device, options = {} }) {
        if (device !== undefined && typeof device !== "number" && typeof device !== "string") {
            throw new TypeError("The \"device\" option of the \"cuda\" backend is the index or the name of a GPU (gw.backend.listDevices(\"cuda\")).");
        }
        const gpu = await gpuFor(device);
        const driver = await openDriver();
        const isa = options?.ptx ?? driver.isa;
        if (typeof isa !== "string" || !ISA.test(isa) || isaNumber(isa) > isaNumber(driver.isa)) {
            throw new TypeError(`The "ptx" option of the "cuda" backend is a PTX ISA, "major.minor", of at most ${driver.isa} (this driver's), not ${JSON.stringify(options.ptx)}.`);
        }
        const created = new CudaDevice({ driver, gpu, resource, isa });
        await requireCapable(created, resource);
        return created;
    }
};
