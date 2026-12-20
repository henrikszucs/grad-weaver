// The "cuda" backend: runs on an NVIDIA GPU through its driver, reached from JavaScript by the
// runtime's FFI (driver/, ../gpu/ffi.js), with no addon and nothing of the CUDA toolkit: the
// driver compiles the backend's PTX itself. This is the backend module (backend/interface.js);
// the plan is docs/plans/2026-12-15-cuda-backend.md, and how it is built docs/architecture/cuda.md.
// The device (device/), with its context, stream, launches, memory and transfers; the kernels,
// "vulkan"'s written as PTX (kernels.js, ptx/); and the probe, PTX written by hand (probe.js).
// "auto" takes it first on Windows and Linux (takenByAuto() of device/instance.js).

// The ops must exist before kernels can be registered for them, and the host work of a step
// on this device runs on the "js" backend's kernels.
import "../../ops/definitions/index.js";
import "../js/index.js";
import { ResourceLostError } from "../../errors.js";
import { lostInProcess } from "./device/context.js";
import { CudaDevice } from "./device/index.js";
import { packedVariables } from "../vulkan/device/packed.js";
import { gpuFor, listCudaDevices, listGpus, takenByAuto } from "./device/instance.js";
import { openDriver } from "./driver/index.js";
import "./kernels.js";
import { requireCapable } from "./probe.js";

// A PTX ISA, as the "ptx" option gives it: "major.minor".
const ISA = /^(\d+)\.(\d)$/;
const isaNumber = (isa) => Number(isa.replace(".", ""));

export default {
    "name": "cuda",
    "interfaceVersion": 1,
    // True where NVIDIA's driver of CUDA 13 has a GPU here; for "auto", where it takes the GPU on
    // this system (takenByAuto()), and the process can still use CUDA (device/context.js): a
    // resource asked of "cuda" by name is refused with the reason, and "auto" passes over it.
    async isAvailable({ auto = false } = {}) {
        const gpus = await listGpus();
        if (auto) {
            return lostInProcess() === null && takenByAuto(gpus, globalThis.process?.platform);
        }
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
     * A device that calculates below what the backend needs is refused (probe.js); and every
     * device, with a ResourceLostError, once CUDA has reported a fault in the process.
     */
    async createDevice({ resource, device, options = {} }) {
        if (lostInProcess() !== null) {
            throw new ResourceLostError(resource, lostInProcess());
        }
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
        // A quantized file's int4 codes in 4 bits (step 10 of the hardening plan).
        created.packed = packedVariables(created);
        return created;
    }
};
