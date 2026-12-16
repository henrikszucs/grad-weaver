// The "cuda" backend's refusals, each through a stand-in of NVIDIA's driver library
// (cuda-stand-in.js): a runtime without an FFI, a system without a driver, a driver that finds no
// GPU, drivers of CUDA 12 and older, a driver that lacks a function, and Kepler GPUs; what a
// driver of CUDA 13 opens; where "auto" takes the backend; and the PTX ISA kernels are written at
// for every GPU from Maxwell to Blackwell. None needs a GPU; the GPU cases are in tests/cuda/.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chooseGpu, describeGpus, takenByAuto } from "../../../src/backend/cuda/device/instance.js";
import { CUDA_13 } from "../../../src/backend/cuda/driver/functions.js";
import { openDriverWith } from "../../../src/backend/cuda/driver/index.js";
import { FLOOR, isaOf } from "../../../src/backend/cuda/driver/versions.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { GTX_780, GTX_980, RTX_3090, standInFfi } from "./cuda-stand-in.js";

test("a runtime without an FFI, or one it may not use, is refused with what it needs", () => {
    assert.match(openDriverWith(null, "win32").missing, /^it needs node:ffi, which Node\.js has from 26\.9 on \(this is \d+\.\d+\.\d+\)$/);
    assert.equal(openDriverWith({ "missing": "Deno is not allowed FFI (--allow-ffi)" }, "win32").missing, "Deno is not allowed FFI (--allow-ffi)");
});

test("a system without NVIDIA's driver, or of a driver library the backend does not know, is refused", () => {
    assert.match(openDriverWith(standInFfi({ "library": false }), "win32").missing, /^there is no NVIDIA driver here \(nvcuda\.dll\): the backend needs NVIDIA's driver of CUDA 13/);
    assert.match(openDriverWith(standInFfi({ "library": false }), "linux").missing, /\(libcuda\.so\.1\): the backend needs NVIDIA's driver of CUDA 13 \(R580 or later: NVIDIA's own, .* not Mesa's nouveau or NVK; in WSL, the Windows driver's, which \/usr\/lib\/wsl\/lib holds\)$/);
    assert.equal(openDriverWith(standInFfi(), "darwin").missing, "NVIDIA's driver has no library the backend knows on darwin");
});

test("a driver that finds no GPU, or does not start, is refused with CUDA's result", () => {
    assert.equal(openDriverWith(standInFfi({ "init": 100 }), "win32").missing, "NVIDIA's driver finds no CUDA GPU here");
    assert.match(openDriverWith(standInFfi({ "init": 100 }), "linux").missing, /no CUDA GPU here \(on Linux, its device files \/dev\/nvidia\* must be open to the user\)$/);
    assert.equal(openDriverWith(standInFfi({ "init": 999 }), "win32").missing, "NVIDIA's driver could not start (CUDA_ERROR_UNKNOWN)");
});

test("drivers of CUDA 12 and older are refused by name, before any function of the profile is asked for", () => {
    for (const [version, refusal] of [[12090, /^CUDA 12 drivers are not supported yet \(this one is of CUDA 12\.9\): update the driver to R580 or later, or use "vulkan" or "webgpu"$/], [12000, /CUDA 12\.0\)/], [11040, /^its NVIDIA driver is of CUDA 11\.4, and the backend needs CUDA 13/]]) {
        const ffi = standInFfi({ version });
        assert.match(openDriverWith(ffi, "win32").missing, refusal, `CUDA ${version}`);
        assert.deepEqual(ffi.opened.map(({ symbols }) => symbols), [["cuInit", "cuDriverGetVersion"]], "only the version asked for");
    }
});

test("a driver of CUDA 13 opens every function of the profile by its symbol; one that lacks a symbol is refused, naming it", () => {
    const ffi = standInFfi({ "version": 13050 });
    const driver = openDriverWith(ffi, "win32");
    assert.equal(driver.missing, undefined);
    assert.equal(driver.version, 13050);
    assert.equal(driver.isa, "9.5");
    assert.equal(driver.library, "nvcuda.dll");
    assert.deepEqual(Object.keys(driver.cu).sort(), Object.keys(CUDA_13).sort());
    assert.deepEqual(ffi.opened[1].symbols.sort(), Object.values(CUDA_13).map(({ symbol }) => symbol).sort());
    assert.equal(openDriverWith(standInFfi({ "version": 14020 }), "linux").isa, "9.5", "a newer driver: the newest profile and ISA the backend knows");
    assert.match(openDriverWith(standInFfi({ "lacking": ["cuGraphInstantiateWithFlags"] }), "win32").missing, /^NVIDIA's driver of CUDA 13\.5 lacks a function the backend calls \(.*cuGraphInstantiateWithFlags\)$/);
});

test("Kepler GPUs are refused by name, Maxwell and newer taken; a GPU is chosen by index or name", () => {
    const gpus = describeGpus(openDriverWith(standInFfi({ "gpus": [GTX_780, GTX_980, RTX_3090] }), "win32"));
    assert.deepEqual(gpus.map(({ name, capability }) => [name, capability]), [[GTX_780.name, [3, 5]], [GTX_980.name, [5, 2]], [RTX_3090.name, [8, 6]]]);
    assert.equal(gpus[2].multiprocessors, 82);
    assert.equal(gpus[2].memory, 24 * 2 ** 30);
    assert.match(gpus[0].uuid, /^GPU-01010101-0101-0101-0101-010101010101$/);
    assert.throws(() => chooseGpu(gpus), /^Error: NVIDIA GeForce GTX 780 is of compute capability 3\.5: the "cuda" backend needs Maxwell \(5\.0\) or newer\.$/);
    assert.equal(chooseGpu(gpus, 1).name, GTX_980.name);
    assert.equal(chooseGpu(gpus, "3090").name, RTX_3090.name);
    assert.throws(() => chooseGpu(gpus, "titan"), /has no GPU named "titan"/);
    assert.throws(() => chooseGpu([]), /NVIDIA's driver finds no CUDA GPU here/);
    assert.throws(() => chooseGpu({ "missing": "there is no NVIDIA driver here" }), /The "cuda" backend cannot run here: there is no NVIDIA driver here/);
});

test("\"auto\" takes the backend on Windows and Linux where the first GPU is Maxwell or newer; not on Kepler", () => {
    const gpusOf = (...list) => describeGpus(openDriverWith(standInFfi({ "gpus": list }), "win32"));
    assert.equal(takenByAuto(gpusOf(RTX_3090), "win32"), true);
    assert.equal(takenByAuto(gpusOf(GTX_980, GTX_780), "win32"), true, "Maxwell first");
    assert.equal(takenByAuto(gpusOf(RTX_3090), "linux"), true, "Linux, measured in WSL");
    assert.equal(takenByAuto(gpusOf(RTX_3090), "darwin"), false, "a system it was not measured on");
    assert.equal(takenByAuto(gpusOf(GTX_780, RTX_3090), "win32"), false, "Kepler first, which the backend would open");
    assert.equal(takenByAuto([], "win32"), false, "no GPU");
    assert.equal(takenByAuto({ "missing": "no driver" }, "win32"), false, "no driver");
});

test("kernels are written at the oldest PTX ISA that has their GPU's target, which a CUDA 12.0 driver compiles up to Hopper", () => {
    const target = { "float64": true, "float16": true, "int16": true, "int8": true, "maxWorkgroups": 65535, "signedZeroInfNanPreserve": { "16": true, "32": true, "64": true }, "denormPreserve": { "16": true, "32": true, "64": true } };
    const source = "@group(0) @binding(0) var<storage, read_write> data: array<f32>;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3u) { data[id.x] = data[id.x] * 2.0; }";
    const words = compileWgsl(source, target).words;
    const floor = Number(isaOf(FLOOR));
    for (const [capability, isa] of [[[5, 0], "7.0"], [[6, 1], "7.0"], [[7, 5], "7.0"], [[8, 0], "7.0"], [[8, 6], "7.1"], [[8, 9], "7.8"], [[9, 0], "7.8"], [[10, 0], "8.6"], [[12, 0], "8.7"]]) {
        const { ptx } = writePtx(words, { capability, "isa": "9.5" });
        assert.ok(ptx.startsWith(`.version ${isa}\n.target sm_${capability.join("")}\n`), `sm_${capability.join("")}: ISA ${isa}`);
        assert.equal(Number(isa) <= floor, capability[0] < 10, `sm_${capability.join("")}: within CUDA 12.0's ISA ${floor} up to Hopper`);
    }
});
