# Plan: Choosing a GPU

**Status:** implemented (2026-12-02), both steps: the rest of Phase 2 of [2026-11-27-desktop-gpu-acceleration.md](../2026-11-27-desktop-gpu-acceleration.md#phase-2-webgpu-on-the-desktop) but Linux, which asks to "map `ResourceOptions.device` to Dawn's `adapter=` option or to `powerPreference`", and the `device` option of the WebGL backends.
**Date:** 2026-12-02

## Goal

A resource's `device` option, declared as "GPU index or adapter name" and so far "not implemented yet" for `"webgpu"` and WebGL, chooses which GPU a resource runs on, and a new function says which there are:

```js
const gpus = await gw.backend.listDevices("webgpu");
// [{ index: 0, name: "nvidia-geforce-gtx-1660-ti", vendor: "nvidia", powerPreference: "high-performance" },
//  { index: 1, name: "amd-radeon-tm-rx-vega-10-graphics", vendor: "amd", powerPreference: "low-power" }]
const amd = await gw.backend.addResource({ "backend": "webgpu", "device": "amd" });   // or "device": 1
gw.backend.listResources().find((resource) => resource.id === amd).device;   // "amd-radeon-tm-rx-vega-10-graphics"
```

## What the runtimes offer

Measured on a Windows laptop with two GPUs, an NVIDIA GeForce GTX 1660 Ti and an integrated AMD Radeon RX Vega 10, 2026-12-02:

- **Node, Dawn (the `webgpu` package):** `requestAdapter({ powerPreference })` gives the NVIDIA for `"high-performance"` (and by default) and the AMD for `"low-power"`; `adapter.info` names each (`vendor` "nvidia", `device` "nvidia-geforce-gtx-1660-ti"). `create(["adapter=<name>"])` makes a WebGPU instance whose adapter is the GPU of that name, which Dawn matches case-sensitively ("AMD" works, "nvidia" does not), any GPU, not only the two the preferences reach; a name that matches none fails, listing the adapters in the error's text. There is no other way to list them.
- **Browsers:** WebGPU and WebGL take only a power preference, and Edge used the AMD for every preference, both for WebGPU and for WebGL: Windows chooses the browser's GPU. A WebGL renderer names its GPU (`WEBGL_debug_renderer_info`); a WebGPU adapter gives `vendor` and `architecture`, and often no `device`.

So until now the WebGPU tests in Node ran on the NVIDIA (the default), and the browser tests on the AMD.

## Design

- **`gw.backend.listDevices(backend)`** resolves to the GPUs a backend can tell apart here, in order: `{ index, name, vendor, powerPreference }`. A backend module may have `listDevices()`; for one without (the CPU backends, `"remote"`), an unknown backend, or one that is not available, the list is empty. `"webgpu"` asks for an adapter with each power preference, high-performance first, and keeps the distinct ones (by vendor, architecture, device and description); its name is the adapter's `device`, or its description, vendor and architecture where the runtime gives no `device`. WebGL opens a context with each preference and names it by its renderer.
- **`device`** is an index into that list, or a name. A name matches a listed GPU whose name or vendor holds it, compared without case, spaces or punctuation ("AMD Radeon", "amd", "vega-10"); a name that matches several is an error that lists them. In Node, a name that matches no listed GPU goes to Dawn's `adapter=` option, so any GPU Dawn sees can be named. An index out of the list, or a name that matches nothing, rejects with the list in the error.
- **WebGL** passes the chosen GPU's power preference to `getContext()`: a request that the browser may ignore, as Edge does on Windows.
- **The CPU backends** keep ignoring `device`.
- **`ResourceInfo.device`**: the name of the GPU a resource runs on (`listResources()`).

## Steps

1. `listDevices()`, `device` and `ResourceInfo.device` for `"webgpu"`, `"webgl2"` and `"webgl"`; the declarations, the README and the docs. Done.
2. Tests: a WebGPU case that lists the GPUs and trains on each (by index and by name) as on the CPU, which runs in Node on every adapter and in browsers on theirs; a WebGL case likewise; the errors; Node's empty lists. Phase 2's status: AMD on Windows done. Done: in Node both GPUs train a Dense and a convolutional network as the CPU does (the AMD for the first time in the tests), and Dawn's `adapter=` reaches by name an adapter that the power preferences do not ("Microsoft Basic Render Driver", the software one); in Edge, Firefox and WebKit, each lists one GPU.

## Decisions

Made on 2026-12-02:

1. **`device` is an index or a name from `listDevices()`**, rather than a power preference only (two GPUs at most, and a change of the declared type) or names in Node only (nothing in browsers, no index).
2. **WebGL takes `device` as a power preference**, as WebGL can only request one.
3. **The WebGPU cases keep running on the default GPU; a few (a model, a CNN, the option itself) also run on every other GPU listed**, rather than every case on every GPU, which would double the time of the WebGPU tests here.
