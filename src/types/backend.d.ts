// The `backend` namespace: adding, listing and removing compute resources, the kernels of plugins,
// and the channels through which another GradWeaver instance uses this one's resources.

import { ops } from "./ops.js";
import { DType, DTypeLike, TypedArray } from "./shared.js";

export namespace backend {
    /**
     * Name of a backend. "js" is the CPU backend and always available; "wasm" is the CPU in
     * WebAssembly. "webgpu", "webgl2" (WebGL 2), "webgl" (WebGL 1), "vulkan" (in Node.js 26.9 or
     * later, Deno with --allow-ffi and Bun, through their FFIs) and "cuda" (NVIDIA's GPUs, Maxwell
     * and newer, through the driver of CUDA 13 alone, by the same FFIs; tested on Windows) run on a
     * GPU through the API of that name.
     * "remote" is a resource of another GradWeaver instance (distributed computing).
     * The browser build ("gradweaver/browser", dist/gradweaver.browser.mjs) has every backend but
     * "vulkan" and "cuda", whose names it keeps: they are never available there, `addResource()`
     * refuses them, and `registerKernel()` takes kernels for them.
     */
    export type BackendName = "js" | "wasm" | "webgpu" | "webgl2" | "webgl" | "cuda" | "vulkan" | "remote" | (string & {});

    export interface ResourceOptions {
        /** Generated if not provided. Any name but "host", which is the application's own memory. */
        id?: string;
        /**
         * Which backend runs the resource. "auto" picks the fastest local backend that is
         * available: "cuda" on NVIDIA's GPUs (Node.js 26.9 or later, Windows and Linux), "vulkan"
         * on NVIDIA's GPUs (the vendor it was measured faster than "webgpu" on), then "webgpu", "webgl2", "webgl", "wasm", "js",
         * passing over WebGL where the browser's renderer is software (SwiftShader, llvmpipe), on
         * which "wasm" is faster, over a GPU that its probe refuses (`errors.DeviceRefusedError`),
         * and over one whose device cannot be made (a WebGL context the browser no longer gives).
         */
        backend: BackendName | "auto";
        /**
         * The GPU, for "webgpu", "webgl2", "webgl", "vulkan" and "cuda": an index into `listDevices(backend)`, or a
         * name, which a listed GPU's name or vendor holds, compared without case, spaces or
         * punctuation ("amd", "Radeon"; several GPUs of that name reject). In Node, a "webgpu"
         * name that no listed GPU holds goes to Dawn's `adapter=` option, which can reach any GPU
         * Dawn sees. Default: the high-performance GPU. WebGL asks its context for the chosen
         * GPU's power preference, which a browser may ignore (on Windows the system chooses a
         * browser's GPU). The CPU backends take no `device`.
         *
         * Or the application's own device (`ApplicationDevice`), which the resource computes on
         * rather than open one, and leaves open when it is removed: a GPUDevice for "webgpu"
         * (with the features and limits the application made it with: WebGPU's defaults
         * suffice), a WebGL 2 context for "webgl2", a WebGL 1 context for "webgl", or a canvas,
         * whose context of that version it takes (or opens there). The device decides the
         * backend: name it rather than "auto". On a GPUDevice, the resource's error scopes are
         * pushed and popped around each of its calls, so the application's errors stay its own.
         * WebGL's state belongs to the context: the resource sets what its work relies on before
         * each draw, upload and read, and leaves its own objects bound, so the application sets
         * its own state again before it draws (three.js: `renderer.resetState()`). WebGL's errors
         * are the context's too: one the application leaves pending fails the resource's next
         * step.
         */
        device?: number | string | ApplicationDevice;
        /**
         * The most the library allocates on the resource, counted as `gw.memory()` counts it: a
         * number of bytes, or a size such as "8GB". Beyond it, buffers of steps that were not used
         * last are given up first; then the allocation fails with an `errors.OutOfMemoryError`. A
         * model in sections (`model.ModelOptions.distribution`) is divided by it: no web API tells
         * how much memory a GPU has. Default: no limit. Not for "remote": another instance's
         * resource has the limit it was added with there.
         */
        memory?: number | string;
        /**
         * Backend-specific settings. For "remote": `{ channel, resource, timeout }`, a `Channel` to
         * the other instance and the id of a resource it offers there (`offerResources`);
         * addResource() rejects if it does not offer it, or speaks another protocol. `timeout` is
         * the seconds (2,147,483 at most) a request may wait for its answer (a step's, a read of
         * weights, the handshake), from when it is made: past it, the resource is lost, as if its
         * connection had ended (`errors.ResourceLostError`), and addResource() rejects. A request
         * waits behind those sent before it, so give a step's time and some. Default: no limit. For "webgpu":
         * `{ features }`, the optional WebGPU features to use (default: each one the adapter
         * has, of "shader-f16", which lets float16 and fp8 take 16 bits on the GPU, and
         * "subgroups", which lets float32 attention run by tiles), and
         * `{ api: "opengl" }`, in Node only, which reaches the GPU through OpenGL where it has no
         * Vulkan driver, as in WSL (with the environment variable GALLIUM_DRIVER=d3d12, and a
         * libEGL.so: Debian's and Ubuntu's libegl-dev); `device` is then a name. For "vulkan":
         * `{ features }`, the optional features to use (default: each one the GPU has, of
         * "float64", "float16", "int16" and "int8", without one of which its dtypes are held
         * widened, as "webgpu" holds them; and of the matrix units, "cooperativeMatrix",
         * "bfloat16", "bfloat16Matrix" and "matrixElements", work on each element of a matrix). For "webgl2" and "webgl": `{ drawBuffers }`, the most outputs one draw writes (default: as
         * many as the context can; tests lower it); for "webgl" also `{ texels }`, "floats" or
         * "bytes": whether its textures hold float32 values, or their four bytes (default:
         * floats where WebGL 1 can render to float textures, else bytes; tests force bytes). For
         * "js" and "wasm": `{ threads }`, how many threads compute the resource's steps (a whole
         * number, default 1): the heaviest kernels share their work among them, and the results
         * are the same for any number. Elsewhere the calling thread is one of them; on a browser
         * page's main thread, which may not block, they are all workers, and a step returns while
         * they compute, so that the page stays responsive (where the browser has
         * Atomics.waitAsync). More than 1 needs SharedArrayBuffer, which
         * Node.js, Deno and Bun have, and a browser only on a page that is cross-origin isolated
         * (Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy headers); without it,
         * addResource() rejects. The threads are workers that start on the library's own
         * module file and load the library there. An application whose bundler has put the
         * library into the application's own file names the library's file with
         * `{ threads, workerUrl }`: the URL (a `URL` or its text) of `dist/gradweaver.mjs` of
         * this version, as the application serves or installs it (in Node.js a `file:` URL;
         * in a browser it may be relative to the page). Without it, the workers of such an
         * application load the application's file and run its code again; a resource with
         * threads that this code adds there is refused, with an error that says so. A worker
         * that ends by itself ends the resource's threads: its steps then fail with the
         * reason, until the resource is removed and added again.
         */
        options?: Record<string, unknown>;
    }

    /**
     * An application's own GPU device (`ResourceOptions.device`), described by what GradWeaver
     * uses of it, so that no DOM or WebGPU types are needed: a `GPUDevice`, a WebGL context
     * (`WebGL2RenderingContext`, `WebGLRenderingContext`) or a canvas (`HTMLCanvasElement`,
     * `OffscreenCanvas`).
     */
    export type ApplicationDevice =
        | { queue: object; createBuffer(descriptor: any): any }
        | { drawArrays(mode: number, first: number, count: number): void; getParameter(name: number): any }
        | { getContext(contextId: string, options?: any): any };

    export interface ResourceInfo {
        id: string;
        /** The backend in use; for "auto", the one that was picked. */
        backend: BackendName;
        /** The GPU it runs on, as `listDevices()` names it (the GPU backends: "webgpu", "webgl2", "webgl", "vulkan", "cuda"). */
        device?: string;
        /** Device features that kernels can require, such as "shader-f16". */
        features: string[];
        /**
         * Data types the device calculates in. A narrower dtype runs on the device too, held in
         * a wider one and rounded back after each op; what no dtype of the device holds exactly
         * (float64 on a GPU) runs on the host.
         */
        dtypes: DType[];
        /**
         * For a CPU resource ("js", "wasm"): how many threads compute its steps. A "remote"
         * resource shows the features, dtypes and threads of the resource it stands for.
         */
        threads?: number;
        /** The most the library allocates on it, in bytes, where it was added with a `memory`. */
        memory?: number;
        /**
         * For a "remote" resource, the connection to the other instance, once measured: the
         * bytes per second each way, and the latency one way in seconds. Every answer says how
         * long its request waited and was handled there, and the rest of its round trip is the
         * link's: the handshake tells the latency, larger requests (a step's samples, the weights)
         * the bandwidth. Absent until both are known.
         */
        link?: { bytesPerSecond: number; latency: number };
    }

    export interface ChannelOptions {
        /**
         * Sends one message to the other instance. The library waits for a returned Promise
         * before it sends the next message, so a slow connection is not flooded, and before a
         * step on a CPU of this instance holds the thread. So resolve it once the connection
         * has taken the bytes (Node's `socket.write(bytes, callback)`): one that resolves at
         * once lets that step hold back the rest of a large message, and the other instance
         * waits for it.
         */
        send: (bytes: Uint8Array) => void | Promise<void>;
        /** Called when the library ends the channel, so the application can close its connection. */
        close?: () => void;
        /** Called when the channel has ended, from either side. */
        onClose?: (reason?: string) => void;
        /** Called when the other instance sends something the library cannot use. */
        onError?: (error: Error) => void;
        /**
         * The most bytes `send` is given at once, for a transport that limits the size of a
         * message (at least 64): a longer message goes in parts, in order, which the other
         * instance's channel puts together again (any channel does). Default: no limit.
         */
        partSize?: number;
    }

    /**
     * A connection to another GradWeaver instance, independent of the transport. The library
     * does no networking itself: the application opens the connection, tells the channel how
     * to send, and hands it every message that arrives.
     * Messages must arrive complete and in order.
     * A request to the other instance has no time limit: while the connection stays open, a
     * model's call (`fit`, a step of it) waits for the answer however long it takes. `close()`
     * is the way out: it ends the channel, and every call that waits rejects with a
     * `ResourceLostError`.
     */
    export class Channel {
        constructor(options: ChannelOptions);
        /** The functions from the options. They can be replaced at any time. */
        send: (bytes: Uint8Array) => void | Promise<void>;
        onClose?: (reason?: string) => void;
        onError?: (error: Error) => void;
        readonly closed: boolean;
        /** The most bytes `send` is given at once: `ChannelOptions.partSize`, or Infinity. */
        readonly partSize: number;
        /**
         * The application calls this for every message that arrives: its bytes, or the fragments
         * of one message in order (as the "ws" package delivers them).
         */
        receive(bytes: Uint8Array | ArrayBuffer | ArrayBufferView | Uint8Array[]): void;
        /** The application calls this when the connection ends; it can also end the channel itself. */
        close(reason?: string): void;
    }

    /**
     * What `createChannel` accepts: a browser or Node `WebSocket`, a socket from the "ws"
     * package, or a `Worker` / `MessagePort`.
     */
    export type ChannelSource =
        | { send(data: any): void; addEventListener(type: string, listener: (event: any) => void): void }
        | { send(data: any): void; on(event: string, listener: (...args: any[]) => void): unknown }
        | { postMessage(message: any, transfer?: any[]): void; addEventListener(type: string, listener: (event: any) => void): void };

    /**
     * Shortcut that builds a `Channel` for a common connection type: it sets `send`, forwards
     * incoming messages to `receive`, and closes the channel when the connection ends or
     * reports an error (its "close", "exit" and "error" events).
     * The connection may still be opening; messages wait until it is open. `options.partSize`
     * as `ChannelOptions.partSize`.
     */
    export function createChannel(source: ChannelSource, options?: { partSize?: number }): Channel;

    /** True if this runtime can use the backend. */
    export function isAvailable(backend: BackendName): Promise<boolean>;

    /** A GPU that a backend can run on here (`listDevices()`). */
    export interface DeviceInfo {
        /** Its place in the list, which a resource's `device` option takes. */
        index: number;
        /**
         * Its name, as the runtime gives it: for "webgpu" in Node, Dawn's
         * ("nvidia-geforce-gtx-1660-ti"); in a browser, what the adapter says (often its vendor
         * and architecture); for WebGL, its renderer ("ANGLE (AMD, AMD Radeon(TM) ...)").
         */
        name: string;
        /** Its vendor ("nvidia", "amd"), or "" where the runtime does not say. */
        vendor: string;
        /** The power preference that reaches it, which is how browsers ask for a GPU. */
        powerPreference: "high-performance" | "low-power";
    }

    /**
     * The GPUs a backend can tell apart here, in order (a resource's `device` option takes an
     * index or a name from it): those that each power preference gives, high-performance first.
     * In Node, "webgpu" may reach more GPUs by name (Dawn's `adapter=`). Empty for the CPU
     * backends, "remote", a backend that is not available, or an unknown name.
     */
    export function listDevices(backend: BackendName): Promise<DeviceInfo[]>;

    /**
     * Registers a compute resource and resolves to its id. On a GPU, a probe shader runs first and
     * checks that the device calculates as its backend needs (float32 arithmetic to 24 bits,
     * whole numbers up to 2^24, NaN and the infinities where the backend promises them); a device
     * that falls short rejects with `errors.DeviceRefusedError`, which says what it got wrong, and
     * "auto" goes on to the next backend.
     */
    export function addResource(options: ResourceOptions): Promise<string>;

    /**
     * Frees the device and everything on it. Models that use it as their primary (their first
     * resource) can no longer run: their calls reject with `errors.ResourceLostError`, and so
     * does a `fit` that is running, at its next step. A model that uses it besides others stops
     * likewise, and from its next call goes on without it. For a "remote" resource, the
     * channel stays open: closing it is the application's decision.
     */
    export function removeResource(id: string): Promise<void>;

    export function listResources(): ResourceInfo[];

    /**
     * The version of the backend interface: what a kernel sees of a device (see
     * KernelDefinition), which a kernel declares it was written for. It is raised when that
     * changes in a way that breaks kernels.
     */
    export const interfaceVersion: number;

    /**
     * A node a kernel is chosen and created for: its op and attributes, and its inputs' and
     * output's shapes and dtypes. Shapes are concrete (`KernelNode<number>`) in `create()`;
     * while a step compiles, `supports()` and `cost()` may see BATCH (and multiples of it).
     */
    export interface KernelNode<D = ops.Dimension> {
        op: string;
        attrs: Record<string, any>;
        inputs: { shape: D[]; dtype: DType }[];
        output: { shape: D[]; dtype: DType };
    }

    /** A value a kernel's run() gets: its data on the device, and its concrete shape and dtype. */
    export interface KernelValue<Data> {
        data: Data;
        shape: number[];
        dtype: DType;
    }

    /**
     * What `create()` returns: `run(inputs, output, scratch)`, called for every step, and the
     * bytes of scratch memory it needs (default 0), which the plan allocates and passes to it;
     * on "webgl2" and "webgl" also the layout of that memory (`scratchLayout`: `{ packed: true }`
     * makes a texture of four values per texel, RGBA32UI words or RGBA floats; `{ parts:
     * [{ byteLength, packed }, ...] }` several textures, passed as `{ parts }`, for draws that
     * write one and read it in the next). Scratch memory holds what a kernel writes into it in
     * a run, for that run: on WebGL, kernels that run one after another share it.
     * - "js" and "wasm": the data are typed arrays (the dtype's host array: float32 for narrow
     *   floats, float64 for packed integers, whose result is rounded afterwards); `output.data`
     *   is the array to write into, not zeroed. run() writes it and returns it, or returns
     *   another array, which is copied. It runs on the thread that runs the step, and must not
     *   change its inputs. Scratch memory is a Uint8Array.
     * - "wasm" also: every array is in the device's WebAssembly memory (`device.memory`, shared
     *   where `device.shared`), at `data.byteOffset`, so a WebAssembly kernel reads its operands
     *   in place: `device.instantiate(module)` gives the exports of a module, which imports the
     *   memory as "env" "memory", instantiated once per device.
     * - "webgpu": the data are GPUBuffers (sizes padded to 4 bytes), and run() only queues work,
     *   which the step sends: `device.pipeline(wgsl)` gives the handle of a compute pipeline,
     *   compiled in the background, once per device and source; `device.bindGroup(handle,
     *   buffers)` binds buffers to group 0 in order; `device.dispatch(handle, bindGroup, [x, y,
     *   z])` queues a run. `device.storageDType(dtype)` is the dtype a buffer holds a dtype's
     *   values in (float32 as f32; float16 as f16 where `device.target.f16`, else f32), and
     *   `device.target` says what shaders may use: { f16, maxWorkgroups, parallelWorkgroups }.
     *   Scratch memory is a GPUBuffer.
     * - "webgl2" and "webgl": the data are textures, one value per texel ({ texture, width,
     *   height, count }): on "webgl2" R32UI, a 32-bit word per value (a float32's bits, an
     *   integer's, a bool's 0 or 1: `device.target.texels` is "words"), on "webgl" RGBA floats
     *   with the value in red ("floats") or RGBA8 holding a float32's four bytes, least
     *   significant in red ("bytes"). run() draws at once: `device.program(glsl, inputs,
     *   label)` gives a program from the source of a fragment shader (GLSL ES 3.00 on "webgl2",
     *   1.00 on "webgl") whose samplers input0, input1, ... read `inputs` textures, compiled once
     *   per device and source (`label`, what it draws, is in its errors); `device.draw(program, inputs, outputs)` draws it into output textures
     *   of one size, a pixel per value. `device.target` is { version, texels, maxTextureSize,
     *   maxDrawBuffers }. A draw cannot read the texture it writes. Scratch
     *   memory is a texture of the device, as `scratchLayout` asks.
     */
    export interface KernelInstance {
        run(inputs: KernelValue<any>[], output: KernelValue<any>, scratch?: any, constants?: KernelValue<any>[]): TypedArray | void;
        scratch?: number;
        scratchLayout?: unknown;
        /**
         * Values the kernel reads besides its inputs (a table of weights, say), as the host holds
         * them: the plan writes each to the device once, to memory of its own, and every run gets
         * them as `constants`, in this order.
         */
        constants?: { values: TypedArray; dtype: DType }[];
    }

    /**
     * A kernel: one backend's implementation of one op. Kernel selection keeps the kernels of the
     * resource's backend that handle the node's dtype, whose required features the device has and
     * that `supports` the node, and picks the lowest `cost`; ties go to the alphabetically first
     * name. A "js" kernel runs on "wasm" too. A kernel of a composite op must give its
     * decomposition's results: bit for bit on "js" and "wasm", within the device's precision on a
     * GPU. A composite op stays one op only where a kernel without limits (no `supports`) runs
     * it; one with limits runs it next to such a kernel, where it applies, and without one the
     * op is its decomposition. It is its decomposition too where every kernel that takes the node
     * costs Infinity, which says that the decomposition runs faster than the kernel there.
     */
    /**
     * What a kernel declares of a dtype it takes, in three roles: the dtype its tensors are
     * stored in (the result's, and its inputs' of the same dtype), the one it calculates in,
     * and the one it sums in. `{ storage: "fp8_e4m3", compute: "float16", accumulate: "float32" }`
     * reads FP8 values as they are, multiplies in float16 and sums in float32. `model.plan()`
     * shows the last two for each node (`computeDType`, `accumulateDType`).
     */
    export interface KernelDTypes {
        storage: DTypeLike;
        /** Default: `storage`. */
        compute?: DTypeLike;
        /** Default: `compute`. */
        accumulate?: DTypeLike;
    }

    export interface KernelDefinition {
        /** The op, built-in or defined with `ops.define`. */
        op: string;
        backend: "js" | "wasm" | "webgpu" | "webgl2" | "webgl" | "vulkan" | "cuda";
        /** Unique, such as "vendor.matmul.tiled"; `compile.kernels` forces a kernel by it. */
        name: string;
        /** Default 1. Raise it when the kernel changes. */
        version?: number;
        /** The backend interface it was written for: a kernel of another version is refused. */
        interfaceVersion: number;
        /**
         * The dtypes of results it takes: dtypes (stored and calculated in) or `KernelDTypes`; or,
         * for a family of dtypes, a function from a result's dtype name to one of those, or null
         * where it does not take it. Selection takes the kernel only for what it declares. On
         * "js" and "wasm" a kernel of float32 (or float64) also runs a node of a packed float
         * that the host holds in float32 (bfloat16, the FP8 and FP4 formats, codebooks; wider
         * ones in float64), unless its op is composite: the compiler casts around it, making it
         * for the node as float32 and rounding its result to the node's dtype afterwards, as the
         * reference does, so the result is the same bit for bit. Default: every dtype,
         * calculated in the host's array of it (float32 for the small floats).
         */
        dtypes?: (DTypeLike | KernelDTypes)[] | ((dtype: DType) => DTypeLike | KernelDTypes | null);
        /** Device features it needs ("shader-f16", ...). */
        requires?: string[];
        /**
         * Its limits on shapes and attributes. Without it, it takes every node of its dtypes, and
         * can keep a composite op from being lowered (see above).
         */
        supports?(node: KernelNode, device: any): boolean;
        /**
         * Estimated seconds per call; the lowest wins. Default 1; the built-in ones: 0.1 to 1.
         * Infinity, for a kernel of a composite op, where its decomposition runs faster: a step
         * then keeps the op whole only if another kernel takes it at a finite cost (see above).
         */
        cost?(node: KernelNode, device: any): number;
        /** Makes the kernel for a node with concrete shapes, on a device of its backend. */
        create(node: KernelNode<number>, device: any): KernelInstance;
    }

    /** Registers a kernel for every model compiled afterwards. Throws if it is not valid. */
    export function registerKernel(kernel: KernelDefinition): void;

    /**
     * Lets the instance at the other end of `channel` use the given local resources (their ids),
     * until the channel closes: it adds one as a "remote" resource, and models there compile and
     * run their steps here, with their variables here. Nothing it sends runs as code (graphs are
     * data, ops are found by name), so an op of a model there that is not built in must be defined
     * here too (`ops.define`) before this is called, or that model is refused. But it computes
     * and allocates what the other instance asks for: a graph of a few bytes can name variables
     * and results of any size. `memory` limits that: the most the other instance's models may
     * allocate on each resource (a size, such as "2GB", for every one, or sizes by resource id),
     * counted as `gw.memory()` counts while this instance answers that instance's requests
     * (anything else that allocates there meanwhile counts too); beyond it, the request fails
     * with an `errors.OutOfMemoryError`. The other instance sees the smaller of it and the
     * resource's own `memory` as its `ResourceInfo.memory`, and in `gw.memory()` what its models
     * hold here. On a "js" resource, offering it makes models keep their variables in its
     * buffers, so that they are counted. `cacheMemory` (a size, or `{ host }`) limits the samples
     * a replica of the other instance's models may keep here (`data.DatasetOptions.cacheMemory`'s
     * `remote`); default: no limit but the dataset's. `loaders`, by name, load samples here
     * from the definitions the other instance sends (a dataset's `remoteLoader`), as a
     * dataset's loader does: a definition comes from the other side, so a loader that takes a
     * file path must check it. Who may connect, and with what, is the application's decision.
     */
    export function offerResources(channel: Channel, options: { resources: string[]; memory?: number | string | Record<string, number | string>; cacheMemory?: number | string | { host?: number | string }; loaders?: Record<string, (definition: any) => Promise<{ x: any; y: any; weight?: number }> | { x: any; y: any; weight?: number }> }): void;
}
