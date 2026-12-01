// The `backend` namespace: adding, listing and removing compute resources, and the channels
// through which another GradWeaver instance uses this one's resources.

import { DType } from "./shared.js";

export namespace backend {
    /**
     * Name of a backend. "js" is the CPU backend and always available; "wasm" is the CPU in
     * WebAssembly. "webgpu", "webgl2" (WebGL 2), "webgl" (WebGL 1), "cuda", "rocm", "directx",
     * "vulkan" and "metal" run on a GPU through the API of that name. "remote" is a resource of
     * another GradWeaver instance (distributed computing).
     */
    export type BackendName = "js" | "wasm" | "webgpu" | "webgl2" | "webgl" | "cuda" | "rocm" | "directx" | "vulkan" | "metal" | "remote" | (string & {});

    export interface ResourceOptions {
        /** Generated if not provided. */
        id?: string;
        /**
         * Which backend runs the resource. "auto" picks the fastest local backend that is
         * available: "cuda" or "rocm" if installed, then "webgpu", "webgl2", "webgl", "wasm", "js". (Where
         * "directx", "vulkan" and "metal" come in that order is decided with their design.)
         */
        backend: BackendName | "auto";
        /** GPU index or adapter name. */
        device?: number | string;
        /**
         * Backend-specific settings. For "remote": `{ channel, resource }`. For "webgpu":
         * `{ features }`, the optional WebGPU features to use (default: each one the adapter
         * has, of "shader-f16", which lets float16 and fp8 take 16 bits on the GPU). For "js"
         * and "wasm": `{ threads }`, how many threads compute the resource's steps (a whole
         * number, default 1): the heaviest kernels share their work among them, and the results
         * are the same for any number. Elsewhere the calling thread is one of them; on a browser
         * page's main thread, which may not block, they are all workers, and a step returns while
         * they compute, so that the page stays responsive (where the browser has
         * Atomics.waitAsync). More than 1 needs SharedArrayBuffer, which
         * Node.js, Deno and Bun have, and a browser only on a page that is cross-origin isolated
         * (Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy headers); without it,
         * addResource() rejects.
         */
        options?: Record<string, unknown>;
    }

    export interface ResourceInfo {
        id: string;
        /** The backend in use; for "auto", the one that was picked. */
        backend: BackendName;
        /** Device features that kernels can require, such as "shader-f16". */
        features: string[];
        /**
         * Data types the device calculates in. A narrower dtype runs on the device too, held in
         * a wider one and rounded back after each op; what no dtype of the device holds exactly
         * (float64 on a GPU) runs on the host.
         */
        dtypes: DType[];
        /** For a CPU resource ("js", "wasm"): how many threads compute its steps. */
        threads?: number;
    }

    export interface ChannelOptions {
        /**
         * Sends one message to the other instance. The library waits for a returned Promise
         * before it sends the next message, so a slow connection is not flooded.
         */
        send: (bytes: Uint8Array) => void | Promise<void>;
        /** Called when the library ends the channel, so the application can close its connection. */
        close?: () => void;
        /** Called when the channel has ended, from either side. */
        onClose?: (reason?: string) => void;
        /** Called when the other instance sends something the library cannot use. */
        onError?: (error: Error) => void;
    }

    /**
     * A connection to another GradWeaver instance, independent of the transport. The library
     * does no networking itself: the application opens the connection, tells the channel how
     * to send, and hands it every message that arrives.
     * Messages must arrive complete and in order.
     */
    export class Channel {
        constructor(options: ChannelOptions);
        /** The functions from the options. They can be replaced at any time. */
        send: (bytes: Uint8Array) => void | Promise<void>;
        onClose?: (reason?: string) => void;
        onError?: (error: Error) => void;
        readonly closed: boolean;
        /** The application calls this for every message that arrives. */
        receive(bytes: Uint8Array | ArrayBuffer): void;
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
     * incoming messages to `receive`, and closes the channel when the connection ends.
     * The connection may still be opening; messages wait until it is open.
     */
    export function createChannel(source: ChannelSource): Channel;

    /** True if this runtime can use the backend. */
    export function isAvailable(backend: BackendName): Promise<boolean>;

    /** Registers a compute resource and resolves to its id. */
    export function addResource(options: ResourceOptions): Promise<string>;

    /**
     * Frees the device and everything on it. Models that use it can no longer run: their
     * calls reject with `errors.ResourceLostError`, and so does a `fit` that is running, at
     * its next step.
     */
    export function removeResource(id: string): Promise<void>;

    export function listResources(): ResourceInfo[];

    /** Lets the instance at the other end of `channel` use the given local resources. */
    export function offerResources(channel: Channel, options: { resources: string[] }): void;
}
