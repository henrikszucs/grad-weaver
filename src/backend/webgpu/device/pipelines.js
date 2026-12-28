// The compute pipelines of a device, one per WGSL source. Each compiles in the background
// (createComputePipelineAsync), so that the pipelines of a new plan compile side by side; a run
// waits for them with compiled() before it dispatches. Shapes are constants of a source, so each
// model and each first batch size has pipelines of its own: a device keeps those asked for most
// recently, up to a limit, and compiles one it let go of again where it is asked for again. What
// holds a handle (a kernel of a plan) keeps its pipeline for as long as it holds it.

// The most pipelines a device keeps by their source (as WebGL's programs: webgl/device/
// programs.js): a prepared plan of the benchmarks' models has 15 to 60.
export const PIPELINE_LIMIT = 512;

export class Pipelines {
    #gpu;
    #scopes;
    #resource;
    #limit;
    // source -> { pipeline, error }: the pipeline once compiled (one that did not compile is let
    // go of); the source asked for longest ago first.
    #handles = new Map();
    // The compilations that have not finished.
    #compiling = new Set();

    constructor(gpu, scopes, resource, limit = PIPELINE_LIMIT) {
        this.#gpu = gpu;
        this.#scopes = scopes;
        this.#resource = resource;
        this.#limit = limit;
    }

    // The handle of a source's pipeline, whose `pipeline` is there once compiled() has resolved.
    // A source that is not valid WGSL is reported at the next submit (its module is made in the
    // device's error scopes); a pipeline that does not compile, when it is used (of()).
    get(source) {
        let handle = this.#handles.get(source);
        if (handle) {
            // Asked for last: at the end of the Map's order.
            this.#handles.delete(source);
        } else {
            const module = this.#scopes.run(() => this.#gpu.createShaderModule({ "code": source }));
            handle = { "pipeline": null, "error": null };
            const compiling = this.#gpu.createComputePipelineAsync({ "layout": "auto", "compute": { module, "entryPoint": "main" } }).then((pipeline) => {
                handle.pipeline = pipeline;
            }, (error) => {
                // Told to what holds the handle, and not kept: asked for again, the source compiles
                // again, since a pipeline can fail for other reasons than its source.
                handle.error = error;
                if (this.#handles.get(source) === handle) {
                    this.#handles.delete(source);
                }
            }).finally(() => this.#compiling.delete(compiling));
            this.#compiling.add(compiling);
        }
        this.#handles.set(source, handle);
        while (this.#handles.size > this.#limit) {
            this.#handles.delete(this.#handles.keys().next().value);
        }
        return handle;
    }

    // Resolves once the pipelines asked for so far have compiled (or failed to).
    async compiled() {
        while (this.#compiling.size > 0) {
            await Promise.all([...this.#compiling]);
        }
    }

    // The pipeline of a handle, once compiled; its error, as the error scopes word theirs.
    of(handle) {
        if (handle.error) {
            throw new Error(`WebGPU reported an error on resource "${this.#resource}": ${handle.error.message}`, { "cause": handle.error });
        }
        if (handle.pipeline === null) {
            throw new Error("A pipeline was used before it had compiled: await compiled() first.");
        }
        return handle.pipeline;
    }

    // A bind group of a pipeline's (a handle's) layout over `buffers`, bound in order.
    bindGroup(handle, buffers) {
        return this.#scopes.run(() => this.#gpu.createBindGroup({
            "layout": this.of(handle).getBindGroupLayout(0),
            "entries": buffers.map((buffer, binding) => ({ binding, "resource": { buffer } }))
        }));
    }

    clear() {
        this.#handles.clear();
    }
}
