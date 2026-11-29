// The compute pipelines of a device, one per WGSL source. Each compiles in the background
// (createComputePipelineAsync), so that the pipelines of a new plan compile side by side; a run
// waits for them with compiled() before it dispatches.

export class Pipelines {
    #gpu;
    #scopes;
    #resource;
    // source -> { pipeline, error }: the pipeline once compiled, or why it did not compile.
    #handles = new Map();
    // The compilations that have not finished.
    #compiling = new Set();

    constructor(gpu, scopes, resource) {
        this.#gpu = gpu;
        this.#scopes = scopes;
        this.#resource = resource;
    }

    // The handle of a source's pipeline, whose `pipeline` is there once compiled() has resolved.
    // A source that is not valid WGSL is reported at the next submit (its module is made in the
    // device's error scopes); a pipeline that does not compile, when it is used (of()).
    get(source) {
        let handle = this.#handles.get(source);
        if (!handle) {
            this.#scopes.open();
            const module = this.#gpu.createShaderModule({ "code": source });
            handle = { "pipeline": null, "error": null };
            const compiling = this.#gpu.createComputePipelineAsync({ "layout": "auto", "compute": { module, "entryPoint": "main" } }).then((pipeline) => {
                handle.pipeline = pipeline;
            }, (error) => {
                handle.error = error;
            }).finally(() => this.#compiling.delete(compiling));
            this.#compiling.add(compiling);
            this.#handles.set(source, handle);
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

    clear() {
        this.#handles.clear();
    }
}
