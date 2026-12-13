// The way to the codecs of src/formats/ from the rest of the library: a dynamic import, so that the
// codecs could become a second bundle that import(), importWeights(), export() and readTensors()
// load when a file first needs them (decision 4 of the model formats plan, should they add more
// than 100 KB). The build keeps the import inside the one bundle for now (`inlineDynamicImports`
// in src/build/library.js): moving them out is a change of the build, not of the code that calls
// this.

let loading = null;

/** Resolves to the codecs (./index.js), loaded once. */
export function formats() {
    loading ??= import("./index.js");
    return loading;
}
