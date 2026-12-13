// Safetensors files (https://github.com/huggingface/safetensors): the reader (reader.js), the
// writer (writer.js) that the PyTorch export uses, and the dtypes of both (dtypes.js).
// gw.data.readTensors() and readSafetensors() (../../data/tensor-files.js) read a file's tensors
// onto the host; Model.importWeights() copies them into a model (../import/).

export { damagedSafetensors, openSafetensors } from "./reader.js";
export { writeSafetensors } from "./writer.js";
