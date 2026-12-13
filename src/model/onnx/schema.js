// ONNX's messages as protobuf field numbers, written down by hand from onnx/onnx.proto (IR version
// 10, opset 23), and its enums: what the export writes (export/) and the import reads. Only the
// fields used here are named.

export const MODEL = { "irVersion": 1, "producerName": 2, "producerVersion": 3, "domain": 4, "modelVersion": 5, "docString": 6, "graph": 7, "opsetImport": 8, "metadataProps": 14, "functions": 25 };
export const OPSET = { "domain": 1, "version": 2 };
export const ENTRY = { "key": 1, "value": 2 };
export const GRAPH = { "node": 1, "name": 2, "initializer": 5, "docString": 10, "input": 11, "output": 12, "valueInfo": 13 };
export const NODE = { "input": 1, "output": 2, "name": 3, "opType": 4, "attribute": 5, "docString": 6, "domain": 7 };
export const ATTRIBUTE = { "name": 1, "f": 2, "i": 3, "s": 4, "t": 5, "g": 6, "floats": 7, "ints": 8, "strings": 9, "type": 20 };
export const ATTRIBUTE_TYPE = { "float": 1, "int": 2, "string": 3, "tensor": 4, "graph": 5, "floats": 6, "ints": 7, "strings": 8 };
export const TENSOR = { "dims": 1, "dataType": 2, "floatData": 4, "int32Data": 5, "stringData": 6, "int64Data": 7, "name": 8, "rawData": 9, "doubleData": 10, "uint64Data": 11, "externalData": 13, "dataLocation": 14 };
export const VALUE_INFO = { "name": 1, "type": 2 };
export const TYPE = { "tensorType": 1 };
export const TENSOR_TYPE = { "elemType": 1, "shape": 2 };
export const SHAPE = { "dim": 1 };
export const DIMENSION = { "value": 1, "param": 2 };

/** TensorProto.DataType: ONNX's dtype codes, by GradWeaver dtype (those GradWeaver has). */
export const DATA_TYPES = {
    "float32": 1, "uint8": 2, "int8": 3, "uint16": 4, "int16": 5, "int32": 6, "bool": 9,
    "float16": 10, "float64": 11, "uint32": 12, "bfloat16": 16, "fp8_e4m3": 17, "fp8_e5m2": 19, "uint4": 21, "int4": 22
};

/** ONNX's int64 (TensorProto.DataType 7), which GradWeaver lacks and ONNX needs for shapes and indices. */
export const INT64 = 7;

/** The IR version a model of an opset is written with: what ONNX Runtime reads for it. */
export const irVersionOf = (opset) => (opset <= 18 ? 8 : opset <= 20 ? 9 : opset <= 21 ? 10 : 11);
