// Protobuf's wire format (the containers of ONNX's files): writer.js builds messages, reader.js reads
// their fields. The messages' schemas are their users' (src/model/onnx/schema.js).

export { bytesField, bytesOf, float32, float64, message, packed, partsOf, string, varint } from "./writer.js";
export { fieldsOf, packedOf, signed64, textOf } from "./reader.js";
