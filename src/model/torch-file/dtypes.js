// The dtypes of PyTorch's files: a storage class (torch.FloatStorage, which _rebuild_tensor_v2
// records name) or a dtype (torch.uint16, which _rebuild_tensor_v3 records name beside an untyped
// storage) as the code of a safetensors file (../safetensors/dtypes.js), whose reading they share:
// int64 and uint64 read as int32 and uint32 where every value fits, bfloat16 and fp8 decoded as
// there. A dtype GradWeaver lacks (complex, float8_e8m0fnu, float8_e5m3fnu, the "fnuz" fp8s,
// quantized ones) has no code, or one GradWeaver reads as nothing, and is refused where a tensor
// of it is read.

const STORAGES = {
    "torch.FloatStorage": "F32",
    "torch.DoubleStorage": "F64",
    "torch.HalfStorage": "F16",
    "torch.BFloat16Storage": "BF16",
    "torch.LongStorage": "I64",
    "torch.IntStorage": "I32",
    "torch.ShortStorage": "I16",
    "torch.CharStorage": "I8",
    "torch.ByteStorage": "U8",
    "torch.BoolStorage": "BOOL",
    "torch.ComplexFloatStorage": "C64"
};

const DTYPES = {
    "torch.float32": "F32",
    "torch.float64": "F64",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.int64": "I64",
    "torch.int32": "I32",
    "torch.int16": "I16",
    "torch.int8": "I8",
    "torch.uint8": "U8",
    "torch.uint16": "U16",
    "torch.uint32": "U32",
    "torch.uint64": "U64",
    "torch.bool": "BOOL",
    "torch.float8_e4m3fn": "F8_E4M3",
    "torch.float8_e5m2": "F8_E5M2",
    "torch.float8_e8m0fnu": "F8_E8M0",
    "torch.complex64": "C64"
};

/** The code of a storage class's name ("torch.FloatStorage"), or null where none is read. */
export const storageCode = (name) => STORAGES[name.replace(/^torch\.cuda\./, "torch.")] ?? null;

/** The code of a dtype's name ("torch.uint16"), or null where none is read. */
export const dtypeCode = (name) => DTYPES[name] ?? null;
