// The numbers of SPIR-V that the builder writes (the SPIR-V specification, version 1.6, and its
// extensions' for what is named after them): opcodes, the operands' enumerations, and the
// instructions of the extended set GLSL.std.450 that the WGSL compiler calls (wgsl/).

export const MAGIC = 0x07230203;
export const VERSION_1_6 = 0x00010600;

export const Op = Object.freeze({
    "Nop": 0, "Undef": 1, "Name": 5, "Extension": 10, "ExtInstImport": 11, "ExtInst": 12, "MemoryModel": 14,
    "EntryPoint": 15, "ExecutionMode": 16, "Capability": 17, "TypeVoid": 19, "TypeBool": 20, "TypeInt": 21,
    "TypeFloat": 22, "TypeVector": 23, "TypeArray": 28, "TypeRuntimeArray": 29, "TypeStruct": 30, "TypePointer": 32,
    "TypeFunction": 33, "ConstantTrue": 41, "ConstantFalse": 42, "Constant": 43, "ConstantComposite": 44,
    "ConstantNull": 46, "Function": 54, "FunctionParameter": 55, "FunctionEnd": 56, "FunctionCall": 57, "Variable": 59,
    "Load": 61, "Store": 62, "AccessChain": 65, "PtrAccessChain": 67, "Decorate": 71, "MemberDecorate": 72,
    "VectorExtractDynamic": 77, "VectorInsertDynamic": 78, "VectorShuffle": 79, "CompositeConstruct": 80,
    "CompositeExtract": 81, "CompositeInsert": 82, "CopyObject": 83, "ConvertFToU": 109, "ConvertFToS": 110,
    "ConvertSToF": 111, "ConvertUToF": 112, "UConvert": 113, "SConvert": 114, "FConvert": 115, "ConvertPtrToU": 117,
    "ConvertUToPtr": 120, "Bitcast": 124, "SNegate": 126, "FNegate": 127, "IAdd": 128, "FAdd": 129, "ISub": 130,
    "FSub": 131, "IMul": 132, "FMul": 133, "UDiv": 134, "SDiv": 135, "FDiv": 136, "UMod": 137, "SRem": 138, "SMod": 139,
    "FRem": 140, "FMod": 141, "VectorTimesScalar": 142, "Dot": 148, "UMulExtended": 151, "SMulExtended": 152,
    "Any": 154, "All": 155, "IsNan": 156, "IsInf": 157, "LogicalEqual": 164, "LogicalNotEqual": 165, "LogicalOr": 166,
    "LogicalAnd": 167, "LogicalNot": 168, "Select": 169, "IEqual": 170, "INotEqual": 171, "UGreaterThan": 172,
    "SGreaterThan": 173, "UGreaterThanEqual": 174, "SGreaterThanEqual": 175, "ULessThan": 176, "SLessThan": 177,
    "ULessThanEqual": 178, "SLessThanEqual": 179, "FOrdEqual": 180, "FUnordEqual": 181, "FOrdNotEqual": 182,
    "FUnordNotEqual": 183, "FOrdLessThan": 184, "FUnordLessThan": 185, "FOrdGreaterThan": 186, "FUnordGreaterThan": 187,
    "FOrdLessThanEqual": 188, "FUnordLessThanEqual": 189, "FOrdGreaterThanEqual": 190, "FUnordGreaterThanEqual": 191,
    "ShiftRightLogical": 194, "ShiftRightArithmetic": 195, "ShiftLeftLogical": 196, "BitwiseOr": 197, "BitwiseXor": 198,
    "BitwiseAnd": 199, "Not": 200, "BitFieldInsert": 201, "BitFieldSExtract": 202, "BitFieldUExtract": 203,
    "BitReverse": 204, "BitCount": 205, "ControlBarrier": 224, "MemoryBarrier": 225, "AtomicLoad": 227,
    "AtomicStore": 228, "AtomicExchange": 229, "AtomicCompareExchange": 230, "AtomicIAdd": 234, "AtomicISub": 235,
    "AtomicSMin": 236, "AtomicUMin": 237, "AtomicSMax": 238, "AtomicUMax": 239, "AtomicAnd": 240, "AtomicOr": 241,
    "AtomicXor": 242, "Phi": 245, "LoopMerge": 246, "SelectionMerge": 247, "Label": 248, "Branch": 249,
    "BranchConditional": 250, "Switch": 251, "Return": 253, "ReturnValue": 254, "Unreachable": 255,
    "GroupNonUniformShuffleXor": 346,
    // SPV_KHR_cooperative_matrix.
    "TypeCooperativeMatrixKHR": 4456, "CooperativeMatrixLoadKHR": 4457, "CooperativeMatrixStoreKHR": 4458,
    "CooperativeMatrixMulAddKHR": 4459, "CooperativeMatrixLengthKHR": 4460, "CooperativeMatrixPerElementOpNV": 5369, "CooperativeMatrixReduceNV": 5366
});

export const Capability = Object.freeze({
    "Shader": 1, "Float16": 9, "Float64": 10, "Int64": 11, "Int16": 22, "Int8": 39, "GroupNonUniform": 61,
    "GroupNonUniformShuffle": 65, "StorageBuffer16BitAccess": 4433,
    "StorageBuffer8BitAccess": 4448, "DenormPreserve": 4464, "SignedZeroInfNanPreserve": 4466, "RoundingModeRTE": 4467,
    "PhysicalStorageBufferAddresses": 5347, "BFloat16TypeKHR": 5116, "BFloat16CooperativeMatrixKHR": 5118,
    "CooperativeMatrixKHR": 6022, "CooperativeMatrixReductionsNV": 5430, "CooperativeMatrixConversionsNV": 5431, "CooperativeMatrixPerElementOperationsNV": 5432,
    "VulkanMemoryModel": 5345, "VulkanMemoryModelDeviceScope": 5346
});

// SPV_KHR_bfloat16: the encoding of OpTypeFloat's 16 bits as bfloat16.
export const FPEncoding = Object.freeze({ "BFloat16KHR": 0 });

// SPV_KHR_cooperative_matrix: what a matrix is (A, B or the accumulator) and how it lies in memory.
export const CooperativeMatrixUse = Object.freeze({ "MatrixAKHR": 0, "MatrixBKHR": 1, "MatrixAccumulatorKHR": 2 });
export const CooperativeMatrixLayout = Object.freeze({ "RowMajorKHR": 0, "ColumnMajorKHR": 1 });

export const ExecutionMode = Object.freeze({
    "LocalSize": 17, "DenormPreserve": 4459, "SignedZeroInfNanPreserve": 4461, "RoundingModeRTE": 4462
});
export const ExecutionModel = Object.freeze({ "GLCompute": 5 });
export const AddressingModel = Object.freeze({ "PhysicalStorageBuffer64": 5348 });
export const MemoryModel = Object.freeze({ "GLSL450": 1, "Vulkan": 3 });

export const StorageClass = Object.freeze({ "Input": 1, "Workgroup": 4, "Private": 6, "Function": 7, "PushConstant": 9, "PhysicalStorageBuffer": 5349 });

export const Decoration = Object.freeze({ "Block": 2, "ArrayStride": 6, "BuiltIn": 11, "Offset": 35, "NoContraction": 42 });
export const BuiltIn = Object.freeze({ "NumWorkgroups": 24, "WorkgroupId": 26, "LocalInvocationId": 27, "GlobalInvocationId": 28, "LocalInvocationIndex": 29 });

// Memory operands of a load or store: through a physical address, Aligned, with the alignment;
// in Vulkan's memory model, NonPrivatePointer for memory that invocations share.
export const MemoryAccess = Object.freeze({ "Aligned": 0x2, "NonPrivatePointer": 0x20 });

export const FunctionControl = Object.freeze({ "None": 0 });
export const SelectionControl = Object.freeze({ "None": 0 });
export const LoopControl = Object.freeze({ "None": 0 });

// The scopes and memory semantics of barriers and atomics.
export const Scope = Object.freeze({ "Device": 1, "Workgroup": 2, "Subgroup": 3, "Invocation": 4 });
export const MemorySemantics = Object.freeze({ "None": 0, "AcquireRelease": 0x8, "UniformMemory": 0x40, "WorkgroupMemory": 0x100, "MakeAvailable": 0x2000, "MakeVisible": 0x4000 });

// The instructions of GLSL.std.450, by their numbers.
export const Glsl = Object.freeze({
    "RoundEven": 2, "Trunc": 3, "FAbs": 4, "SAbs": 5, "FSign": 6, "SSign": 7, "Floor": 8, "Ceil": 9, "Fract": 10,
    "Sin": 13, "Cos": 14, "Tan": 15, "Asin": 16, "Acos": 17, "Atan": 18, "Sinh": 19, "Cosh": 20, "Tanh": 21,
    "Atan2": 25, "Pow": 26, "Exp": 27, "Log": 28, "Exp2": 29, "Log2": 30, "Sqrt": 31, "InverseSqrt": 32, "FMin": 37,
    "UMin": 38, "SMin": 39, "FMax": 40, "UMax": 41, "SMax": 42, "FClamp": 43, "UClamp": 44, "SClamp": 45, "FMix": 46,
    "Step": 48, "SmoothStep": 49, "Fma": 50, "Ldexp": 53, "Length": 66, "Distance": 67, "Cross": 68, "Normalize": 69,
    "FindILsb": 73, "FindSMsb": 74, "FindUMsb": 75
});
