// The numbers of SPIR-V that the builder writes (the SPIR-V specification, version 1.6, and its
// extensions' for what is named after them): opcodes, and the operands' enumerations.

export const MAGIC = 0x07230203;
export const VERSION_1_6 = 0x00010600;

export const Op = Object.freeze({
    "Nop": 0, "Name": 5, "Extension": 10, "ExtInstImport": 11, "ExtInst": 12, "MemoryModel": 14, "EntryPoint": 15,
    "ExecutionMode": 16, "Capability": 17, "TypeVoid": 19, "TypeBool": 20, "TypeInt": 21, "TypeFloat": 22, "TypeVector": 23,
    "TypeArray": 28, "TypeRuntimeArray": 29, "TypeStruct": 30, "TypePointer": 32, "TypeFunction": 33, "ConstantTrue": 41,
    "ConstantFalse": 42, "Constant": 43, "ConstantComposite": 44, "Function": 54, "FunctionParameter": 55,
    "FunctionEnd": 56, "FunctionCall": 57, "Variable": 59, "Load": 61, "Store": 62, "AccessChain": 65, "PtrAccessChain": 67,
    "Decorate": 71, "MemberDecorate": 72, "CompositeConstruct": 80, "CompositeExtract": 81, "ConvertFToU": 109,
    "ConvertFToS": 110, "ConvertSToF": 111, "ConvertUToF": 112, "UConvert": 113, "SConvert": 114, "FConvert": 115,
    "ConvertPtrToU": 117, "ConvertUToPtr": 120, "Bitcast": 124, "SNegate": 126, "FNegate": 127, "IAdd": 128, "FAdd": 129,
    "ISub": 130, "FSub": 131, "IMul": 132, "FMul": 133, "UDiv": 134, "SDiv": 135, "FDiv": 136, "UMod": 137, "SRem": 138,
    "SMod": 139, "FRem": 140, "FMod": 141, "IsNan": 156, "IsInf": 157, "LogicalEqual": 164, "LogicalNotEqual": 165,
    "LogicalOr": 166, "LogicalAnd": 167, "LogicalNot": 168, "Select": 169, "IEqual": 170, "INotEqual": 171,
    "UGreaterThan": 172, "SGreaterThan": 173, "UGreaterThanEqual": 174, "SGreaterThanEqual": 175, "ULessThan": 176,
    "SLessThan": 177, "ULessThanEqual": 178, "SLessThanEqual": 179, "FOrdEqual": 180, "FUnordNotEqual": 183,
    "FOrdLessThan": 184, "FOrdGreaterThan": 186, "FOrdLessThanEqual": 188, "FOrdGreaterThanEqual": 190,
    "ShiftRightLogical": 194, "ShiftRightArithmetic": 195, "ShiftLeftLogical": 196, "BitwiseOr": 197, "BitwiseXor": 198,
    "BitwiseAnd": 199, "Not": 200, "ControlBarrier": 224, "MemoryBarrier": 225, "Phi": 245, "LoopMerge": 246,
    "SelectionMerge": 247, "Label": 248, "Branch": 249, "BranchConditional": 250, "Return": 253, "ReturnValue": 254
});

export const Capability = Object.freeze({
    "Shader": 1, "Float16": 9, "Float64": 10, "Int64": 11, "Int16": 22, "Int8": 39, "StorageBuffer16BitAccess": 4433,
    "StorageBuffer8BitAccess": 4448, "DenormPreserve": 4464, "SignedZeroInfNanPreserve": 4466,
    "PhysicalStorageBufferAddresses": 5347
});

export const ExecutionMode = Object.freeze({ "LocalSize": 17, "DenormPreserve": 4459, "SignedZeroInfNanPreserve": 4461 });
export const ExecutionModel = Object.freeze({ "GLCompute": 5 });
export const AddressingModel = Object.freeze({ "PhysicalStorageBuffer64": 5348 });
export const MemoryModel = Object.freeze({ "GLSL450": 1 });

export const StorageClass = Object.freeze({ "Input": 1, "Workgroup": 4, "Private": 6, "Function": 7, "PushConstant": 9, "PhysicalStorageBuffer": 5349 });

export const Decoration = Object.freeze({ "Block": 2, "ArrayStride": 6, "BuiltIn": 11, "Offset": 35 });
export const BuiltIn = Object.freeze({ "NumWorkgroups": 24, "WorkgroupId": 26, "LocalInvocationId": 27, "GlobalInvocationId": 28, "LocalInvocationIndex": 29 });

// Memory operands of a load or store: through a physical address, Aligned, with the alignment.
export const MemoryAccess = Object.freeze({ "Aligned": 0x2 });

export const FunctionControl = Object.freeze({ "None": 0 });
export const SelectionControl = Object.freeze({ "None": 0 });
