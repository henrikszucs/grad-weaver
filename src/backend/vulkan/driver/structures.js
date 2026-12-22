// The Vulkan structures the "vulkan" backend writes and reads, as the Vulkan headers declare them
// (vulkan_core.h): for each, its sType (null for a structure without one) and its members, as
// "type name" or "type name[count]". The types: u8 (also char), u32 (also VkBool32, the flags and
// enums), i32, f32, u64 (VkDeviceSize, size_t, the handles), ptr, or another structure of this
// table. A structure with an sType starts with sType and pNext, which are not listed here.
// layouts.js turns each into offsets and a size by C's rules for 64-bit platforms, where Windows
// and Linux agree; tests/unit/backends/vulkan-driver.test.js checks them against the headers' sizes.

export const STRUCTURES = {
    // Instances and devices
    "VkApplicationInfo": [0, "ptr pApplicationName, u32 applicationVersion, ptr pEngineName, u32 engineVersion, u32 apiVersion"],
    "VkInstanceCreateInfo": [1, "u32 flags, ptr pApplicationInfo, u32 enabledLayerCount, ptr ppEnabledLayerNames, u32 enabledExtensionCount, ptr ppEnabledExtensionNames"],
    "VkDeviceQueueCreateInfo": [2, "u32 flags, u32 queueFamilyIndex, u32 queueCount, ptr pQueuePriorities"],
    "VkDeviceCreateInfo": [3, "u32 flags, u32 queueCreateInfoCount, ptr pQueueCreateInfos, u32 enabledLayerCount, ptr ppEnabledLayerNames, u32 enabledExtensionCount, ptr ppEnabledExtensionNames, ptr pEnabledFeatures"],
    "VkQueueFamilyProperties": [null, "u32 queueFlags, u32 queueCount, u32 timestampValidBits, u32 minImageTransferGranularity[3]"],
    "VkExtensionProperties": [null, "u8 extensionName[256], u32 specVersion"],

    // Features: Vulkan 1.0's 55 VkBool32, of which shaderFloat64, shaderInt64 and shaderInt16 are
    // used (the 39 before them and the 13 after are not), and those of 1.1, 1.2 and 1.3 (of 1.2's,
    // `middle` are the 28 from descriptorIndexing to hostQueryReset).
    "VkPhysicalDeviceFeatures": [null, "u32 before[39], u32 shaderFloat64, u32 shaderInt64, u32 shaderInt16, u32 after[13]"],
    "VkPhysicalDeviceFeatures2": [1000059000, "VkPhysicalDeviceFeatures features"],
    // VK_KHR_cooperative_matrix's and VK_KHR_shader_bfloat16's features.
    "VkPhysicalDeviceCooperativeMatrixFeaturesKHR": [1000506000, "u32 cooperativeMatrix, u32 cooperativeMatrixRobustBufferAccess"],
    "VkPhysicalDeviceShaderBfloat16FeaturesKHR": [1000141000, "u32 shaderBFloat16Type, u32 shaderBFloat16DotProduct, u32 shaderBFloat16CooperativeMatrix"],
    // VK_NV_cooperative_matrix2's: per-element work on matrices, and conversions between their uses.
    "VkPhysicalDeviceCooperativeMatrix2FeaturesNV": [1000593000, "u32 cooperativeMatrixWorkgroupScope, u32 cooperativeMatrixFlexibleDimensions, u32 cooperativeMatrixReductions, u32 cooperativeMatrixConversions, u32 cooperativeMatrixPerElementOperations, u32 cooperativeMatrixTensorAddressing, u32 cooperativeMatrixBlockLoads"],
    "VkPhysicalDeviceVulkan11Features": [49, `u32 storageBuffer16BitAccess, u32 uniformAndStorageBuffer16BitAccess, u32 storagePushConstant16,
        u32 storageInputOutput16, u32 multiview, u32 multiviewGeometryShader, u32 multiviewTessellationShader, u32 variablePointersStorageBuffer,
        u32 variablePointers, u32 protectedMemory, u32 samplerYcbcrConversion, u32 shaderDrawParameters`],
    "VkPhysicalDeviceVulkan12Features": [51, `u32 samplerMirrorClampToEdge, u32 drawIndirectCount, u32 storageBuffer8BitAccess,
        u32 uniformAndStorageBuffer8BitAccess, u32 storagePushConstant8, u32 shaderBufferInt64Atomics, u32 shaderSharedInt64Atomics,
        u32 shaderFloat16, u32 shaderInt8, u32 middle[28], u32 timelineSemaphore, u32 bufferDeviceAddress,
        u32 bufferDeviceAddressCaptureReplay, u32 bufferDeviceAddressMultiDevice, u32 vulkanMemoryModel, u32 vulkanMemoryModelDeviceScope,
        u32 vulkanMemoryModelAvailabilityVisibilityChains, u32 shaderOutputViewportIndex, u32 shaderOutputLayer, u32 subgroupBroadcastDynamicId`],
    "VkPhysicalDeviceVulkan13Features": [53, `u32 robustImageAccess, u32 inlineUniformBlock, u32 descriptorBindingInlineUniformBlockUpdateAfterBind,
        u32 pipelineCreationCacheControl, u32 privateData, u32 shaderDemoteToHelperInvocation, u32 shaderTerminateInvocation,
        u32 subgroupSizeControl, u32 computeFullSubgroups, u32 synchronization2, u32 textureCompressionASTC_HDR,
        u32 shaderZeroInitializeWorkgroupMemory, u32 dynamicRendering, u32 shaderIntegerDotProduct, u32 maintenance4`],

    // Properties
    "VkPhysicalDeviceLimits": [null, `u32 maxImageDimension1D, u32 maxImageDimension2D, u32 maxImageDimension3D, u32 maxImageDimensionCube,
        u32 maxImageArrayLayers, u32 maxTexelBufferElements, u32 maxUniformBufferRange, u32 maxStorageBufferRange, u32 maxPushConstantsSize,
        u32 maxMemoryAllocationCount, u32 maxSamplerAllocationCount, u64 bufferImageGranularity, u64 sparseAddressSpaceSize,
        u32 maxBoundDescriptorSets, u32 maxPerStageDescriptorSamplers, u32 maxPerStageDescriptorUniformBuffers,
        u32 maxPerStageDescriptorStorageBuffers, u32 maxPerStageDescriptorSampledImages, u32 maxPerStageDescriptorStorageImages,
        u32 maxPerStageDescriptorInputAttachments, u32 maxPerStageResources, u32 maxDescriptorSetSamplers, u32 maxDescriptorSetUniformBuffers,
        u32 maxDescriptorSetUniformBuffersDynamic, u32 maxDescriptorSetStorageBuffers, u32 maxDescriptorSetStorageBuffersDynamic,
        u32 maxDescriptorSetSampledImages, u32 maxDescriptorSetStorageImages, u32 maxDescriptorSetInputAttachments,
        u32 maxVertexInputAttributes, u32 maxVertexInputBindings, u32 maxVertexInputAttributeOffset, u32 maxVertexInputBindingStride,
        u32 maxVertexOutputComponents, u32 maxTessellationGenerationLevel, u32 maxTessellationPatchSize,
        u32 maxTessellationControlPerVertexInputComponents, u32 maxTessellationControlPerVertexOutputComponents,
        u32 maxTessellationControlPerPatchOutputComponents, u32 maxTessellationControlTotalOutputComponents,
        u32 maxTessellationEvaluationInputComponents, u32 maxTessellationEvaluationOutputComponents, u32 maxGeometryShaderInvocations,
        u32 maxGeometryInputComponents, u32 maxGeometryOutputComponents, u32 maxGeometryOutputVertices,
        u32 maxGeometryTotalOutputComponents, u32 maxFragmentInputComponents, u32 maxFragmentOutputAttachments,
        u32 maxFragmentDualSrcAttachments, u32 maxFragmentCombinedOutputResources, u32 maxComputeSharedMemorySize,
        u32 maxComputeWorkGroupCount[3], u32 maxComputeWorkGroupInvocations, u32 maxComputeWorkGroupSize[3], u32 subPixelPrecisionBits,
        u32 subTexelPrecisionBits, u32 mipmapPrecisionBits, u32 maxDrawIndexedIndexValue, u32 maxDrawIndirectCount, f32 maxSamplerLodBias,
        f32 maxSamplerAnisotropy, u32 maxViewports, u32 maxViewportDimensions[2], f32 viewportBoundsRange[2], u32 viewportSubPixelBits,
        u64 minMemoryMapAlignment, u64 minTexelBufferOffsetAlignment, u64 minUniformBufferOffsetAlignment,
        u64 minStorageBufferOffsetAlignment, i32 minTexelOffset, u32 maxTexelOffset, i32 minTexelGatherOffset, u32 maxTexelGatherOffset,
        f32 minInterpolationOffset, f32 maxInterpolationOffset, u32 subPixelInterpolationOffsetBits, u32 maxFramebufferWidth,
        u32 maxFramebufferHeight, u32 maxFramebufferLayers, u32 framebufferColorSampleCounts, u32 framebufferDepthSampleCounts,
        u32 framebufferStencilSampleCounts, u32 framebufferNoAttachmentsSampleCounts, u32 maxColorAttachments,
        u32 sampledImageColorSampleCounts, u32 sampledImageIntegerSampleCounts, u32 sampledImageDepthSampleCounts,
        u32 sampledImageStencilSampleCounts, u32 storageImageSampleCounts, u32 maxSampleMaskWords, u32 timestampComputeAndGraphics,
        f32 timestampPeriod, u32 maxClipDistances, u32 maxCullDistances, u32 maxCombinedClipAndCullDistances,
        u32 discreteQueuePriorities, f32 pointSizeRange[2], f32 lineWidthRange[2], f32 pointSizeGranularity, f32 lineWidthGranularity,
        u32 strictLines, u32 standardSequenceLocations, u64 optimalBufferCopyOffsetAlignment, u64 optimalBufferCopyRowPitchAlignment,
        u64 nonCoherentAtomSize`],
    "VkPhysicalDeviceSparseProperties": [null, `u32 residencyStandard2DBlockShape, u32 residencyStandard2DMultisampleBlockShape,
        u32 residencyStandard3DBlockShape, u32 residencyAlignedMipSize, u32 residencyNonResidentStrict`],
    "VkPhysicalDeviceProperties": [null, `u32 apiVersion, u32 driverVersion, u32 vendorID, u32 deviceID, u32 deviceType,
        u8 deviceName[256], u8 pipelineCacheUUID[16], VkPhysicalDeviceLimits limits, VkPhysicalDeviceSparseProperties sparseProperties`],
    "VkPhysicalDeviceProperties2": [1000059001, "VkPhysicalDeviceProperties properties"],
    "VkPhysicalDeviceSubgroupProperties": [1000094000, "u32 subgroupSize, u32 supportedStages, u32 supportedOperations, u32 quadOperationsInAllStages"],
    "VkPhysicalDeviceDriverProperties": [1000196000, "u32 driverID, u8 driverName[256], u8 driverInfo[256], u8 conformanceVersion[4]"],
    "VkPhysicalDeviceFloatControlsProperties": [1000197000, `u32 denormBehaviorIndependence, u32 roundingModeIndependence,
        u32 shaderSignedZeroInfNanPreserveFloat16, u32 shaderSignedZeroInfNanPreserveFloat32, u32 shaderSignedZeroInfNanPreserveFloat64,
        u32 shaderDenormPreserveFloat16, u32 shaderDenormPreserveFloat32, u32 shaderDenormPreserveFloat64,
        u32 shaderDenormFlushToZeroFloat16, u32 shaderDenormFlushToZeroFloat32, u32 shaderDenormFlushToZeroFloat64,
        u32 shaderRoundingModeRTEFloat16, u32 shaderRoundingModeRTEFloat32, u32 shaderRoundingModeRTEFloat64,
        u32 shaderRoundingModeRTZFloat16, u32 shaderRoundingModeRTZFloat32, u32 shaderRoundingModeRTZFloat64`],
    "VkPhysicalDeviceMaintenance3Properties": [1000168000, "u32 maxPerSetDescriptors, u64 maxMemoryAllocationSize"],
    "VkPhysicalDeviceMaintenance4Properties": [1000413001, "u64 maxBufferSize"],

    // Memory and buffers
    "VkMemoryType": [null, "u32 propertyFlags, u32 heapIndex"],
    "VkMemoryHeap": [null, "u64 size, u32 flags"],
    "VkPhysicalDeviceMemoryProperties": [null, "u32 memoryTypeCount, VkMemoryType memoryTypes[32], u32 memoryHeapCount, VkMemoryHeap memoryHeaps[16]"],
    "VkBufferCreateInfo": [12, "u32 flags, u64 size, u32 usage, u32 sharingMode, u32 queueFamilyIndexCount, ptr pQueueFamilyIndices"],
    "VkMemoryRequirements": [null, "u64 size, u64 alignment, u32 memoryTypeBits"],
    "VkMemoryAllocateInfo": [5, "u64 allocationSize, u32 memoryTypeIndex"],
    "VkMemoryAllocateFlagsInfo": [1000060000, "u32 flags, u32 deviceMask"],
    "VkBufferDeviceAddressInfo": [1000244001, "u64 buffer"],

    // Pipelines
    "VkShaderModuleCreateInfo": [16, "u32 flags, u64 codeSize, ptr pCode"],
    "VkPushConstantRange": [null, "u32 stageFlags, u32 offset, u32 size"],
    "VkPipelineLayoutCreateInfo": [30, "u32 flags, u32 setLayoutCount, ptr pSetLayouts, u32 pushConstantRangeCount, ptr pPushConstantRanges"],
    "VkPipelineShaderStageCreateInfo": [18, "u32 flags, u32 stage, u64 module, ptr pName, ptr pSpecializationInfo"],
    "VkComputePipelineCreateInfo": [29, "u32 flags, VkPipelineShaderStageCreateInfo stage, u64 layout, u64 basePipelineHandle, i32 basePipelineIndex"],

    // Commands and their synchronization
    "VkCommandPoolCreateInfo": [39, "u32 flags, u32 queueFamilyIndex"],
    "VkCommandBufferAllocateInfo": [40, "u64 commandPool, u32 level, u32 commandBufferCount"],
    "VkCommandBufferInheritanceInfo": [41, "u64 renderPass, u32 subpass, u64 framebuffer, u32 occlusionQueryEnable, u32 queryFlags, u32 pipelineStatistics"],
    "VkCommandBufferBeginInfo": [42, "u32 flags, ptr pInheritanceInfo"],
    "VkBufferCopy": [null, "u64 srcOffset, u64 dstOffset, u64 size"],
    "VkMemoryBarrier": [46, "u32 srcAccessMask, u32 dstAccessMask"],
    "VkSemaphoreCreateInfo": [9, "u32 flags"],
    "VkQueryPoolCreateInfo": [11, "u32 flags, u32 queryType, u32 queryCount, u32 pipelineStatistics"],
    "VkSemaphoreTypeCreateInfo": [1000207002, "u32 semaphoreType, u64 initialValue"],
    "VkTimelineSemaphoreSubmitInfo": [1000207003, "u32 waitSemaphoreValueCount, ptr pWaitSemaphoreValues, u32 signalSemaphoreValueCount, ptr pSignalSemaphoreValues"],
    "VkSubmitInfo": [4, `u32 waitSemaphoreCount, ptr pWaitSemaphores, ptr pWaitDstStageMask, u32 commandBufferCount, ptr pCommandBuffers,
        u32 signalSemaphoreCount, ptr pSignalSemaphores`]
};
