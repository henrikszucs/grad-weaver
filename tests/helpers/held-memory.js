// What a GPU resource holds of the GPU's memory, counted where the memory is made and freed: the
// application's GPUDevice for "webgpu" (its buffers, staging ones too), and the driver, wrapped,
// for "vulkan" (vkAllocateMemory, vkFreeMemory) and "cuda" (cuMemAlloc, cuMemHostAlloc and their
// frees): blocks, staging memory and the frees that wait for work, which gw.memory(), counting
// what is asked for, does not see. Each backend's modules are imported only for it, so that a
// browser loads no FFI. Free of Node.

/**
 * Starts counting for `backend`: { options, held(), restore() }. The resource is added with
 * `options` (spread into addResource()'s); held() is the bytes held, made and not freed since the
 * count started; restore() ends the count. Every device of the backend made in the meantime is
 * counted: the cases add one.
 */
export async function countedMemory(backend) {
    if (backend === "webgpu") {
        return webgpuCount();
    }
    if (backend === "vulkan") {
        return vulkanCount();
    }
    if (backend === "cuda") {
        return cudaCount();
    }
    throw new Error(`countedMemory() does not count the memory of "${backend}".`);
}

const total = (live) => [...live.values()].reduce((sum, bytes) => sum + bytes, 0);

// The application's GPUDevice, its buffers counted from creation to destroy().
async function webgpuCount() {
    const { findGPU } = await import("../../src/backend/webgpu/adapters.js");
    const device = await (await (await findGPU()).requestAdapter()).requestDevice();
    const live = new Map();
    const create = device.createBuffer.bind(device);
    device.createBuffer = (descriptor) => {
        const buffer = create(descriptor);
        live.set(buffer, descriptor.size);
        const destroy = buffer.destroy.bind(buffer);
        buffer.destroy = () => {
            live.delete(buffer);
            destroy();
        };
        return buffer;
    };
    return { "options": { device }, "held": () => total(live), "restore": () => device.destroy() };
}

// Vulkan's memory, by the handle vkAllocateMemory gives and vkFreeMemory takes, its size read from
// the VkMemoryAllocateInfo it was made with. The devices read the driver's functions at each call.
async function vulkanCount() {
    const { openDriver } = await import("../../src/backend/vulkan/driver/index.js");
    const { layoutOf } = await import("../../src/backend/vulkan/driver/layouts.js");
    const driver = await openDriver();
    const real = driver.vk;
    const sizeAt = layoutOf("VkMemoryAllocateInfo").members.get("allocationSize").offset;
    const live = new Map();
    driver.vk = new Proxy(real, {
        get(functions, name) {
            if (name === "vkAllocateMemory") {
                return (device, info, allocator, handle) => {
                    const result = functions.vkAllocateMemory(device, info, allocator, handle);
                    if (result === 0) {
                        live.set(handle[0], Number(new DataView(info.buffer, info.byteOffset).getBigUint64(sizeAt, true)));
                    }
                    return result;
                };
            }
            if (name === "vkFreeMemory") {
                return (device, memory, allocator) => {
                    live.delete(memory);
                    return functions.vkFreeMemory(device, memory, allocator);
                };
            }
            return functions[name];
        }
    });
    return { "options": {}, "held": () => total(live), "restore": () => (driver.vk = real) };
}

// CUDA's device and pinned host memory, by address. A device takes the driver's functions as it
// is made: the resource is added after the count starts.
async function cudaCount() {
    const { openDriver } = await import("../../src/backend/cuda/driver/index.js");
    const driver = await openDriver();
    const real = driver.cu;
    const live = new Map();
    const made = (allocate) => (address, size, ...rest) => {
        const result = allocate(address, size, ...rest);
        if (result === 0) {
            live.set(address[0], Number(size));
        }
        return result;
    };
    const freed = (free) => (address) => {
        live.delete(address);
        return free(address);
    };
    driver.cu = { ...real, "allocate": made(real.allocate), "allocateHost": made(real.allocateHost), "free": freed(real.free), "freeHost": freed(real.freeHost) };
    return { "options": {}, "held": () => total(live), "restore": () => (driver.cu = real) };
}
