# Architecture

How GradWeaver is built, one document per part: Moved from AGENTS.md on 2026-12-01; AGENTS.md has the rules and the map, this the details. The code is the authority where they differ, and the header comment of each file says what it holds.

- [core.md](core.md): dtypes, tensors, the graph and its op builder, ops and their reference kernels, master weights, composite ops, attention, scaled quantization, autodiff, random numbers, serialization
- [compiler-and-runtime.md](compiler-and-runtime.md): the interpreter and compiled steps, rewrite rules, the fallback policy, devices with memory of their own, diagnostics
- [cpu-backends.md](cpu-backends.md): the `"js"` and `"wasm"` backends, their kernels and threads
- [webgpu.md](webgpu.md): the `"webgpu"` backend
- [webgl.md](webgl.md): the `"webgl2"` and `"webgl"` backends
- [vulkan.md](vulkan.md): the `"vulkan"` backend: Vulkan through the runtime's FFI (Node, Deno, Bun), its device, and its compiler of WGSL into SPIR-V
- [cuda.md](cuda.md): the `"cuda"` backend: NVIDIA's driver through the same FFIs, its device and its launches as CUDA graphs, and its writer of `"vulkan"`'s SPIR-V as PTX
- [backend-features.md](backend-features.md): what each backend does and what it lacks: its capabilities, and every dtype and op by backend (those tables generated from the registries, `src/features/`)
- [model.md](model.md): the model's graph, several resources, remote peers, precision plans, saving and loading, export to PyTorch, layers and default names
- [formats.md](formats.md): the codecs of other tools' files (zip, pickle), and the seam of a second bundle
- [api.md](api.md): the public namespaces, as implemented

## Source layout

Files are small and hold one concern each: mostly 50 to 200 lines, none above 250 (but the declarations in `src/types/`, one namespace per file), each starting with a comment that says what it holds. A module that grew into several became a folder of the same name, whose `index.js` is its surface: code outside the folder imports that `index.js`, files inside import their siblings. Some `index.js` files register things as they load (ops, reference kernels, backend kernels, dtypes); their import order is deliberate, not alphabetical, so keep it. Every module must also load on its own, which `tests/unit/api/package.test.js` checks: a module that registers against ops (kernels, rewrite rules) imports the op definitions itself. Keep new code in this shape: a new family of ops, kernels, shaders, layers or metrics gets a file of its own next to its siblings, and a file that passes about 250 lines is split by its sections.

```
src/
    index.js, index.d.ts   public entry, and the declarations (the spec)
    types/                 the declarations of each namespace, one file each (shared.d.ts: shared types)
    errors.js, version.js
    build/                 npm run build: index.js (runs it, writes dist/), library.js (the bundles and their maps:
                           the full build, and the browser build, without the desktop backends),
                           website.js (dist/website/: the site bundled and minified), minify.js (HTML and CSS)
    dependency/            npm run dependency: what the tests and tools need, checked and got per platform;
                           index.js (runs it), args.js (the command line), platform.js (the platform from facts:
                           Windows, macOS, Linux with its distribution and package manager, WSL), facts.js (reads
                           them; quiet commands), plans.js (the commands that get each dependency on a platform),
                           checks.js (what is there), probes.js (the checks that need a package, in a process of
                           their own), report.js (what it prints: dependencies, test categories, exit code),
                           get.js (runs the planned commands); python/: find.js (the Python of a framework, also
                           the tests'), environments.js (.venvs/: what each holds, pip's commands), setup.js
    features/              npm run features: the generated tables of backend-features.md; index.js (runs it),
                           collect.js (what each backend does with each dtype and op, from the registries),
                           tables.js (as Markdown)
    uninstall.js, serve.js tools: npm run uninstall, npm run website
    website/               the website's test server, which serve.js runs: server.js (static files of a folder,
                           over HTTPS or HTTP), certificate.js (a self-signed certificate, in node:crypto alone),
                           trust.js (trusting it in Windows' store, or the commands for macOS and Linux);
                           demos/: data.js (the demos' data, from datasets/) and train.js (their weights)
    icons/                 the project icons: icon.svg, icon-256.png, origin.jpg
    core/
        dtype/             dtypes: registry.js (define, find, list), names.js (layouts in names such as int5),
                           build.js (dtypes from definitions), promote.js, values.js (casting), builtin.js
        packed/            codecs of packed dtypes: integer.js, float.js, table.js; packing.js (createPacked);
                           bfloat16.js (bfloat16's own loops, through float32's bits)
        tensor/            index.js (Tensor), storage.js (in host memory), device.js (on a GPU resource),
                           exchange.js (pixels and GPU buffers in and out), pixels.js (images and targets,
                           and the host's way), resize.js (fromPixels()'s size and fit)
        random.js, memory.js, naming.js, options.js (unknown options refused: of functions and
                           methods by a list of names, of the built-in classes by what each declares),
                           order.js (argSort's order of a row on the host: a scan, a heap of the k best,
                           a radix sort of float32 bits)
        graph/             graph.js (Graph, SymbolicTensor, Variable), builder.js (the op builder), shape.js,
                           batch.js; serialize.js with encoding.js and codebooks.js; decomposition.js (a
                           composite op's decomposition, as a graph of its own); copy.js (a model's pass
                           copied into another graph: a Computation's call, a model that nests it)
        compiler/          autodiff.js, fusion.js with fusion-order.js (the groups, and which needs which),
                           epilogues.js (products finished by the fused work after them), prologues.js
                           (reductions that read through the fused work before them), statistics.js
                           (a value's mean and variance as one unit), siblings.js (small fused
                           units of one shape merged), views.js (slices read where they are used),
                           hoist.js (the work on weights alone, kept between runs, split from the rest),
                           placement.js, rewrite.js, diagnostics.js; program/: a graph
                           as a program (build-program.js, program-builder.js, simplify.js: the exact
                           simplifications, fold.js: constant folding, lower.js: composite ops lowered, reshapes.js:
                           element-wise work before a reshape)
        runtime/           interpreter.js (the reference), step.js (what a step needs and is fed), turns.js
                           (the turns of a device's work)
            executable/    index.js (Executable: compile, run, plan), part.js (a part of a step: placed, fused,
                           planned, run), kept-work.js (the work on weights kept between runs, and when it
                           is done again) with kept-values.js (the values kept on a device, shared by its
                           steps), sides.js (where work runs: device or host),
                           coverage.js, notes.js, prepared-plans.js (per batch size), memory.js, units.js
                           (what the plans share about a unit), host-plan.js (the plan on a host-memory
                           device) and host-run.js (its run), with host-memory.js (operands in a "wasm" memory, arrays after
                           growth), device-plan.js, device-phases.js, device-run.js with device-inputs.js (what each
                           input is fed, read back, or not written again), kept-results.js (the results kept on
                           the device: copied, or handed over), tails.js (what a
                           step does after its turn), in-place.js (an assignment made in the variable's
                           buffer) and host-in-place.js (the same in host memory that holds the
                           variables), fallback.js (units on the fallback resource, each a step of its own)
            variables/     store.js (VariableStore), memory-store.js (MemoryVariableStore: in a "wasm" device's
                           memory), device-store.js (DeviceVariableStore), local.js (withOwn), renamed.js
                           (a view under other names: the averages), joined.js (a view of several stores
                           under prefixes: a Computation's models), values.js (starting values), stamps.js
                           (the stamps of variables' values, a new one at each write)
    ops/
        registry.js, attributes.js, rewrites.js; define.js (gw.ops.define: ops of the user's own)
        eager/             ops on tensors outside a model: index.js (gw.ops.eager, each op of the builder),
                           eager.js (an eager op: a Computation of one op, its steps kept in one cache),
                           computation.js (gw.ops.Computation), step.js (a call's graph and its Executable),
                           signature.js (what a step is compiled for, and where a call runs), cache.js
                           (StepCache: the steps kept, by signature), gradients.js (ops.gradients of a
                           Computation's call(): autodiff on its graph), models.js (a Computation's option
                           `models`: what it reads of each, where it runs them, their call queues, the view
                           of their stores), model-ops.js (the model ops of a call, and its pending writes),
                           record.js (what they make in one call: the variables, reads, inputs fed at each
                           run, training passes, writes), copy.js (the values given for a model's inputs,
                           checked, and their batch), predict.js (ops.predict: a model's prediction or training
                           pass), weights.js (ops.weights: the trained weights, and the reads a gradient
                           goes through), loss.js (ops.loss: fit()'s objective of a training pass),
                           update.js (ops.update: the model's optimizer, its state the model's)
        definitions/       one file per family of ops (math.js: pow, sin, rounding, erf, ...; logical.js:
                           equal, the logical ops, isNaN; pick.js: indexSelect, indexAdd, indexMax; along.js: takeAlong,
                           addAlong; sort.js: argSort; reduce.js: the reductions, argMax; scan.js: cumulativeSum; conv.js with
                           conv-shapes.js, the attributes and shape rules of 2 and 3 spatial axes;
                           resample.js with resample-taps.js, the tables of taps every kernel shares);
                           rules.js (the shared shape and dtype rules, checks, and helpers of gradients and
                           decompositions); composite/:
                           the ops defined by a decomposition (softmax.js, normalize.js, layer-ops.js,
                           matmul-transposed.js, einsum.js, max-grad.js, index-max-grad.js, attention.js,
                           attention-grad.js, attention-dropout.js: attention with dropout and its gradient,
                           recurrent.js, recurrent-grad.js: lstm and gru, a recurrent layer's whole
                           sequence, and their gradients, with recurrent-cells.js: the cells and the loop
                           over the steps, which the layers unrolled share,
                           elementwise.js: comparisons, trunc, clip, ...; activations.js: softplus, elu, ...;
                           arrange.js: flip, roll, tile, repeat, stack; pad.js; one-hot.js; reduce.js:
                           reduceMin, argMin, logSumExp, reduceAny, reduceAll; random.js: randomNormal;
                           conv3d.js: conv3d, its transpose and kernel gradient, with conv3d-taps.js;
                           pool.js: maxPool, avgPool, with pool-windows.js: windows of slices and reshapes;
                           pool-grad.js: maxPoolGrad, max pooling's gradient as one op;
                           resize.js; space-depth.js: spaceToDepth, depthToSpace; sort.js: sort, argTopK, topK)
        reference/         the reference kernels, one file per family, named as its definitions file;
                           registry.js, util.js (unary, binary, broadcasting, around(): a value around an
                           axis, pickSlices and addSlices: the loops of indexSelect and gather, indexAdd
                           and scatterAdd, smallestOf(): where a largest starts), functions.js (erf, round half to even, the floored remainder); index.js
                           registers them all
    backend/
        registry.js        gw.backend: backends and resources; resources.js: the resources, by id;
                           devices.js: choosing a GPU by index or name (a resource's `device`)
        desktop.js         the desktop backends, "cuda" and "vulkan", as the registry takes them;
                           desktop-stand-ins.js: their stand-ins, names that are never available,
                           which the browser build bundles in desktop.js's place
        interface.js       the backend interface version; plugins.js: gw.backend.registerKernel
        kernels.js         the kernel registry and kernel selection; kernel-dtypes.js: what a kernel
                           declares of its dtypes (storage, compute, accumulate), and casts around one
        cpu/               what the "js" and "wasm" backends share: device.js (CpuDevice: what their devices
                           share), the attention kernels' attention-bounds.js (the terms of ±0 their
                           products leave out), attention-softmax.js (the weights: masks, softmax per
                           dtype; the scores' gradient) and attention-dropout.js (the dropout's draws),
                           conv-work.js (the convolutions' work, and a kernel gradient's taps),
                           products.js (columnChunks(): a product of few rows split by runs of columns);
                           threads/: pool.js (the worker threads of a device), options.js (a pool
                           from a resource's options), start.js (starting them, workerUrl; how the
                           calling thread waits), worker.js (what a worker runs: it loads every kernel
                           of both), scratch.js (shared copies of a job's arrays), wide.js (a job's
                           arrays of 4 GiB, posted as their parts), jobs.js (the work they share),
                           run.js (when to use them)
        js/                index.js (the backend), device.js, emit.js (the generated loops) with
                           expressions.js (each element-wise op's JavaScript: EXPRESSION); kernels/:
                           reference.js, reduce.js, matmul.js with blocks.js (the products' register
                           blocks), conv.js with conv-blocks.js, kernel-gradient.js, conv-groups.js
                           (the loops of several groups: depthwise) and kernel-gradient-groups.js (their
                           kernel gradient), softmax.js,
                           normalize.js and max-grad.js with groups.js (walking a reduction's groups),
                           attention.js with attention-heads.js (a head's loops),
                           resample.js, top.js (argTopK: a heap of each row's k best), composite.js;
                           dtypes.js (what they declare of their dtypes; "wasm"'s too)
        wasm/              index.js (the backend), device.js (WasmDevice), memory.js (WasmMemory: the arena),
                           memories.js (WasmMemories: a device's memories, beyond the 4 GiB of one),
                           outside.js (the values larger than a memory, in buffers of their own),
                           together.js (a kernel's operands in one memory, for its call, or its
                           call in JavaScript),
                           threads.js (each thread's instances of the modules);
                           emit.js (the generator: fused element-wise groups as WebAssembly), its text in
                           elementwise-text.js (the ops, the function) and elementwise-operands.js (loads
                           and stores, broadcast inputs);
                           assembler/ (WebAssembly text to bytes: parse.js, numbers.js, opcodes.js, encode.js,
                           instructions.js, functions.js, module.js; index.js: assemble, compileModule);
                           kernels/ (register.js: what they share; text.js: what every module's text is
                           written with: counted loops, the memory, float32 lanes as doubles and back;
                           block-text.js: the blocks' shared text;
                           product-text.js, products.js, transposed-products.js (a batch of
                           products of transposes, read in place): the products; conv-text.js, kernel-gradient-text.js,
                           conv.js: the convolutions;
                           attention.js with attention-heads.js: attention; normalize.js with
                           normalize-text.js and lanes-text.js: normalization; reduce.js with
                           reduce-text.js: the reductions and max pooling's gradient)
        webgpu/            index.js (the backend), adapters.js (finding WebGPU, its adapters), probe.js (the probe's shader in
                           WGSL), dtypes.js (how the device holds each dtype); device/ (WebGpuDevice, with
                           buffers.js, commands.js, error-scopes.js, pipelines.js, reads.js, pixels.js, buffer-copies.js,
                           allocations.js: the buffers allocated and freed, nudges.js: empty submits while reads wait,
                           gathering.js: the work of submits that do not wait, sent as one, packed.js,
                           target.js: what its kernels are made for: the products' blocks, attention's subgroups and memory);
                           wgsl/ (shader.js, rounding.js, functions.js, math.js: exp, log,
                           division, erf, log1p, expm1, the remainder; pow.js; trig.js: sin and cos; indexing.js,
                           group-inputs.js: a fused group's loads, through views too, elementwise.js: the emitter); shaders/ (one file per family of ops; pixels.js;
                           tiled.js: the tiled product of the matrix products and the convolutions, its
                           blocks of results in blocks.js, its steps in two stages in tiled-stages.js, the order of its
                           workgroups in tiled-order.js;
                           attention-tiles.js, attention-grad-tiles.js, attention-keys-tiles.js and
                           attention-tile-parts.js: float32 attention and its gradient by tiles, where the
                           subgroups shuffle; statistics.js: a value's mean and variance, "vulkan"'s too;
                           recurrent.js, with recurrent-parts.js: lstm's and gru's whole sequence in one
                           dispatch, a workgroup a sample; recurrent-grad.js, with recurrent-gates.js:
                           their gradients, every step's gates recomputed, then the steps walked back;
                           recurrent-activations.js: the activations of both, as their ops calculate them;
                           sort.js: argSort's bitonic network, rows in workgroup memory, longer ones in passes;
                           depthwise.js: a depthwise convolution's kernel gradient by partial sums,
                           depthwise-conv.js: its forward and transposed ones by runs of positions;
                           stored.js: what a product stores, or the call of its finish, finish.js: the
                           element-wise work that finishes a convolution's or a product's results);
                           kernels/ (index.js registers every kernel, list.js: those of the ops that are not
                           element-wise, which "vulkan" registers too, helpers.js: kernels of one shader or
                           several, batch-sizes.js: shaders that serve any batch size, statistics.js: the
                           generator's kernel of a value's mean and variance, finished.js: convolutions
                           and products of float32 finished by the work after them, which ones and on
                           which kernel, "vulkan"'s too)
        webgl/             index.js (both backends), context.js (contexts, their limits, software renderers),
                           probe.js (the probe's shader in either dialect),
                           dtypes.js (the dtypes each kind of texels holds, and their conversions),
                           indices.js (int32 as indices on "webgl": where an instruction takes them on the GPU);
                           device/ (WebGlDevice, with allocations.js (freed textures kept for reuse), textures.js, programs.js (the most recently used kept), draws.js, copies.js, pixels.js,
                           buffer-copies.js,
                           reads.js, waiting.js, flushes.js: the flushes of submits that do not wait, scratch.js: kernels' shared textures, state.js: the context's state
                           its work needs);
                           glsl/ (dialect.js: GLSL ES 3.00 and 1.00, texels.js, functions.js with math.js, pow.js
                           and trig.js (as the WGSL ones), numbers.js, values.js
                           and rounding.js: values of every dtype, indexing.js, elementwise.js: the emitter);
                           shaders/ (products.js, products-packed.js, products-blocked.js, reduce.js, reduce-split.js,
                           last-workgroup.js: split sums in one pass, where the device has a fence of its scope,
                           shape.js, conv.js, conv-packed.js, conv-blocked.js, kernel-gradient.js,
                           kernel-gradient-packed.js, kernel-gradient-blocked.js, packing.js: what the packed, blocked
                           and split kernels share, gather.js, pick.js, along.js, sort.js: argSort, a draw per stage, random.js, scan.js: argMax and cumulativeSum,
                           groups.js with softmax.js, max-grad.js and normalize.js: composite ops, attention.js and
                           attention-grad.js; copies.js and pixels.js with sampling.js: the device's own shaders);
                           kernels/ (index.js registers every kernel, helpers.js: kernels of one draw or several)
        cuda/              index.js (the backend: every op; "auto" takes it first;
                           docs/plans/2026-12-15-cuda-backend.md, cuda.md), kernels.js ("vulkan"'s kernels,
                           registered for it), dtypes.js (each dtype held as "vulkan" holds it with every
                           feature), probe.js (the probe's kernel, PTX written by hand); ptx/ (the writer of
                           PTX from "vulkan"'s SPIR-V: index.js: writePtx() and the ISA of a target,
                           reader.js: the module, writer.js: registers, lines and values, control.js:
                           blocks, branches, phis and calls inlined, globals.js: variables and built-ins,
                           memory.js: loads, stores and access chains, arithmetic.js, conversions.js,
                           composites.js, glsl.js: GLSL.std.450, matrices.js: cooperative matrices as
                           ldmatrix and mma.sync, matrix-elements.js: work on each element of them,
                           atomics.js: atomics and fences, instructions.js: which
                           writes each, types.js;
                           then over the written kernel: blocks.js: its lines as blocks and back,
                           predicate.js: small branches as instructions under their predicates, speculate.js:
                           which of them run whatever the predicate, loads from a fallback address);
                           driver/ (index.js: NVIDIA's driver through ../gpu/ffi.js, functions.js: the
                           functions by meaning, the CUDA 13 profile of their symbols, versions.js: drivers
                           taken and refused, the PTX ISA of each, results.js: CUresult and CudaError);
                           device/ (CudaDevice, with context.js: the GPU's primary context, made current
                           for each call, and a fault that ends CUDA for the process, instance.js: the GPUs
                           and the choice of one, memory.js: device and pinned host memory in blocks,
                           buffers.js: the buffers, counted, and those freed, stream.js: the stream, submits as events,
                           polled, launches.js: kernels' launches held, and sent as a CUDA graph where the
                           same were sent before, transfers.js: through pinned staging memory, modules.js:
                           PTX compiled by the driver, launches, timing.js: the GPU time of each dispatch
                           where a tool asks, target.js: what kernels are made for, as "vulkan"'s)
        vulkan/            index.js (the backend: its device and its kernels, every op;
                           docs/plans/2026-12-15-vulkan-backend.md), dtypes.js (how the device holds each dtype:
                           its own width where it has the feature, and the type it is calculated in),
                           probe.js (the probe's shader, written with spirv/); driver/ (index.js: the Vulkan
                           loader, through ../gpu/ffi.js, functions.js: the functions' signatures,
                           structures.js: the structures'
                           members, layouts.js: their offsets and Structure, results.js: VkResult and VulkanError);
                           device/ (VulkanDevice, with target.js: what its kernels are made for: tiles, blocks,
                           float controls, instance.js: the instance and the GPUs, properties.js: what a GPU
                           has, open.js: the device and its features, memory.js: blocks of memory whose ranges
                           are the buffers, commands.js: recording, submits and the timeline semaphore,
                           waits.js: a submit's end, told by the GPU's write of its number into a word
                           of host memory, and the waits for it, queue.js: the queue, its command pool
                           and its semaphore, and a submit of command buffers to it, command-buffers.js:
                           command buffers begun, ended and taken back, gathering.js: the work of
                           submits that wait for nothing, sent as one,
                           hazards.js: which commands need a barrier, by the ranges they read and write,
                           replays.js: runs of dispatches seen before, executed from a command buffer
                           recorded once, timestamps.js: the GPU time of each dispatch where
                           device.timing asks for it, transfers.js: through staging memory, pipelines.js,
                           packed.js: its and "cuda"'s packed variables, ../../gpu/packed.js's);
                           spirv/ (enums.js: SPIR-V's
                           numbers, module.js: the builder of modules); wgsl/ (the compiler of the WGSL the GPU
                           backends write into SPIR-V, with f64, i64, u64 and the 8- and 16-bit integers, buffers
                           by their addresses in push constants: lexer.js, parser.js with statement-parser.js and
                           expressions.js, types.js, constants.js: folding, builder.js: FunctionBuilder and
                           values, evaluate.js, operators.js, conversions.js, builtins.js with atomics.js:
                           atomics and deviceFence(), access.js: indexing,
                           matrices.js: subgroup matrices as cooperative matrices, statements.js: control flow, program.js: the module's declarations, index.js:
                           compileWgsl()); kernels/ (index.js registers them through register.js, which
                           "cuda" registers them with too, WebGPU's list of kernels among them,
                           helpers.js: a source's pipeline and its kernels of one shader or several, elementwise.js: the emitter's EXPRESSION table and fused groups,
                           matrix-template.js: the products on the matrix units, matrix-passes.js: their
                           split sums, matrix-results.js: their
                           results written out, finished-products.js: products finished by the
                           element-wise work after them, finished-shaders.js: the convolutions and
                           products of float32 so finished, on WebGPU's kernels, reduction-prologues.js: split sums that work
                           out the element-wise work before them, statistics.js: a value's mean and
                           variance in one pass, matrix-product.js and
                           conv-matrices.js: matmul and the convolutions on it, conv-phases-matrices.js:
                           strided transposed convolutions by phases, conv-words.js: images of channels
                           not a multiple of 8, attention-matrices.js,
                           attention-grad-matrices.js, attention-keys-matrices.js and attention-parts.js: attention
                           and its gradient on them (float32 attention by tiles is WebGPU's shaders/),
                           shader.js: the Shader, which shares WebGPU's helpers of f32, math64.js with
                           trig64.js and f64.js: the functions of float64)
        gpu/               what every GPU backend can share: ffi.js (the runtime's FFI, Node's, Deno's or
                           Bun's, behind one interface, for the native backends' drivers), blocks.js
                           (memory in blocks whose ranges are buffers, as VMA keeps it), polls.js (waiting
                           for the driver between tasks), probe.js (the probe a device passes when its
                           resource is added: its checks and inputs, its run through the device, the verdict,
                           DeviceRefusedError's lines),
                           formats.js (how narrow floats and codebooks round; bitsOf()), packed.js (int8 and int4
                           variables that are not trained held in 8 and 4 bits, and their unpack kernel, for
                           "webgpu", "vulkan" and "cuda", each through device/packed.js),
                           dtypes.js (how a dtype's results are rounded, which sums of saturating
                           integers overflow), elementwise.js (what both emitters share: canEmit()
                           from a table of expressions, a node as a group of one; canView()),
                           geometry.js (what both write shaders from: a convolution's strides, padding and
                           dilations, attention's sizes, a reduction's kept and reduced axes),
                           math.js (float32 literals, polynomials, the constants of sin, cos, log1p, expm1, pow's log2),
                           trig.js (the exact reduction of large arguments of sin and cos, for both dialects),
                           tasks.js (nextTask(): yielding to the event loop without a timer's delay)
        remote/            index.js (the "remote" backend: a device that stands for another instance's
                           resource), channel.js (Channel), create-channel.js (createChannel), messages.js
                           (the wire format), parts.js (a message in parts, for a transport that limits
                           its size), connection.js (the handshake, requests and their answers), link.js
                           (the link's bandwidth and latency, from the times the answers carry)
    model/                 index.js (create, load), model.js (Model), fit.js (fit()'s epochs), monitor.js
                           (early stopping, reduceOnPlateau), queue.js (the order of calls), computation-side.js
                           (what a Computation reads of a model, ops.predict()) with computation-training.js
                           (what a loop of one's own over it takes: the training pass, the objective, the
                           optimizer's update, its count), nested-side.js (what a Nested layer reads of the
                           model it holds: its passes cut where `outputs` says, its weights, their values),
                           runner.js (passes, counters: counters.js) with runner-reports.js (distribution() and plan()) and runner-generation.js
                           (generation's steps, the Computations it keeps, rows moved), steps.js (starting a step
                           or a prediction), sharing.js (how the resources share the work), replicas.js (making a model's
                           replicas, dropping removed ones), replica.js (a resource's steps and variables),
                           single.js (one resource), parallel.js (several resources), share-runs.js (a step on the
                           shares of a batch), phase-steps.js (the phases' steps in turn on one replica),
                           phase-cycle.js (which phases run on a batch: `every`), objective-weights.js
                           (setObjectiveWeights()), predict-inputs.js (the inputs a prediction needs),
                           averages.js (reading the weights' averages in the weights' place), together.js (steps that
                           run at the same time), batch-shares.js (splitting a batch, averaging), model-pass.js (a pass
                           of a model over a dataset), pass.js (its steps one after another), batches.js (a pass's batches), pause.js (giving the thread back), values.js
                           (variables on their way between replicas), places.js (where the tensors a step
                           takes are), compile.js, feeds.js, checks.js, save.js (export's files), import-model.js
                           (what import() and importWeights() read, told by the bytes), formats.js (the formats
                           told from a file's first bytes, or named by `format`), load.js (.gw files),
                           quantize.js, weights.js (getWeights, setWeights), summary.js (the layers and parameters),
                           notes.js (what diagnostics() lists)
        generation/        text generation: index.js (generate()), stepper.js (the decoding pass token by
                           token, the prompt at once, a full context), steps.js (the steps it runs, prompts
                           and states as tensors), held.js (the held inputs given), rows.js (the rows of what
                           it holds moved: reorder()), decoder.js (model.decoder()), generate.js, sampling.js
                           (temperature, topK, topP, on core/order.js), beams.js (beam search: its candidates
                           taken on the device, its loop), books.js (its bookkeeping, as transformers')
        remote/            remote peers: remote-replica.js (a replica whose steps run on another instance),
                           peer.js (offerResources: answering that instance), peer-replica.js (its replica here),
                           remote-store.js (its variables, and values its stages keep there)
        distribution/      the option `distribution`: options.js, measure.js (a resource's speed and connection);
                           replicas: balanced.js, shares.js (dividing a batch), speed-shares.js (by measured
                           speed), router.js and jobs.js (evaluation and predictions to who is free);
            sections/      place.js (a section for every node), stages.js, cut.js (a graph per section), costs.js,
                           partition.js (where to cut), plan.js (deciding and compiling), stage.js and
                           sections.js (running them), kept.js (the states and held values of generation,
                           kept on their sections), store.js (the variables of all sections)
        build/             the model's graph: index.js (buildModel), layers.js, forward.js (the passes through
                           the layers), losses-metrics.js, finish.js (objective, gradients, optimizer update),
                           split.js (the training step of several resources), accumulate.js (gradient
                           accumulation), loss-scale.js (loss scaling: the objective scaled, the update
                           checked and skipped), decoding.js (the decoding pass of generation), held.js (what
                           it holds of a model that writes one of several inputs), saved.js (saveParts,
                           rebuildModel), description.js (a saved model's description: its passes, moving and
                           checking it), upgrade.js (nodes of older op versions upgraded), updates.js (a shared
                           layer's state updates, one assignment per variable), nested.js (where the
                           weights of the models that Nested layers hold start: their values, `incoming`;
                           their layers in the description), options.js, scope.js
        file/              the model.gw format: format.js, writer.js, reader.js
        pytorch/           export to PyTorch: index.js, module.js (model.py), forward.js, ops.js,
                           spatial.js (convolutions, pooling and resampling), helpers.js (Python), names.js,
                           dtypes.js
        safetensors/       safetensors files: index.js, reader.js (the header
                           checked before anything is read), writer.js (for the PyTorch export), dtypes.js
        onnx/              ONNX: schema.js (its messages' field numbers); export/ (index.js: writeOnnx, emit.js:
                           the walk, ops.js, spatial.js: convolutions and pools, picks.js: gathers, sums along an axis, argSort as TopK, resampling,
                           graph.js: nodes, initializers); import/ (index.js: importOnnx, read.js: the
                           ModelProto, tensors.js: a tensor's values, context.js: a pass's translation, fold.js:
                           what is known at import, layout.js: the layout pass, weights.js: variables and sources, tensor-file.js: the
                           initializers for readTensors(); ops/: the table, a file per family, attention.js:
                           attention written out read as the op, resize.js:
                           Resize by tables, picks.js: GatherElements, ScatterElements and TopK)
        keras/             Keras 3's .keras files: index.js (openKeras, readKeras), config.js (the dialects,
                           options), structure.js (the layers made and connected), weights.js (the vars of
                           model.weights.h5), import-weights.js (importWeights, readTensors), compile.js,
                           state.js (weights' plans, Adam's state); layers/: the mapping, a file per family;
                           export/ (index.js: writeKeras, config.js: the configuration, kerasOrder)
        tfjs/              TensorFlow.js's layers format: read.js (model.json and its shards), export.js
        npy/               NumPy's .npy and .npz as files of tensors (index.js: openNumpy, writeNpz)
        torch-file/        PyTorch's files (torch.save's): index.js (openTorchFile), records.js (the tensors and the
                           state dict among the pickle's records), modules.js (whole modules, TorchScript, what
                           is skipped), allowlist.js, storages.js, legacy.js (the format before 1.6), dtypes.js,
                           writer.js (as torch.save writes a state dict);
                           shards.js beside it (sharded checkpoints)
        import/            importWeights() of a safetensors file: index.js (options, checks, copying),
                           gradweaver.js (keys of GradWeaver's layout), pytorch.js (torch.nn's layouts by
                           layer type), convert.js (permutations, gates, sums), groups.js (each weight placed
                           once the tensors it is made of are read)
    layers/                layer.js (Layer), inner.js (buildInner, requireOwnLayer: the layers that hold
                           layers), options.js (the option checks the layers share:
                           requireBoolean, requireCount, requirePositive, requireNotNegative, requireInteger); core.js, reshaping.js (Reshape, Permute,
                           RepeatVector), spatial.js (sizes; sequence, image and volume checks),
                           activation.js (Activation, ReLU, LeakyReLU, PReLU, ELU, Softmax),
                           dropout.js (with SpatialDropout1D/2D/3D),
                           noise.js (GaussianNoise, GaussianDropout, AlphaDropout),
                           resizing.js (Resize, SpaceToDepth, DepthToSpace), borders.js (Cropping1D/2D/3D,
                           ZeroPadding1D/2D/3D),
                           embedding.js (with PositionEmbedding), merging.js (Add, Concatenate,
                           Subtract, Multiply, Average, Maximum, Minimum, Dot), mask.js (PaddingMask),
                           wrappers.js (TimeDistributed)
        normalization/     shared.js (the axes, the input in a float, the parameters), batch.js
                           (BatchNormalization), layer-normalization.js (LayerNormalization), group.js
                           (GroupNormalization), length.js (RMSNormalization, UnitNormalization,
                           toUnitLength), index.js
        conv/              convolution.js (Convolution: options, 1-D as a row, the bias),
                           conv.js (Conv1D, Conv2D, Conv3D), transpose.js (Conv1DTranspose,
                           Conv2DTranspose, Conv3DTranspose; transposedAxis: Keras's sizes), depthwise.js (DepthwiseConv1D/2D,
                           SeparableConv1D/2D), index.js
        pooling/           windows.js (MaxPooling1D/2D/3D, AveragePooling1D/2D/3D: maxPool, avgPool),
                           global.js (GlobalMaxPooling1D/2D/3D, GlobalAveragePooling1D/2D/3D), index.js
        attention/         inputs.js (what the attention layers are connected to, their shared options),
                           heads.js (AttentionHeads: projections into heads, attend()), multi-head.js
                           (MultiHeadAttention), grouped.js (GroupQueryAttention), scored.js (Attention,
                           AdditiveAttention), rotary.js (rotary positions: the rotation of queries and keys),
                           steps.js (a step of attention in the decoding pass: causal, or to held sequences)
        recurrent/         recurrent.js (Recurrent: the variables, the op of a whole sequence or the steps unrolled, masks), cells.js
                           (SimpleRNN, LSTM, GRU: one step each), bidirectional.js (Bidirectional)
        nested/            index.js (Nested: a model inside another, its options and checks), pass.js (the
                           held model's pass copied into the graph: core/graph/copy.js), weights.js (its
                           weights as variables of the model that holds the layer)
    metrics/               metric.js (Metric), accuracy.js, top-k.js, class-counts.js (ClassCounts: the counts
                           per class that the next two follow from), precision-recall.js (Precision, Recall,
                           F1), iou.js (MeanIoU), auc.js, regression.js
    optimizers/            optimizer.js (Optimizer: clipping, weight decay, updateEach() around a rule,
                           running averages), sgd.js,
                           rmsprop.js, adagrad.js, adadelta.js, adam.js (Adam, AMSGrad), adamw.js, adamax.js,
                           nadam.js, lion.js, numbers.js (checking numeric options, the losses' and
                           metrics' too), loss-scale.js (the option lossScale), settings.js (saving
                           built-in optimizers)
        schedules/         schedule.js (LearningRateSchedule), decay.js (ExponentialDecay, InverseTimeDecay),
                           piecewise.js (PiecewiseConstantDecay, PolynomialDecay), cosine.js (CosineDecay,
                           CosineDecayRestarts), settings.js (saving built-in schedules)
    data/                  dataset.js (Dataset), sample.js (a loaded sample's life), stack.js (batches),
                           cache.js (the samples kept, on a GPU and the host), memory-size.js ("32MB"),
                           tensor-files.js (readTensors(), readSafetensors()), write-tensors.js (writeTensors())
        tokenizers/        index.js (gw.data.tokenizers), byte-pair.js (BytePair: GPT-2's and CLIP's), merges.js (the
                           merges table, merging a word), words.js (how each kind cuts a text into words), bytes.js
                           (the bytes as GPT-2's characters), word-piece.js (WordPiece: BERT's), basic.js (BERT's
                           basic tokenization), json.js (a tokenizer.json), special.js (special tokens, the options,
                           padding), stream.js (the streaming decoders)
    losses/                index.js (gw.losses), loss.js (Loss, and what the built-in ones share), regression.js,
                           cross-entropy.js (with KLDivergence), focal.js, hinge.js, segmentation.js (Dice,
                           Tversky), classes.js (the axis of classes; class numbers as targets, the class
                           named, ignoreClass), weights.js (the bases of the losses with classWeights or
                           positiveWeight)
    compiler/              index.js: gw.compiler (registerRewrite; the compiler itself is core/compiler/)
    precision/             gw.precision: index.js (planOf, apply), tensors.js (a saved model's weights and layer
                           outputs), plan.js (checking plans), edit.js (applying one to the saved graph), earlier.js (an earlier
                           plan's casts, which a new plan replaces),
                           model.js (a model's parts and values; models made of edited forms), suggest.js with
                           goal.js, candidates.js and search.js; uniform.js (the compile option precision)
    formats/               the codecs of other tools' files (formats.md): load.js (formats(): the seam), index.js,
                           limits.js, byte-reader.js (any source, front to back), part-reader.js (a Uint8Array
                           or a Blob, at any offset), half.js (float16's bits as a number); zip/ (records.js, reader.js: by the directory, stream.js: front to back,
                           inflate.js, crc32.js, writer.js), pickle/ (reader.js: the machine, text.js: protocol
                           0's text forms, values.js, writer.js: protocol 2), protobuf/ (writer.js, reader.js), hdf5/
                           (index.js: openHdf5, file.js: the superblock, headers.js: object headers,
                           messages.js, groups.js, values.js: datatypes and chunks, bytes.js, writer.js), npy.js
    activations/           index.js (gw.activations), shared.js (inDType, onFloats, leakyRelu: what the
                           layers, losses and optimizers use too)
    regularizers/          index.js (gw.regularizers: the base class, L1, L2, L1L2)
    initializers/, dtypes/
```

The tests, sorted by what they need ([testing-and-tools.md](testing-and-tools.md#the-categories-and-the-runner)):

```
tests/
    run.js                 npm test: picks categories, builds where they test dist/, runs node --test on them
    categories.js          the categories (plain data), and COVERS: what --changed runs for a changed path
    runner/                plan.js (arguments into a plan), changed.js (changed paths into tests), repository.js
    unit/                  the library's parts on the CPU, from src/: core/, ops/, compiler/, backends/, layers/,
                           training/, model/, api/, tools/
    conformance/           the conformance sweep on the CPU
    gpu/                   the WebGPU cases in Node, a group of cases/webgpu/ a file (webgpu-node.js runs them)
    vulkan/                the Vulkan cases in Node, a group of cases/vulkan/ a file (vulkan-node.js runs them),
                           and in Deno and Bun (vulkan-runtime.mjs)
    cuda/                  the CUDA cases in Node, a group of cases/cuda/ (or cases/vulkan/) a file
                           (cuda-node.js runs them)
    browser/               what Playwright opens: browser-pages.js (the server, the pages' tests),
                           browser-launch.js (the engines' browsers, launched and ended), pages/ (the pages)
    reference/             comparisons with Keras and PyTorch
    zoo/                   the model zoo: a file per model beside PyTorch's own implementation; harness/ (the
                           PyTorch side, the comparisons, the backends), python/ (PyTorch's side: zoo.py and
                           a module per source of models, vision.py for torchvision's), models/ (the ports)
    datasets/, package/, website/   the downloaded datasets; the bundles in dist/; the website
    helpers/               what tests of several categories share
    cases/                 cases that run in several places: conformance/, webgpu/, webgl/; vulkan/, cuda/
    bench/                 the benchmarks (not tests)
```
