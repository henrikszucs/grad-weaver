// The `data` namespace: tensors, the samples that a dataset's loader returns, datasets, reading
// and writing tensor files, and the tokenizers.

/// <reference lib="esnext.disposable" />

import { ChunkCallback, DType, DTypeLike, ModelSource, Shape, TypedArray } from "./shared.js";

export namespace data {
    export interface TensorOptions {
        /** Default: taken from the typed array; "float32" for a plain array. */
        dtype?: DTypeLike;
    }

    /**
     * The format of the application's texture, in WebGPU's names. An 8-bit one holds the numbers
     * 0 to 255 (a WebGL texture of RGBA and UNSIGNED_BYTE is "rgba8unorm"); a float one, the
     * values themselves.
     */
    export type PixelFormat =
        | "rgba8unorm" | "rg8unorm" | "r8unorm"
        | "rgba16float" | "rg16float" | "r16float"
        | "rgba32float" | "rg32float" | "r32float";

    /**
     * The application's WebGL texture, of the context of a "webgl2" or "webgl" resource,
     * described as WebGL cannot tell: its size, and its format (default "rgba8unorm").
     */
    export interface WebGlTexture {
        texture: object;
        width: number;
        height: number;
        format?: PixelFormat;
    }

    /** RGBA bytes, four a pixel, row by row from the top: an `ImageData`, or an object of its shape. */
    export interface PixelData {
        data: Uint8ClampedArray | Uint8Array;
        width: number;
        height: number;
    }

    /**
     * An image that a canvas draws, by what it has: an image, a video (its current frame), a
     * canvas, an `ImageBitmap` or a `VideoFrame`.
     */
    export type PixelImage =
        | { naturalWidth: number; naturalHeight: number }
        | { videoWidth: number; videoHeight: number }
        | { displayWidth: number; displayHeight: number }
        | { width: number; height: number };

    /**
     * The application's GPUTexture, of the device of a "webgpu" resource, by what it has. One a
     * tensor reads has the usage TEXTURE_BINDING; one it draws into, RENDER_ATTACHMENT (as a
     * canvas's current texture has, of "bgra8unorm" or "rgba8unorm").
     */
    export interface GpuTexture {
        createView(descriptor?: any): any;
        width: number;
        height: number;
        format: PixelFormat | "bgra8unorm" | (string & {});
        usage: number;
    }

    /** The application's GPUBuffer, of the device of a "webgpu" resource, by what it has. */
    export interface GpuBuffer {
        size: number;
        usage: number;
        mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
    }

    /**
     * A buffer of the application that a tensor is copied from and to: a GPUBuffer (`GpuBuffer`)
     * of a "webgpu" resource's device, or a WebGLBuffer of a "webgl2" resource's context (the
     * application's, `device: gl`), not one bound as an index buffer.
     */
    export type ApplicationBuffer = GpuBuffer | object;

    export interface BufferOptions {
        /** The "webgpu" resource of the buffer's device, or the "webgl2" resource of its context. */
        resource: string;
        /** "float32" (the default), "int32", "uint32" or "bool" (0 or 1): 4 bytes a value. */
        dtype?: "float32" | "int32" | "uint32" | "bool";
        /** Where the values start in the buffer, in bytes: a multiple of 4. Default: 0. */
        offset?: number;
    }

    /**
     * What `Tensor.fromPixels()` reads: an image (`PixelImage`), an `ImageData` (`PixelData`,
     * the one source without a browser), or a texture of the resource: the application's WebGL
     * texture of its context (`WebGlTexture`), or its GPUTexture of its device (`GpuTexture`).
     */
    export type PixelSource = PixelData | WebGlTexture | GpuTexture | PixelImage;

    /**
     * What `toPixels()` draws into: an `ImageData` (`PixelData`, filled in place); a canvas, a 2D
     * one from any tensor, or the WebGL canvas of the tensor's resource from a tensor there; or
     * the application's texture of the tensor's resource, one it can render into: a WebGL
     * texture, or a GPUTexture (a WebGPU canvas's current texture, say).
     */
    export type PixelTarget = PixelData | WebGlTexture | GpuTexture | { getContext(contextId: string, options?: any): any; width: number; height: number };

    export interface PixelOptions {
        /** Where the tensor is made: "host" (the default) or a resource id, as `Tensor.to()`. */
        resource?: string;
        /** The first `channels` of R, G, B and A. Default: 3. */
        channels?: 1 | 2 | 3 | 4;
        /** Default: "float32". An integer dtype takes the nearest integer of a value (half up). */
        dtype?: DTypeLike;
        /**
         * The tensor's [height, width], the image resized to it as `fit` says: bilinear, with
         * half-pixel centres (as PyTorch's `interpolate(align_corners=False)` and TensorFlow 2's
         * `resize`), each channel on its own, the edges clamped; computed alike on the GPU and
         * the host, within float32. Default: the image's own size.
         */
        size?: [number, number];
        /**
         * How the image fills `size` where their aspects differ, as CSS's `object-fit`: "fill"
         * (the default) stretches it; "cover" scales it to cover the size, the middle kept and
         * the rest of the longer side cut off; "contain" scales it to fit inside, in the middle,
         * the rest 0 (every channel): the pixels whose centres are outside the image (one on
         * its left or top edge is inside, one on its right or bottom edge outside), the same
         * pixels on the GPU and the host.
         */
        fit?: "fill" | "cover" | "contain";
        /**
         * How `size` is reached: "bilinear" (the default) weighs the four nearest pixels;
         * "nearest" takes the pixel under each target pixel's centre (the later one where a
         * centre is on an edge, as PyTorch's "nearest-exact"), so that every value is one the
         * image has, for masks and labels, exactly alike on the GPU and the host; "area" takes
         * the mean of the pixels each target pixel's square covers, each weighted by the part
         * covered (as TensorFlow's "area"), which does not alias when shrinking much.
         */
        interpolation?: "bilinear" | "nearest" | "area";
    }

    export class Tensor {
        /**
         * For a packed dtype, the values are rounded to the nearest ones it can hold.
         * A typed array that already has the tensor's dtype is used as it is, without a copy:
         * do not change it afterwards. Everything else is copied (a plain array, a typed
         * array of another type, any data for "bool" or a packed dtype).
         */
        constructor(data: TypedArray | number[], shape: Shape, options?: TensorOptions);
        readonly shape: Shape;
        readonly dtype: DType;
        readonly disposed: boolean;
        /**
         * Where the values are: "host" (JavaScript memory, where the constructor puts them), or
         * the id of a GPU resource ("webgpu", "webgl2", "webgl") whose memory holds them. A
         * tensor on a resource is a model's input there without being uploaded, and `predict()`
         * gives its outputs there when every input is there; `data()` and `bytes()` read it
         * back. When the resource is removed, the tensor's calls reject with a
         * `ResourceLostError`, except `dispose()`.
         */
        readonly resource: string;
        /**
         * Creates a tensor from its stored bytes, as returned by `bytes()`: the typed array's
         * bytes for a native dtype, the packed codes for a packed dtype. The bytes are copied.
         */
        static fromBytes(bytes: Uint8Array, shape: Shape, dtype: DTypeLike): Tensor;
        /**
         * Reads the values back as numbers, optionally converted. For a packed dtype the
         * numbers come in a Float32Array, or in a Float64Array if a float32 cannot hold them
         * exactly (integers, and floats with a wide exponent).
         */
        data(dtype?: DTypeLike): Promise<TypedArray>;
        /** Reads the stored bytes: the compact form, for saving or sending. */
        bytes(): Promise<Uint8Array>;
        /**
         * A new tensor with the same values on a resource: "host", or a resource id. A CPU
         * resource ("js", "wasm") computes in host memory, so a tensor for it is on the host; a
         * GPU resource must be able to hold the dtype (not "float64"), and a "remote" one holds
         * none. This tensor stays as it is.
         */
        to(resource: string): Promise<Tensor>;
        /**
         * A tensor of the pixels of an image, [height, width, channels], or of an array of images
         * of one size, [n, height, width, channels] (what `predict()` takes): their stored
         * numbers, 0 to 255 for 8-bit formats (images, video, canvases), the values for float
         * formats, rows from the top of an image (row 0 of a texture first); alpha as stored, not
         * premultiplied. On a GPU resource the image is uploaded and converted there, without the
         * host; on the host it is drawn into a 2D canvas and read (an `ImageData` is taken as it
         * is). A pixel that is not opaque may differ by a rounding between the two.
         */
        static fromPixels(source: PixelSource | PixelSource[], options?: PixelOptions): Promise<Tensor>;
        /**
         * Draws this tensor, [height, width, channels] or [1, height, width, channels], into a
         * target of that size: 1 channel as gray, 2 as gray and alpha, 3 as color, 4 as color
         * and alpha, an absent alpha opaque; the first row at the top of a canvas, in row 0 of a
         * texture. An 8-bit target stores each value rounded and kept within 0 to 255 (NaN as 0);
         * a float target, the value. A tensor on a GPU draws into its resource's texture or canvas
         * there, without the host; otherwise the values are read back.
         */
        toPixels(target: PixelTarget): Promise<void>;
        /**
         * A tensor on a "webgpu" or "webgl2" resource of the values in the application's buffer
         * there (`ApplicationBuffer`; a GPUBuffer with the usage COPY_SRC), as they are, from
         * `offset` on, copied there without the host.
         */
        static fromBuffer(buffer: ApplicationBuffer, shape: Shape, options: BufferOptions): Promise<Tensor>;
        /**
         * Copies this tensor, on a "webgpu" or "webgl2" resource, into the application's buffer
         * there (`ApplicationBuffer`; a GPUBuffer with the usage COPY_DST), its values as they are
         * (float32, int32, uint32, or bool as 0 or 1: 4 bytes each), from `offset` on (a multiple
         * of 4). On "webgl2", by transform feedback: the resource unbinds the buffer from the
         * context's other targets first, and the application binds it again.
         */
        toBuffer(buffer: ApplicationBuffer, options?: { offset?: number }): Promise<void>;
        /** Frees host and device memory. Safe to call more than once. */
        dispose(): void;
        [Symbol.dispose](): void;
    }

    /** One sample, without a batch dimension. Use arrays for models with several inputs or outputs. */
    export interface Sample {
        x: Tensor | Tensor[];
        /** The targets, one per model output. None for a model that trains in phases. */
        y?: Tensor | Tensor[];
        /**
         * How much the sample counts in the losses: a number of 0 or more, for a model created with
         * `sampleWeights: true` (any other refuses it). Metrics count every sample alike. Default: 1.
         */
        weight?: number;
    }

    /**
     * A size of memory: a number of bytes, or a string of a number and a unit, which count in
     * 1024s as memory sizes usually do: "512", "512B", "64k", "32MB", "32MiB", "1.5GB" (case does
     * not matter; "MB" and "MiB" are both 2^20 bytes).
     */
    export type MemorySize = number | string;

    /** An option that is none of these (a misspelt one, say) is refused with a TypeError. */
    export interface DatasetOptions {
        /** Seed for `shuffle` and `split`: an integer from 0 to 4294967295. Default: 0. */
        seed?: number;
        /**
         * The memory that loaded samples may take, kept for later passes: a size for each place,
         * or `{ host, gpu }`, a size each (the `gpu` one per GPU resource). Samples are counted as
         * their place really allocates them (a GPU holds an int8 in 32 bits, a texture whole
         * rows). When a model on one GPU resource trains or evaluates on the dataset, a new sample
         * is kept on that GPU while its budget lasts (moved there: a batch of such samples is
         * stacked there and not uploaded again), then on the host while that budget lasts; else
         * it is loaded again when next needed. A sample the loader put on a GPU stays there while
         * that GPU's budget lasts, else it is read back to the host's. Samples kept on a resource
         * that is removed are loaded again. `remote`: the memory samples may take on each other
         * instance a model trains on ("remote" resources): a sample a replica there computes
         * travels once and is kept there while this budget, and the other instance's
         * `cacheMemory` (`backend.offerResources`), last; later steps name it by number, and give
         * that replica first the samples it holds (the batch is the same; only which resource
         * computes which of its samples differs). Nothing kept there is dropped until the model
         * is disposed. Default: 0 (nothing is kept).
         */
        cacheMemory?: MemorySize | { host?: MemorySize; gpu?: MemorySize; remote?: MemorySize };
        /** Samples per batch. Default: 1. */
        batch?: number;
        /**
         * Reorder the definitions before every epoch of training. Default: false. The order
         * follows the seed and the number of epochs the model has trained, so it is new in
         * every epoch, also over several calls of `fit`. Evaluation always uses the same order.
         */
        shuffle?: boolean;
        /** Skip a last batch that is smaller than `batch`. Default: false. */
        dropRemainder?: boolean;
        /** Loader calls that may run at once. Default: 1. */
        concurrency?: number;
        /**
         * The name of a loader that other instances offer (`backend.offerResources`' `loaders`):
         * a sample that a model's resource there trains on is not sent, but its definition, as
         * JSON, which that loader turns into the sample there (where the definition is not JSON,
         * or the other instance has no loader of that name, the sample is sent). Kept there as a
         * sample sent is (`cacheMemory`'s `remote`). This instance still loads every batch.
         * Default: none.
         */
        remoteLoader?: string;
    }

    export class Dataset<Definition = any> {
        /**
         * The dataset takes ownership of the tensors a loader returns, and disposes them. A
         * loader may return tensors on a GPU resource (`Tensor.to()`): where every sample's
         * tensor of a batch is on one resource, the batch is stacked there, and a model on that
         * resource alone trains on it without a copy through the host; otherwise the batch is
         * stacked on the host.
         */
        constructor(loader: (definition: Definition) => Promise<Sample>, options?: DatasetOptions);
        /** Number of definitions. */
        readonly size: number;
        add(...definitions: Definition[]): void;
        /**
         * Moves a random share of the definitions into a new dataset and returns it. The new
         * dataset has the same options, so each of the two may cache up to `cacheMemory`, and
         * takes the samples kept of the definitions it gets. A pass that is running (a `fit`)
         * goes on over the definitions it started with.
         */
        split(ratio: number): Dataset<Definition>;
        /** Frees the samples kept by `cacheMemory`. The dataset can still be used afterwards. */
        dispose(): void;
    }

    /** An option that is none of these is refused with a TypeError. */
    export interface ReadTensorsOptions {
        /**
         * Which tensors to read: a function of the key that returns true for those, or a list of
         * keys, each of which the file must have. The others are passed over without being held
         * in memory. Default: all.
         */
        names?: ((key: string) => boolean) | string[];
        /** The file's format. Default: told from its first bytes. */
        format?: "gradweaver" | "safetensors" | "pytorch" | "sharded" | "onnx" | "keras" | "hdf5" | "npy" | "npz";
        /**
         * Of a sharded checkpoint's index (Hugging Face's `model.safetensors.index.json`,
         * `pytorch_model.bin.index.json`), what gives each shard it names: its source, as for the
         * index. The shards' headers are read first, then their tensors one shard after another.
         * Of an ONNX file, what gives its external data (`model.onnx.data`) by name: a Uint8Array
         * or a Blob.
         */
        files?: (name: string) => ModelSource | Promise<ModelSource>;
        /**
         * Of a PyTorch checkpoint (a dict that holds a state dict among other things), where its
         * state dict is: the keys of the dicts on the way, joined by "." ("model",
         * "state_dict.encoder"). Default: the one dict in the file that holds tensors (an error
         * lists them where there are several).
         */
        key?: string;
    }

    /** What `readTensors` gives. */
    export interface TensorFile {
        /** The tensors, on the host, by key in the order of the file; the caller frees them. */
        tensors: Record<string, Tensor>;
        /** A safetensors file's `__metadata__`; empty for a GradWeaver model file. */
        metadata: Record<string, string>;
        /**
         * Of a PyTorch file, the classes its pickle names that PyTorch's safe loader
         * (`torch.load(weights_only=True)`) would refuse, which were never built (a whole module's
         * class, TorchScript's), and kinds of tensor not read (quantized, sparse); else empty.
         */
        skipped: string[];
    }

    /**
     * Reads the tensors of a file onto the host, as they are, with no model: to look into a file,
     * or to convert weights by hand for `model.Model.setWeights`, where `importWeights` does not
     * know the layout. The format is told from the file's first bytes, or named by `format`:
     * - a safetensors file (Hugging Face's format, which PyTorch models are published in): its
     *   tensors by key, and its `__metadata__`. int64 and uint64, which GradWeaver lacks, are read
     *   as int32 and uint32 where every value fits, and refused otherwise; another dtype
     *   GradWeaver lacks is refused for a tensor that is read. Every dtype of the PyTorch export
     *   reads back as it was written.
     * - a PyTorch file, as `torch.save()` writes one (`.pt`, `.pth`, `.bin`): its state dict's
     *   tensors by key, in the dtypes above (int64 as int32 where every value fits), views and
     *   storages shared by several tensors read as PyTorch reads them, big-endian files too. The
     *   pickle is never run: it is read as data, and only the records that rebuild tensors are
     *   used. `torch.save` writes each entry's sizes after its data, so a stream is read whole
     *   first (up to 2 GB); a Blob is read where its parts are, whatever its size. A whole module
     *   (`torch.save(model)`) and a TorchScript archive give their tensors as `state_dict()` names
     *   them (TorchScript's non-persistent buffers too: only its code, never read, tells them),
     *   their classes listed in `skipped`; files of the format before PyTorch 1.6 are read front
     *   to back.
     * - the index of a sharded checkpoint, with its shards (safetensors or PyTorch files) given by
     *   `files`: their tensors as one file's.
     * - an ONNX file (`model.onnx`): its initializers by name, int64 as int32 where every value
     *   fits; external data through `files`. The file is one protobuf message, read whole (up
     *   to 2 GB, past which ONNX keeps its tensors in external data).
     * - a Keras 3 file (`model.keras`) or its weights (`.weights.h5`): each layer's weights at
     *   "<layer name>/<index>" in Keras's order ("conv/0", "conv/1"; a nested model's
     *   "inner/conv/0"; a layer's parts' "gru/cell/0", "mha/query_dense/0"; a layer whose group
     *   names no layer, by its group's key); a legacy Keras `.h5` (HDF5): its weights by their
     *   names ("dense/kernel").
     * - NumPy's `.npy` (one array, under the key "array") and `.npz` (a zip of them, as
     *   `numpy.savez` and `numpy.savez_compressed` write, each array under its name): every
     *   dtype NumPy shares with GradWeaver, either byte order, Fortran order made ours; int64 and
     *   uint64 as int32 and uint32 where every value fits.
     * - a GradWeaver model file (`model.gw`): its weights by name ("dense/kernel"), in the dtype
     *   each was saved in; a checkpoint's master of a weight where it holds no other (a scaled
     *   weight's), its optimizer state left out.
     * The file's header is checked before anything is allocated for the tensors: a damaged file is
     * refused, and a file of another format is told by what it looks like.
     */
    export function readTensors(source: ModelSource, options?: ReadTensorsOptions): Promise<TensorFile>;

    /** `readTensors` of a safetensors file (`format`, if given, must be "safetensors"). */
    export function readSafetensors(source: ModelSource, options?: ReadTensorsOptions): Promise<TensorFile>;

    export interface WriteTensorsOptions {
        /**
         * "safetensors" (the file "tensors.safetensors"), "pytorch" ("tensors.pt", as
         * `torch.save(state_dict)` writes one, which `torch.load(path, weights_only=True)` reads),
         * or "npz" ("tensors.npz", as `numpy.savez` writes one, which `numpy.load` reads; NumPy has
         * no bfloat16, fp8 or int4, refused by name).
         */
        format: "safetensors" | "pytorch" | "npz";
    }

    /**
     * Writes tensors (by name; on the host or a GPU, and still the caller's) as a file of another
     * tool, with no model: `callback(chunk, file)` gets its chunks in order, and a callback that
     * returns a Promise is awaited, as `model.Model.export` writes. Each tensor's values are read as
     * it is written. A dtype the format has none for (int4, a codebook) is refused before anything
     * is written; the same tensors give the same bytes.
     */
    export function writeTensors(callback: ChunkCallback, tensors: Record<string, Tensor>, options: WriteTensorsOptions): Promise<void>;

    /**
     * Tokenizers: a text to the token ids that a language model takes, and back, from the files
     * models are published with. Plain JavaScript, alike in Node, browsers, Bun and Deno: the
     * caller reads the files and gives their text or parsed JSON. The ids are those of the
     * original tokenizers (compared with Hugging Face's `tokenizers`), but for characters newer
     * than that library's Unicode tables, which the JavaScript engine's tables decide.
     */
    export namespace tokenizers {
        /** The options of `encode()`. An option that is none of these is refused with a TypeError. */
        export interface EncodeOptions {
            /**
             * Find the special tokens written in the text ("<|endoftext|>", "[MASK]") and give
             * each its id. Default: false, they are text like any other, so that a text from
             * outside cannot put one in.
             */
            parseSpecial?: boolean;
            /**
             * Put the tokens around the text that the model's inputs start and end with: CLIP's
             * start and end tokens, BERT's "[CLS]" and "[SEP]"; GPT-2 has none. Default: true.
             */
            addSpecial?: boolean;
            /**
             * Bring the ids to this length (CLIP's context is 77): a longer text is cut, its last
             * id then the end token where one is added; a shorter one is filled with the padding
             * token, and refused where the tokenizer has none. Default: as long as the text is.
             */
            length?: number;
        }

        /** The options of `decode()` and `decoder()`. */
        export interface DecodeOptions {
            /** Leave out the special tokens (start, end, padding). Default: false. */
            skipSpecial?: boolean;
        }

        /**
         * A decoder for text that is written token by token, as `Model.generate`'s `onToken`
         * gets it: `onToken: (token) => write(stream.push(token))`.
         */
        export interface StreamDecoder {
            /**
             * The text that became complete with this token: a token, several of one text, or
             * null (a prompt that has ended: nothing); with several prompts, a decoder each.
             * Byte-pair tokens are bytes, and a character's bytes can be spread over tokens: they
             * are held back until the character is whole, so a push may give "".
             */
            push(token: number | null | ArrayLike<number | null>): string;
            /**
             * The text still held at the end (U+FFFD for a character that never became whole).
             * The decoder then starts a new text.
             */
            flush(): string;
        }

        /** What the tokenizers share. */
        export interface Tokenizer {
            /** The number of ids: one more than the largest, the size of a model's embedding. */
            readonly size: number;
            /** The id of a token as the vocabulary writes it ("<|endoftext|>", "##ing"), or undefined. */
            id(token: string): number | undefined;
            /** The ids of a text. */
            encode(text: string, options?: EncodeOptions): Int32Array;
            /** The text of ids; a RangeError for an id that is no token's. */
            decode(ids: ArrayLike<number>, options?: DecodeOptions): string;
            /** A decoder for ids that come one by one. */
            decoder(options?: DecodeOptions): StreamDecoder;
        }

        /** An option that is none of these is refused with a TypeError. */
        export interface BytePairOptions {
            /** The tokens with their ids: a `vocab.json`, parsed. With `merges`. */
            vocabulary?: Record<string, number>;
            /**
             * The merges in their order: the text of a `merges.txt` (a first line "#version" is
             * passed over), its lines ("a b"), or pairs (["a", "b"]).
             */
            merges?: string | string[] | [string, string][];
            /**
             * Instead of `vocabulary` and `merges` (and without `kind` and `special`): Hugging
             * Face's `tokenizer.json`, parsed, where it describes byte-pair encoding over bytes as
             * GPT-2's (a ByteLevel pre-tokenizer and no normalizer; RoBERTa's too, with its start
             * and end tokens) or CLIP's. Any other is refused with a TypeError that says what the
             * file holds. Its added tokens are the special ones.
             */
            tokenizer?: object;
            /**
             * "gpt2" (the default): the text is cut into words by GPT-2's pattern, a space with
             * the word behind it, and nothing is added. "clip": the text is normalized (NFC),
             * lowercased and its whitespace collapsed, cut by CLIP's pattern, each word ended by
             * "</w>", and "<|startoftext|>" and "<|endoftext|>" are put around it (CLIP's own code
             * also repairs broken encodings and HTML entities first, with ftfy: not done here,
             * as Hugging Face's tokenizer does not).
             */
            kind?: "gpt2" | "clip";
            /**
             * The tokens of the vocabulary that are special: found in a text with `parseSpecial`,
             * left out with `skipSpecial`. Default: "<|endoftext|>", and for "clip" also
             * "<|startoftext|>", where the vocabulary has them.
             */
            special?: string[];
            /** The token that `length` fills with. Default: for "clip" its end token, else none. */
            pad?: string;
        }

        /**
         * Byte-pair encoding over bytes, as GPT-2 and CLIP use it: a word is its UTF-8 bytes, and
         * the pairs of the merges file are joined in its order, so every text has ids, and GPT-2's
         * decode to the text exactly. A word's tokens are remembered, and a long word (a megabyte
         * without a space) takes no longer than its length times its logarithm. `decode()` of CLIP's ids gives the cleaned text's words with
         * a space between them.
         */
        export class BytePair implements Tokenizer {
            constructor(options: BytePairOptions);
            readonly size: number;
            id(token: string): number | undefined;
            encode(text: string, options?: EncodeOptions): Int32Array;
            decode(ids: ArrayLike<number>, options?: DecodeOptions): string;
            decoder(options?: DecodeOptions): StreamDecoder;
        }

        /** An option that is none of these is refused with a TypeError. */
        export interface WordPieceOptions {
            /**
             * The tokens: the text of a `vocab.txt` (a token a line, its line its id), its lines,
             * or tokens with their ids.
             */
            vocabulary?: string | string[] | Record<string, number>;
            /**
             * Instead of `vocabulary` (and with no other option but `pad`): Hugging Face's
             * `tokenizer.json`, parsed, where it describes BERT's tokenizer (a WordPiece model, a
             * BertNormalizer, a BertPreTokenizer). Any other is refused with a TypeError that says
             * what the file holds.
             */
            tokenizer?: object;
            /** Lowercase the text, for an uncased model. Default: true. */
            lowercase?: boolean;
            /** Strip accents ("é" as "e"). Default: as `lowercase`. */
            stripAccents?: boolean;
            /** Make every Chinese character a word of its own. Default: true. */
            splitChinese?: boolean;
            /** The token of a word that the vocabulary cannot make up. Default: "[UNK]". */
            unknown?: string;
            /** The tokens put before and after a text. Default: "[CLS]" and "[SEP]", where the vocabulary has them. */
            start?: string;
            end?: string;
            /** The token that `length` fills with. Default: "[PAD]", where the vocabulary has it. */
            pad?: string;
            /**
             * The tokens of the vocabulary that are special. Default: the four above and "[MASK]",
             * where the vocabulary has them.
             */
            special?: string[];
        }

        /**
         * BERT's tokenizer. The text is cleaned (control characters dropped, every whitespace a
         * space), lowercased and stripped of accents where asked, and cut at whitespace and
         * around each punctuation and Chinese character; each word is then the longest pieces of
         * the vocabulary that make it up, from its start, the pieces after the first written
         * with "##", or the unknown token where that fails or the word has more than 100
         * characters. `decode()` joins the pieces and puts spaces between words as BERT's decoder
         * does (none before ".", ",", "!", "?" and a contraction's ending); the text's case,
         * accents and spacing are not kept. One text at a time: no pairs of texts.
         */
        export class WordPiece implements Tokenizer {
            constructor(options: WordPieceOptions);
            readonly size: number;
            id(token: string): number | undefined;
            encode(text: string, options?: EncodeOptions): Int32Array;
            decode(ids: ArrayLike<number>, options?: DecodeOptions): string;
            decoder(options?: DecodeOptions): StreamDecoder;
        }
    }
}
