// The loaders of published models' weights: files far larger than the datasets, kept and
// checked the same way (sources.mjs marks them `onRequest`: "all the datasets" leaves them out,
// and a loader downloads its file when it is missing, unless { download: false }).

import { fileBytes } from "./files.mjs";

/**
 * GPT-2 small's trained weights: { safetensors }, the bytes of its model.safetensors (548 MB,
 * 124 million parameters in float32), as gw.data.readSafetensors() and importWeights() read them.
 */
export const loadGpt2Weights = async (options) => ({ "safetensors": await fileBytes("gpt2", "model.safetensors", options) });

/** MobileNetV3-Small's weights, torchvision's: { pth }, the bytes of the PyTorch file (10 MB), as importWeights() reads it. */
export const loadMobilenetV3SmallWeights = async (options) => ({ "pth": await fileBytes("mobilenet-v3-small", "mobilenet_v3_small-047dcff4.pth", options) });

/** EfficientNet-B0's weights, torchvision's: { pth }, the bytes of the PyTorch file (21 MB). */
export const loadEfficientnetB0Weights = async (options) => ({ "pth": await fileBytes("efficientnet-b0", "efficientnet_b0_rwightman-7f5810bc.pth", options) });

/** BERT-Mini's weights, Google's: { bin, config }, the PyTorch file's bytes (45 MB) and its config.json parsed. */
/**
 * SmolLM-135M's weights and tokenizer: { safetensors, config, vocabulary, merges, tokenizer }: the
 * weights' bytes (538 MB), config.json, vocab.json and tokenizer.json parsed, the text of merges.txt.
 */
export const loadSmollmWeights = async (options) => {
    const text = async (file) => new TextDecoder().decode(await fileBytes("smollm-135m", file, options));
    return {
        "safetensors": await fileBytes("smollm-135m", "model.safetensors", options),
        "config": JSON.parse(await text("config.json")),
        "vocabulary": JSON.parse(await text("vocab.json")),
        "merges": await text("merges.txt"),
        "tokenizer": JSON.parse(await text("tokenizer.json"))
    };
};

/** ConvNeXt-Tiny's weights: { pth }, torchvision's file's bytes. */
export const loadConvnextTinyWeights = async (options) => ({ "pth": await fileBytes("convnext-tiny", "convnext_tiny-983f1562.pth", options) });

/** DeiT-tiny's weights: { bin, config }, the PyTorch file's bytes and config.json parsed. */
export const loadDeitTinyWeights = async (options) => ({
    "bin": await fileBytes("deit-tiny", "pytorch_model.bin", options),
    "config": JSON.parse(new TextDecoder().decode(await fileBytes("deit-tiny", "config.json", options)))
});

export const loadBertMiniWeights = async (options) => ({
    "bin": await fileBytes("bert-mini", "pytorch_model.bin", options),
    "config": JSON.parse(new TextDecoder().decode(await fileBytes("bert-mini", "config.json", options)))
});
