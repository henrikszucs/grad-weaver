# GPT-2

GPT-2 small, the language model that OpenAI published in 2019, built from GradWeaver's layers and run with its published weights: 12 Transformer blocks of 768 numbers per position with 12 heads each, 50,257 tokens, 124 million weights. Nothing is trained here: the tutorial builds the network, copies the weights in, shows the likeliest next tokens of a sentence, and writes text. The [Shakespeare](../shakespeare/) tutorial trains the same kind of network, a thousand times smaller, from nothing.

Run it: `node examples/nlp/gpt2/main.mjs`, or with a text of your own to continue: `node examples/nlp/gpt2/main.mjs "Once upon a time"`. The first run downloads the weights (548 MB). On a GPU (in Node, the `webgpu` package must be installed: `npm install webgpu`) it takes about 5 seconds, and a token 10 to 20 milliseconds. On the CPU it takes about 40 seconds: 6 before the first token of a text, then about 120 milliseconds a token, 240 a token of 4 beams.

- [main.mjs](main.mjs): the tutorial: GPT-2's tokenizer (`gw.data.tokenizers.BytePair`), the scores of the next token from `predict()`, and `generate()`: the likeliest token every time, the likeliest of 4 beams (a beam search, as transformers' `num_beams`), or drawn with a temperature among the 40 best, written as it comes through the tokenizer's stream decoder (`onToken`)
- [model.mjs](model.mjs): the network (`createGpt2`) and the copy of the weights into it (`loadGpt2Weights`)

## The network

An Embedding of the tokens plus a PositionEmbedding; twelve blocks of MultiHeadAttention with a causal mask and two Dense layers ("gelu"), each part with a LayerNormalization before it and added to what came in; a last LayerNormalization; and a Dense layer for the scores that has no weights of its own: it is `tiedTo` the Embedding, whose table it uses transposed. The model is created with `generation: true`, so `generate()` sends each new token through the layers once and attention keeps the keys and values of the tokens before.

A model here has one fixed context, the number of tokens it reads at once. GPT-2 was trained with 1,024, which the tutorial uses on a GPU. On the CPU it uses 256: the first token of a text costs a pass over the whole context, however short the text (about 40 seconds at 1,024, 7 at 256), and each later token costs more the longer the context is. The table of positions then takes the first 256 rows of GPT-2's. Once a text fills the context, `generate()` starts again from its last half.

## The weights

The file is `model.safetensors` of [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) on the Hugging Face Hub, 548 MB, under the MIT license, at a fixed revision. It comes from the repository's [datasets/](../../../datasets/) folder, as the datasets do: `loadGpt2Weights()` there downloads it if it is missing and checks its SHA-256 hash every time it is read; `npm run dependency -- gpt2 gpt2-tokenizer` gets it ahead of time (it is left out of "all the datasets" for its size). Its source and citation are in [datasets/README.md](../../../datasets/README.md).

Its tensors are named and shaped as the PyTorch module that wrote them, which is not laid out as the layers here are. `loadGpt2Weights()` in [model.mjs](model.mjs) reads them with one call, `importWeights()` with `layout: "pytorch"`, which converts each tensor by the type of the layer it goes to; `names` says where each layer's module is, and `conv1d: true` that the Dense layers' modules are GPT-2's own:

| In the file | Here | Converted |
|---|---|---|
| `wte.weight` [50257, 768] | the Embedding's table | as it is |
| `wpe.weight` [1024, 768] | the PositionEmbedding's table | its first rows, as many as the context |
| `ln_1`, `ln_2` and `ln_f`: `weight`, `bias` | each LayerNormalization's `gamma`, `beta` | renamed |
| `attn.c_attn.weight` [768, 2304] and `bias` | MultiHeadAttention's query, key and value kernels [768, 768] and biases | a third of the columns each |
| `attn.c_proj`: `weight`, `bias` | MultiHeadAttention's output kernel and bias | as they are |
| `mlp.c_fc`, `mlp.c_proj`: `weight`, `bias` | the two Dense layers | as they are (`conv1d`) |
| `attn.bias` [1, 1, 1024, 1024] | nothing: the causal mask, which `causal: true` is | passed over |

GPT-2's own module for its matrices, `Conv1D`, holds them as [inputs, outputs], which is the layout of Dense here and not of PyTorch's Linear, whose [outputs, inputs] `importWeights()` transposes. A square matrix looks the same either way, so `conv1d` says which layers have the first; attention is told by its `c_attn`.

The copy is checked against PyTorch: `tests/reference/gpt2.test.js` runs this model beside the same network computed in PyTorch from the same file. The scores of the next token differ by 0.00005 at most, and the tokens written at temperature 0 are the same.
