# Shakespeare

A small Transformer, the kind of network behind GPT, learns to write in the style of Shakespeare's plays, one character at a time, from 1.1 million characters of them. Where the network of [text-generation](../text-generation/) reads a fixed window of characters through Dense layers, attention lets every position look back at all the earlier ones and take from them what it needs. Two Transformer blocks of 64 numbers per position, four heads each, read 64 characters at once and guess after each of them the next one.

Run it: `npm run build`, then `node examples/nlp/shakespeare/main.mjs`. On a GPU it trains in about 7 seconds (in Node, the `webgpu` package must be installed: `npm install webgpu`): after three epochs its loss on scenes it never read is about 1.75, it guesses 48% of the next characters right, and it writes text with words, the names of the plays' characters and the layout of a play. The CPU is much slower, so there the tutorial reads 2,000 windows of the text twice, which takes about three minutes and reaches a loss of about 2.55: text with the look of a play, but few real words.

- [main.mjs](main.mjs): the tutorial: characters as an Embedding plus a PositionEmbedding, MultiHeadAttention with a causal mask, residual connections (Add) with LayerNormalization, Dense layers on every position, a loss at every position at once with class numbers as targets, AdamW with a warm-up of the learning rate, writing with temperature

The plays come from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadTinyShakespeare()` downloads them (1.1 MB) if they are missing. Their source is in [datasets/README.md](../../../datasets/README.md).
