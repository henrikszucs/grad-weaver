# NLP

Tasks with text, one folder each: natural language processing. A network calculates with numbers, so text is turned into numbers first: words or characters get positions in a vocabulary, and a text becomes a row of 0s and 1s, or a row of those positions for an Embedding layer to look up.

| Task | Also under | What it shows |
|---|---|---|
| [sentiment/](sentiment/) | Classification | whether a review is positive; a bag of words with word pairs, so that "not good" differs from "good"; binary cross-entropy |
| [shakespeare/](shakespeare/) | | a small Transformer writes like Shakespeare's plays: MultiHeadAttention with a causal mask, a PositionEmbedding, residual connections and layer normalization, a loss at every position with class numbers as targets, AdamW; trains on the GPU where there is one. `lstm.mjs` does the same with an LSTM, the network that came before the Transformer |
| [gpt2/](gpt2/) | | GPT-2 small with the weights OpenAI published: the network built layer by layer to fit them, the weights copied from a safetensors file, GPT-2's byte-pair tokenizer, the likeliest next tokens of a sentence, and text written token by token; nothing is trained; runs on the GPU where there is one |
| [text-generation/](text-generation/) | | guessing the next character, then writing new text one character at a time; an Embedding layer that learns a vector for each character; how the text improves during training; temperature |

Run one with `node examples/nlp/<task>/main.mjs`. sentiment and text-generation have their text in the file; shakespeare reads the plays from [datasets/](../../datasets/), and has a second tutorial, `node examples/nlp/shakespeare/lstm.mjs`; gpt2 gets its weights (548 MB) and its tokenizer's files from there.

A bag of words keeps which words a text has, but not their order; word pairs keep a little of it. An Embedding layer learns a row of numbers for each word (or character, as in text-generation), so that words used alike get similar rows. Attention (MultiHeadAttention, in shakespeare) lets each position of a sequence take what it needs from the others, wherever they are. In gpt2 the same layers, at the size of a published model, read tokens: pieces of words, which a byte-pair tokenizer cuts a text into. A recurrent layer (an LSTM, in shakespeare's `lstm.mjs`) reads a sequence one position after another instead, and keeps a memory of what it has read.
