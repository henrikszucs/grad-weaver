# NLP

Tasks with text, one folder each: natural language processing. A network calculates with numbers, so text is turned into numbers first: words or characters get positions in a vocabulary, and a text becomes a row of 0s and 1s, or a row of those positions for an Embedding layer to look up.

| Task | Also under | What it shows |
|---|---|---|
| [sentiment/](sentiment/) | Classification | whether a review is positive; a bag of words with word pairs, so that "not good" differs from "good"; binary cross-entropy |
| [text-generation/](text-generation/) | | guessing the next character, then writing new text one character at a time; an Embedding layer that learns a vector for each character; how the text improves during training; temperature |

Run one with `npm run build`, then `node examples/nlp/<task>/main.mjs`. Both have their text in the file, so they need no download.

A bag of words keeps which words a text has, but not their order; word pairs keep a little of it. An Embedding layer learns a row of numbers for each word (or character, as in text-generation), so that words used alike get similar rows.
