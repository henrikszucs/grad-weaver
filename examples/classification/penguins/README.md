# Palmer penguins

344 penguins of three species (Adélie, Chinstrap and Gentoo), seen on three islands of the Palmer Archipelago in Antarctica from 2007 to 2009. For each one the data has the length and depth of its bill, the length of its flipper, its body mass, its island and its sex. It is real data, with gaps and with words as well as numbers, and the tutorial prepares it for a network, which then names the species of nearly every test penguin.

Run it: `npm run build`, then `node examples/classification/penguins/main.mjs`. It takes about a second.

- [main.mjs](main.mjs): the tutorial: leaving out incomplete rows, one-hot encoding of categories, scaling measurements of different units, a test set with each species' share, a confusion matrix

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadPenguins()` downloads it if it is missing. Dr. Kristen Gorman collected it with the Palmer Station Long Term Ecological Research program; the source, license and citation are in [datasets/README.md](../../../datasets/README.md).
