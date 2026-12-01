# Iris

The classic first dataset: 150 iris flowers, 50 of each of three species (*Iris setosa*, *Iris versicolor* and *Iris virginica*), each described by four measurements in centimetres: the length and width of its sepals and of its petals. A small network learns to name the species from them, and gets nearly all of the test flowers right.

Run it: `npm run build`, then `node examples/classification/iris/main.mjs`. It takes about a second.

- [main.mjs](main.mjs): the tutorial: a table turned into samples, a test set with the same share of every species, scaling, a confusion matrix

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadIris()` downloads it if it is missing. Edgar Anderson measured the flowers and R. A. Fisher published them in 1936; the source, license and citation are in [datasets/README.md](../../../datasets/README.md).
