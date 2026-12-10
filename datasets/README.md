# Datasets

The datasets that the tests, the benchmark and the examples use, all in one place. They are part of developing GradWeaver, not of the library: the npm package does not include this folder.

`npm run dependency -- --datasets` (or `npm run dependency`, which also makes the Python environments) downloads them into `datasets/downloads/`, which git ignores: about 370 MB, a few minutes the first time, nothing afterwards. `npm install` does not download them. The tests that need a missing dataset are skipped, and the examples' loaders download what they use.

```sh
npm run dependency -- --datasets           # downloads every dataset that is missing
npm run dependency -- mnist iris           # only these
npm run dependency -- --datasets --check   # checks the hash of every downloaded file
```

Every file is checked against the SHA-256 hash in [sources.mjs](sources.mjs) when it is downloaded and whenever it is read. Large files are downloaded in 8 pieces at once, because the server of CIFAR limits each connection to about 100 KB/s.

## The datasets

| Name | Dataset | What it is | Download | License |
|---|---|---|---|---|
| `iris` | [Iris](https://archive.ics.uci.edu/dataset/53/iris) | 150 iris flowers of 3 species, 4 measurements each | 5 KB | CC BY 4.0 |
| `penguins` | [Palmer penguins](https://allisonhorst.github.io/palmerpenguins/) | 344 penguins of 3 species: bill, flipper, body mass, island, sex | 15 KB | CC0 |
| `wine` | [Wine](https://archive.ics.uci.edu/dataset/109/wine) | 178 wines from 3 cultivars, 13 chemical measurements each | 11 KB | CC BY 4.0 |
| `breast-cancer` | [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | 569 breast masses, benign or malignant, 30 measurements of cell nuclei each | 122 KB | CC BY 4.0 |
| `california-housing` | [California Housing](https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html) | 20,640 districts of California in 1990: 8 features and the median house value | 432 KB | none stated; from the 1990 US census |
| `digits` | [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | 5,620 handwritten digits, 8 × 8 pixels from 0 to 16 | 810 KB | CC BY 4.0 |
| `mnist` | [MNIST](http://yann.lecun.com/exdb/mnist/) | 70,000 handwritten digits, 28 × 28 grey pixels | 11 MB | CC BY-SA 3.0 |
| `fashion-mnist` | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 70,000 photos of clothing in 10 classes, 28 × 28, in MNIST's format | 30 MB | MIT |
| `cifar10` | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | 60,000 colour photos of 32 × 32 pixels in 10 classes | 162 MB | none stated |
| `cifar100` | [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | 60,000 colour photos of 32 × 32 pixels in 100 classes, grouped into 20 superclasses | 161 MB | none stated |
| `sms-spam` | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | 5,574 text messages in English, each spam or not | 199 KB | CC BY 4.0 |
| `tiny-shakespeare` | [Tiny Shakespeare](https://github.com/karpathy/char-rnn) | 1.1 million characters of plays by Shakespeare | 1.1 MB | public domain (the plays) |

Iris, digits, MNIST, Fashion-MNIST, CIFAR-10 and CIFAR-100 come with a fixed split into training and test data, which the loaders keep. For the others, a test set is the user's choice.

## Using them

[index.mjs](index.mjs) has a loader per dataset (`loadIris()`, `loadMnist()`, ...) and `load(name)`. They return plain arrays and typed arrays, not tensors, so they work with the sources in `src/` (the tests) as well as with the built library (the benchmark and the examples):

```js
import { loadMnist } from "../datasets/index.mjs";

const mnist = await loadMnist();
// mnist.shape: [28, 28]; mnist.classes: ["0", ..., "9"]; mnist.maxValue: 255
// mnist.train.images: a Uint8Array of 60,000 x 784 pixels; mnist.train.labels: 60,000 digits
```

- Tables (`iris`, `penguins`, `wine`, `breast-cancer`, `california-housing`) are `{ columns, rows }`: one object per row, with a number, a string, or null (a missing value) per column.
- Images (`digits`, `mnist`, `fashion-mnist`, `cifar10`, `cifar100`) are `{ shape, maxValue, classes, train, test }`, with `{ images, labels, count }` for each part. Colour images are `[32, 32, 3]`, channels last as everywhere in GradWeaver: each pixel's red, green and blue next to each other, the pixels row by row. CIFAR-100 also has `coarseClasses` and `coarseLabels` for its superclasses.
- `sms-spam` is `{ messages }`, each `{ label, text }` with the label `"spam"` or `"ham"`; `tiny-shakespeare` is `{ text }`.

A loader downloads its dataset if it is missing; `{ download: false }` makes it reject instead, with a message that says how to download it. `isDownloaded(name)` tells whether a dataset is there, which is how the tests decide to skip.

## Adding a dataset

1. Add it to [sources.mjs](sources.mjs): its files, their addresses, sizes and SHA-256 hashes, its license and citation. Where the publisher gives a hash, check the download against it first.
2. Add a loader to [index.mjs](index.mjs) and to `LOADERS`. A new file format gets a reader in [readers.mjs](readers.mjs), with a test of its own in `tests/unit/tools/dataset-readers.test.js`.
3. Add a test that loads it and checks its size in `tests/datasets/datasets.test.js`, and a row to the table above.

CI caches `datasets/downloads/` under a key made from [sources.mjs](sources.mjs), so a change there downloads again.

## Citations

- Iris: Fisher, R. (1936). Iris [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76
- Palmer penguins: Horst AM, Hill AP, Gorman KB (2020). palmerpenguins: Palmer Archipelago (Antarctica) penguin data. R package version 0.1.0. https://allisonhorst.github.io/palmerpenguins/. doi: 10.5281/zenodo.3960218. The data was collected by Dr. Kristen Gorman with the Palmer Station Long Term Ecological Research program (Gorman, Williams and Fraser, *PLoS ONE* 9(3), e90081, 2014).
- Wine: Aeberhard, S. & Forina, M. (1991). Wine [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J
- Breast Cancer Wisconsin (Diagnostic): Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- California Housing: Pace, R. K. & Barry, R. (1997). Sparse Spatial Autoregressions. *Statistics and Probability Letters*, 33, 291–297.
- Optical Recognition of Handwritten Digits: Alpaydin, E. & Kaynak, C. (1998). Optical Recognition of Handwritten Digits [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49
- MNIST: LeCun, Y., Cortes, C., & Burges, C. J. C. The MNIST database of handwritten digits. http://yann.lecun.com/exdb/mnist/
- Fashion-MNIST: Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747
- CIFAR-10 and CIFAR-100: Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. University of Toronto.
- SMS Spam Collection: Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- Tiny Shakespeare: collected by Andrej Karpathy for char-rnn, https://github.com/karpathy/char-rnn
