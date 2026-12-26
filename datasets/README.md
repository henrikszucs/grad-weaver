# Datasets

The datasets that the tests, the benchmark and the examples use, all in one place. They are part of developing GradWeaver, not of the library: the npm package does not include this folder.

`npm run dependency -- --datasets` (or `npm run dependency`, which also makes the Python environments) downloads them into `datasets/downloads/`, which git ignores: about 370 MB, a few minutes the first time, nothing afterwards. `npm install` does not download them. The tests that need a missing dataset are skipped, and the examples' loaders download what they use.

```sh
npm run dependency -- --datasets           # downloads every dataset that is missing
npm run dependency -- mnist iris           # only these
npm run dependency -- --datasets --check   # checks the hash of every downloaded file
```

Every file is checked against the SHA-256 hash in [sources.mjs](sources.mjs) when it is downloaded and whenever it is read. Large files are downloaded in 8 pieces at once, because the server of CIFAR limits each connection to about 100 KB/s. A server whose certificate chain leaves out its certificate's issuer, which Node refuses where a browser fetches that issuer itself (Cora's, since 2026), is downloaded as a browser would ([issuers.mjs](issuers.mjs)): the issuer is fetched from the address the certificate names, and kept only where it signed the certificate and one of Node's roots signed it, so the connection is still checked up to a root; this needs Node 24.5 or later (`tls.setDefaultCACertificates()`).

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
| `beijing-pm25` | [Beijing PM2.5](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) | Beijing's air hour by hour from 2010 to 2014, 43,824 hours: PM2.5, dew point, temperature, pressure, wind, snow and rain | 2.0 MB | CC BY 4.0 |
| `eng-fra` | [English-French pairs](https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html) | 135,842 pairs of English and French sentences of Tatoeba, as PyTorch's tutorial of translation ships them | 2.7 MB | CC BY 2.0 FR |
| `adult` | [Adult](https://archive.ics.uci.edu/dataset/2/adult) | 48,842 people of the 1994 US census, 6 numbers and 8 categories each, and whether their income was above $50,000 | 606 KB | CC BY 4.0 |
| `movielens-100k` | [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) | 100,000 ratings of 1 to 5 stars by 943 users of 1,682 films; only on request | 4.7 MB | GroupLens's terms: for research, acknowledged, not redistributed |
| `cora` | [Cora](https://linqs.org/datasets/#cora) | 2,708 machine-learning papers, each the words of a dictionary of 1,433 it holds and its subject of 7, and the 5,429 citations among them: a graph | 164 KB | none stated; for research |
| `oxford-pets` | [Oxford-IIIT Pets](https://www.robots.ox.ac.uk/~vgg/data/pets/) | 7,349 photos of 37 breeds of cats and dogs, each with a trimap of its pixels (pet, background, border), as JPEG and PNG; only on request | 774 MB | CC BY-SA 4.0; the images' copyright stays with their owners |

| `gpt2-tokenizer` | [GPT-2's tokenizer](https://huggingface.co/openai-community/gpt2) | `vocab.json`, `merges.txt` and `tokenizer.json` of GPT-2's byte-pair encoding, 50,257 tokens | 2.7 MB | MIT |
| `clip-tokenizer` | [CLIP's tokenizer](https://huggingface.co/openai/clip-vit-base-patch32) | The same files of CLIP's byte-pair encoding, 49,408 tokens | 3.4 MB | MIT |
| `bert-tokenizer` | [BERT's tokenizer](https://huggingface.co/google-bert/bert-base-uncased) | `vocab.txt` and `tokenizer.json` of BERT (base, uncased), 30,522 tokens | 681 KB | Apache-2.0 |
| `gpt2` | [GPT-2 small's weights](https://huggingface.co/openai-community/gpt2) | `model.safetensors`: the trained weights of GPT-2 small, 124 million parameters in float32; only on request | 523 MB | MIT |
| `mobilenet-v3-small` | [MobileNetV3-Small's weights](https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) | torchvision's `.pth` of MobileNetV3-Small trained on ImageNet, 2.5 million parameters; only on request | 9.8 MB | BSD-3-Clause; ImageNet's terms |
| `bert-mini` | [BERT-Mini's weights](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4) | Google's BERT-Mini (uncased; 4 layers, width 256, 4 heads): `pytorch_model.bin` and `config.json`, 11 million parameters; its vocabulary is `bert-tokenizer`'s; only on request | 43 MB | Apache-2.0 |
| `smollm-135m` | [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M) | Hugging Face's SmolLM-135M, a Llama of 30 layers: `model.safetensors` (float32) and `config.json`, its tokenizer's `vocab.json`, `merges.txt` and `tokenizer.json`; only on request | 535 MB | Apache-2.0 |
| `efficientnet-b0` | [EfficientNet-B0's weights](https://pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html) | torchvision's `.pth` of EfficientNet-B0 trained on ImageNet, 5.3 million parameters; only on request | 20 MB | BSD-3-Clause; ImageNet's terms |
| `convnext-tiny` | [ConvNeXt-Tiny's weights](https://pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html) | torchvision's `.pth` of ConvNeXt-Tiny trained on ImageNet, 28.6 million parameters; only on request | 109 MB | BSD-3-Clause; ImageNet's terms |
| `deit-tiny` | [DeiT-tiny's weights](https://huggingface.co/facebook/deit-tiny-patch16-224) | Facebook's DeiT-tiny (a vision transformer of 12 layers, width 192), trained on ImageNet: `pytorch_model.bin` and `config.json` of transformers' ViT, 5.7 million parameters; only on request | 22 MB | Apache-2.0; ImageNet's terms |

The last ten are no datasets. Three are the vocabulary files that language models are published with, which `gw.data.tokenizers` reads, downloaded and checked the same way (each address names a revision of its repository on the Hugging Face Hub). The tests of the tokenizers on the whole vocabularies need them (`tests/datasets/tokenizers.test.js`, `tests/reference/tokenizers.test.js`).

`gpt2` is a published model's weights, for [examples/nlp/gpt2/](../examples/nlp/gpt2/) and its test against PyTorch (`tests/reference/gpt2.test.js`). At 548 MB (523 MiB) it is larger than everything else together, so it is marked `onRequest` in [sources.mjs](sources.mjs): `npm run dependency -- --datasets` and its `--check` leave it out, the 370 MB above do not count it, and CI does not fetch it. It comes when it is named (`npm run dependency -- gpt2`) or when `loadGpt2Weights()` is called without it, in 8 pieces at once, each tried again where its connection breaks; the whole file is held in memory while it is checked and saved, and a download that is stopped starts over.

`mobilenet-v3-small`, `efficientnet-b0` and `convnext-tiny` are torchvision's published weights, PyTorch files (`.pth`) that `importWeights()` reads, for [the model zoo](../docs/plans/done/2026-12-20-model-zoo.md) (`tests/zoo/`), whose PyTorch side loads the same files. They are on request too (`npm run dependency -- mobilenet-v3-small efficientnet-b0 convnext-tiny`), and so are `smollm-135m`, `bert-mini` and `deit-tiny`, SmolLM-135M, Google's BERT-Mini and Facebook's DeiT-tiny at pinned revisions of their repositories on the Hugging Face Hub, whose folders transformers loads from (`from_pretrained`). Their names hold the start of their SHA-256, as torchvision checks them; the downloads were checked against it.

`movielens-100k` is on request, since GroupLens's terms ask each user to accept them (acknowledgement, no redistribution). `oxford-pets` is on request too (774 MB). GradWeaver decodes neither its JPEGs nor its PNGs, so its loader gives the lists of its parts (`pets.mjs`), and the zoo's PyTorch side decodes the images it takes (`tests/zoo/python/pets.py`). Its archives' MD5s are those torchvision checks.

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
- `gpt2` ([weights.mjs](weights.mjs)) is `{ safetensors }`: the bytes of the file, as `gw.data.readSafetensors()` and `importWeights()` take them.
- A tokenizer's files ([tokenizers.mjs](tokenizers.mjs)) are what `gw.data.tokenizers` takes: `gpt2-tokenizer` and `clip-tokenizer` are `{ vocabulary, merges, tokenizer }` (`vocab.json` parsed, the text of `merges.txt`, `tokenizer.json` parsed), `bert-tokenizer` is `{ vocabulary, tokenizer }` (the text of `vocab.txt`, `tokenizer.json` parsed).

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
- Beijing PM2.5: Chen, S. (2015). Beijing PM2.5 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5JS49; Liang, X., Zou, T., Guo, B., Li, S., Zhang, H., Zhang, S., Huang, H., & Chen, S. X. (2015). Assessing Beijing's PM2.5 pollution: severity, weather impact, APEC and winter heating. Proceedings of the Royal Society A, 471(2182).
- English-French pairs: the Tatoeba project, https://tatoeba.org, as selected by https://www.manythings.org/anki/ and shipped by PyTorch's tutorial "NLP From Scratch: Translation with a Sequence to Sequence Network and Attention", https://download.pytorch.org/tutorial/data.zip
- Adult: Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
- MovieLens 100K: Harper, F. M. & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems, 5(4), 19:1-19:19. https://doi.org/10.1145/2827872
- Cora: McCallum, A. K., Nigam, K., Rennie, J., & Seymore, K. (2000). Automating the Construction of Internet Portals with Machine Learning. Information Retrieval, 3, 127-163; and as LINQS publishes it, Sen, P., Namata, G., Bilgic, M., Getoor, L., Gallagher, B., & Eliassi-Rad, T. (2008). Collective Classification in Network Data. AI Magazine, 29(3), 93-106. https://linqs.org/datasets/#cora
- Oxford-IIIT Pets: Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). Cats and Dogs. CVPR 2012. https://www.robots.ox.ac.uk/~vgg/data/pets/
- GPT-2's tokenizer: Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners. OpenAI. https://github.com/openai/gpt-2
- GPT-2 small's weights: the same paper and repository as its tokenizer; the file is `model.safetensors` of https://huggingface.co/openai-community/gpt2
- CLIP's tokenizer: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. arXiv:2103.00020. https://github.com/openai/CLIP
- BERT's tokenizer: Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. arXiv:1810.04805
- MobileNetV3-Small's weights: Howard, A., Sandler, M., Chu, G., et al. (2019). Searching for MobileNetV3. arXiv:1905.02244; the file is torchvision's, https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth
- EfficientNet-B0's weights: Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019. arXiv:1905.11946; the file is torchvision's, https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth
- ConvNeXt-Tiny's weights: Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. CVPR 2022. arXiv:2201.03545; the file is torchvision's, https://download.pytorch.org/models/convnext_tiny-983f1562.pth
- DeiT-tiny's weights: Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jégou, H. (2021). Training data-efficient image transformers & distillation through attention. ICML 2021. arXiv:2012.12877; the files are https://huggingface.co/facebook/deit-tiny-patch16-224's
- BERT-Mini's weights: Turc, I., Chang, M.-W., Lee, K., & Toutanova, K. (2019). Well-Read Students Learn Better: On the Importance of Pre-training Compact Models. arXiv:1908.08962; the files are Google's, https://huggingface.co/google/bert_uncased_L-4_H-256_A-4
- SmolLM-135M: Allal, L. B., Lozhkov, A., Bakouch, E., von Werra, L., & Wolf, T. (2024). SmolLM - blazingly fast and remarkably powerful. Hugging Face. https://huggingface.co/blog/smollm; the files are https://huggingface.co/HuggingFaceTB/SmolLM-135M's
