// Where every dataset comes from: its files, the addresses they are downloaded from (tried in
// order), their size and SHA-256 hash, and the dataset's license and citation.
//
// Where a publisher gives a hash, the file was checked against it before its SHA-256 was taken
// here: the MD5 sums of MNIST (as torchvision lists them), of Fashion-MNIST (its README) and of
// CIFAR-10 and CIFAR-100 (their page), and scikit-learn's SHA-256 of California Housing. The
// other hashes are of the files as downloaded from their official source.
//
// The tokenizers' files (the vocabularies that language models are published with) are no
// datasets, but are downloaded, checked and kept the same way; each address names a revision.
// So are a published model's weights (gpt2), which are large: an entry with `onRequest` is
// downloaded only when it is named or when its loader asks for it, never with "all".
//
// CI caches the downloads under a key made from this file, so changing it downloads again.

const UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases";
const MNIST_MIRRORS = ["https://storage.googleapis.com/cvdf-datasets/mnist/", "https://ossci-datasets.s3.amazonaws.com/mnist/"];
const HUB = "https://huggingface.co";
const GPT2 = `${HUB}/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/`;
const CLIP = `${HUB}/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/`;
const BERT = `${HUB}/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/`;
const BERT_MINI = `${HUB}/google/bert_uncased_L-4_H-256_A-4/resolve/387825ce42dbb39b87911cdf8e383ee3b25184f8/`;
const SMOLLM = `${HUB}/HuggingFaceTB/SmolLM-135M/resolve/1d461723eec654e65efdc40cf49301c89c0c92f4/`;
const DEIT_TINY = `${HUB}/facebook/deit-tiny-patch16-224/resolve/b3428f18dcc7b543470d07f14b4a4157815d1880/`;
// torchvision's published weights, whose names hold the start of their SHA-256.
const TORCHVISION = "https://download.pytorch.org/models/";
const FASHION_MIRRORS = [
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
];

export const DATASETS = {
    "iris": {
        "title": "Iris",
        "description": "150 iris flowers of 3 species, 4 measurements each",
        "page": "https://archive.ics.uci.edu/dataset/53/iris",
        "license": "CC BY 4.0",
        "cite": "Fisher, R. (1936). Iris [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76",
        "files": [
            { "name": "iris.data", "bytes": 4551, "sha256": "6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0", "urls": [`${UCI}/iris/iris.data`] }
        ]
    },
    "penguins": {
        "title": "Palmer penguins",
        "description": "344 penguins of 3 species: bill, flipper, body mass, island, sex",
        "page": "https://allisonhorst.github.io/palmerpenguins/",
        "license": "CC0",
        "cite": "Horst AM, Hill AP, Gorman KB (2020). palmerpenguins: Palmer Archipelago (Antarctica) penguin data. R package version 0.1.0. https://allisonhorst.github.io/palmerpenguins/. doi: 10.5281/zenodo.3960218",
        "files": [
            { "name": "penguins.csv", "bytes": 15241, "sha256": "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93", "urls": ["https://raw.githubusercontent.com/allisonhorst/palmerpenguins/v0.1.0/inst/extdata/penguins.csv"] }
        ]
    },
    "wine": {
        "title": "Wine",
        "description": "178 Italian wines from 3 cultivars, 13 chemical measurements each",
        "page": "https://archive.ics.uci.edu/dataset/109/wine",
        "license": "CC BY 4.0",
        "cite": "Aeberhard, S. & Forina, M. (1991). Wine [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J",
        "files": [
            { "name": "wine.data", "bytes": 10782, "sha256": "6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659", "urls": [`${UCI}/wine/wine.data`] }
        ]
    },
    "breast-cancer": {
        "title": "Breast Cancer Wisconsin (Diagnostic)",
        "description": "569 breast masses, benign or malignant, 30 measurements of cell nuclei each",
        "page": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        "license": "CC BY 4.0",
        "cite": "Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B",
        "files": [
            { "name": "wdbc.data", "bytes": 124103, "sha256": "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a", "urls": [`${UCI}/breast-cancer-wisconsin/wdbc.data`] }
        ]
    },
    "california-housing": {
        "title": "California Housing",
        "description": "20,640 districts of California in 1990, 8 features and the median house value",
        "page": "https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html",
        "license": "none stated; the data comes from the 1990 US census",
        "cite": "Pace, R. K. & Barry, R. (1997). Sparse Spatial Autoregressions. Statistics and Probability Letters, 33, 291-297",
        "files": [
            { "name": "cal_housing.tgz", "bytes": 441963, "sha256": "aaa5c9a6afe2225cc2aed2723682ae403280c4a3695a2ddda4ffb5d8215ea681", "urls": ["https://ndownloader.figshare.com/files/5976036"] }
        ]
    },
    "digits": {
        "title": "Optical Recognition of Handwritten Digits",
        "description": "5,620 handwritten digits, 8 x 8 pixels with values from 0 to 16",
        "page": "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
        "license": "CC BY 4.0",
        "cite": "Alpaydin, E. & Kaynak, C. (1998). Optical Recognition of Handwritten Digits [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49",
        "files": [
            { "name": "optdigits.tra", "bytes": 563639, "sha256": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd", "urls": [`${UCI}/optdigits/optdigits.tra`] },
            { "name": "optdigits.tes", "bytes": 264712, "sha256": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8", "urls": [`${UCI}/optdigits/optdigits.tes`] }
        ]
    },
    "mnist": {
        "title": "MNIST",
        "description": "70,000 handwritten digits, 28 x 28 grey pixels",
        "page": "http://yann.lecun.com/exdb/mnist/",
        "license": "CC BY-SA 3.0",
        "cite": "LeCun, Y., Cortes, C., & Burges, C. J. C. The MNIST database of handwritten digits. http://yann.lecun.com/exdb/mnist/",
        "files": [
            { "name": "train-images-idx3-ubyte.gz", "bytes": 9912422, "sha256": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609", "urls": MNIST_MIRRORS.map((mirror) => `${mirror}train-images-idx3-ubyte.gz`) },
            { "name": "train-labels-idx1-ubyte.gz", "bytes": 28881, "sha256": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c", "urls": MNIST_MIRRORS.map((mirror) => `${mirror}train-labels-idx1-ubyte.gz`) },
            { "name": "t10k-images-idx3-ubyte.gz", "bytes": 1648877, "sha256": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6", "urls": MNIST_MIRRORS.map((mirror) => `${mirror}t10k-images-idx3-ubyte.gz`) },
            { "name": "t10k-labels-idx1-ubyte.gz", "bytes": 4542, "sha256": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6", "urls": MNIST_MIRRORS.map((mirror) => `${mirror}t10k-labels-idx1-ubyte.gz`) }
        ]
    },
    "fashion-mnist": {
        "title": "Fashion-MNIST",
        "description": "70,000 photos of clothing in 10 classes, 28 x 28 grey pixels, in MNIST's format",
        "page": "https://github.com/zalandoresearch/fashion-mnist",
        "license": "MIT",
        "cite": "Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747",
        "files": [
            { "name": "train-images-idx3-ubyte.gz", "bytes": 26421880, "sha256": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84", "urls": FASHION_MIRRORS.map((mirror) => `${mirror}train-images-idx3-ubyte.gz`) },
            { "name": "train-labels-idx1-ubyte.gz", "bytes": 29515, "sha256": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845", "urls": FASHION_MIRRORS.map((mirror) => `${mirror}train-labels-idx1-ubyte.gz`) },
            { "name": "t10k-images-idx3-ubyte.gz", "bytes": 4422102, "sha256": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073", "urls": FASHION_MIRRORS.map((mirror) => `${mirror}t10k-images-idx3-ubyte.gz`) },
            { "name": "t10k-labels-idx1-ubyte.gz", "bytes": 5148, "sha256": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5", "urls": FASHION_MIRRORS.map((mirror) => `${mirror}t10k-labels-idx1-ubyte.gz`) }
        ]
    },
    "cifar10": {
        "title": "CIFAR-10",
        "description": "60,000 colour photos of 32 x 32 pixels in 10 classes",
        "page": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "license": "none stated",
        "cite": "Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. University of Toronto",
        "files": [
            { "name": "cifar-10-binary.tar.gz", "bytes": 170052171, "sha256": "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd", "urls": ["https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"] }
        ]
    },
    "cifar100": {
        "title": "CIFAR-100",
        "description": "60,000 colour photos of 32 x 32 pixels in 100 classes, grouped into 20 superclasses",
        "page": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "license": "none stated",
        "cite": "Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. University of Toronto",
        "files": [
            { "name": "cifar-100-binary.tar.gz", "bytes": 168513733, "sha256": "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec", "urls": ["https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz"] }
        ]
    },
    "sms-spam": {
        "title": "SMS Spam Collection",
        "description": "5,574 text messages in English, each spam or not",
        "page": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        "license": "CC BY 4.0",
        "cite": "Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84",
        "files": [
            { "name": "smsspamcollection.zip", "bytes": 203415, "sha256": "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3", "urls": ["https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip", `${UCI}/00228/smsspamcollection.zip`] }
        ]
    },
    "tiny-shakespeare": {
        "title": "Tiny Shakespeare",
        "description": "1.1 million characters of plays by Shakespeare, for text generation",
        "page": "https://github.com/karpathy/char-rnn",
        "license": "public domain (the plays); collected for char-rnn (MIT)",
        "cite": "Karpathy, A. (2015). char-rnn. https://github.com/karpathy/char-rnn",
        "files": [
            { "name": "input.txt", "bytes": 1115394, "sha256": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed", "urls": ["https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt"] }
        ]
    },
    "beijing-pm25": {
        "title": "Beijing PM2.5",
        "description": "Beijing's air hour by hour from 2010 to 2014, 43,824 hours: PM2.5 at the US embassy, dew point, temperature, pressure, wind, snow and rain",
        "page": "https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data",
        "license": "CC BY 4.0",
        "cite": "Chen, S. (2015). Beijing PM2.5 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5JS49; Liang, X., Zou, T., Guo, B., Li, S., Zhang, H., Zhang, S., Huang, H., & Chen, S. X. (2015). Assessing Beijing's PM2.5 pollution: severity, weather impact, APEC and winter heating. Proceedings of the Royal Society A, 471(2182).",
        "files": [
            { "name": "beijing+pm2+5+data.zip", "bytes": 2010658, "sha256": "40cdd29c24918e855133dce280ff59779bb0b5852898e05bafcf422a4cc0a175", "urls": ["https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip"] }
        ]
    },
    "eng-fra": {
        "title": "English-French pairs",
        "description": "135,842 pairs of English and French sentences of the Tatoeba project, as PyTorch's tutorial of translation ships them (data.zip: data/eng-fra.txt)",
        "page": "https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html",
        "license": "CC BY 2.0 FR (Tatoeba's sentences)",
        "cite": "The Tatoeba project, https://tatoeba.org, its pairs as selected by https://www.manythings.org/anki/ and shipped by PyTorch's tutorial \"NLP From Scratch: Translation with a Sequence to Sequence Network and Attention\"",
        "files": [
            { "name": "data.zip", "bytes": 2882130, "sha256": "fb317e80248faeb62dc25ef3390ae24ca34b94e276bbc5141fd8862c2200bff5", "urls": ["https://download.pytorch.org/tutorial/data.zip"] }
        ]
    },
    "adult": {
        "title": "Adult",
        "description": "48,842 people of the 1994 US census, 6 numbers and 8 categories each, and whether their income was above $50,000",
        "page": "https://archive.ics.uci.edu/dataset/2/adult",
        "license": "CC BY 4.0",
        "cite": "Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20",
        "files": [
            { "name": "adult.zip", "bytes": 620237, "sha256": "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb", "urls": ["https://archive.ics.uci.edu/static/public/2/adult.zip"] }
        ]
    },
    "movielens-100k": {
        "title": "MovieLens 100K",
        "description": "100,000 ratings, of 1 to 5 stars, by 943 users of 1,682 films",
        "page": "https://grouplens.org/datasets/movielens/100k/",
        "license": "GroupLens's terms: for research, acknowledged, not redistributed",
        "cite": "Harper, F. M. & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems, 5(4), 19:1-19:19. https://doi.org/10.1145/2827872",
        "onRequest": true,
        "files": [
            { "name": "ml-100k.zip", "bytes": 4924029, "sha256": "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229", "urls": ["https://files.grouplens.org/datasets/movielens/ml-100k.zip"] }
        ]
    },
    "cora": {
        "title": "Cora",
        "description": "2,708 machine-learning papers, each the words of a dictionary of 1,433 it holds, and its subject of 7, with the 5,429 citations among them: a graph to classify nodes of",
        "page": "https://linqs.org/datasets/#cora",
        "license": "none stated; published by LINQS for research",
        "cite": "McCallum, A. K., Nigam, K., Rennie, J., & Seymore, K. (2000). Automating the Construction of Internet Portals with Machine Learning. Information Retrieval, 3, 127-163; Sen, P., Namata, G., Bilgic, M., Getoor, L., Gallagher, B., & Eliassi-Rad, T. (2008). Collective Classification in Network Data. AI Magazine, 29(3), 93-106.",
        "files": [
            { "name": "cora.tgz", "bytes": 168052, "sha256": "0d4ed463d1627bb7f3e8420effe8f5545fd492ae8f88dab44ce86cee7b26d7e8", "urls": ["https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"] }
        ]
    },
    "oxford-pets": {
        "title": "Oxford-IIIT Pets",
        "description": "7,349 photographs of 37 breeds of cats and dogs, each with a trimap of its pixels (pet, background, border) and its breed: images.tar.gz (JPEG) and annotations.tar.gz (the trimaps as PNG, the lists trainval.txt and test.txt), for segmentation",
        "page": "https://www.robots.ox.ac.uk/~vgg/data/pets/",
        "license": "CC BY-SA 4.0; the images' copyright stays with their owners",
        "cite": "Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). Cats and Dogs. CVPR 2012.",
        "onRequest": true,
        "files": [
            { "name": "annotations.tar.gz", "bytes": 19173078, "sha256": "52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91", "urls": ["https://thor.robots.ox.ac.uk/pets/annotations.tar.gz", "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"] },
            { "name": "images.tar.gz", "bytes": 791918971, "sha256": "67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d", "urls": ["https://thor.robots.ox.ac.uk/pets/images.tar.gz", "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"] }
        ]
    },
    "gpt2-tokenizer": {
        "title": "GPT-2's tokenizer",
        "description": "The vocabulary and merges of GPT-2's byte-pair encoding, 50,257 tokens, and its tokenizer.json",
        "page": "https://huggingface.co/openai-community/gpt2",
        "license": "MIT",
        "cite": "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners. OpenAI. https://github.com/openai/gpt-2",
        "files": [
            { "name": "vocab.json", "bytes": 1042301, "sha256": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783", "urls": [`${GPT2}vocab.json`] },
            { "name": "merges.txt", "bytes": 456318, "sha256": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5", "urls": [`${GPT2}merges.txt`] },
            { "name": "tokenizer.json", "bytes": 1355256, "sha256": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6", "urls": [`${GPT2}tokenizer.json`] }
        ]
    },
    "gpt2": {
        "title": "GPT-2 small's weights",
        "description": "The trained weights of GPT-2 small, 124 million parameters in float32, as a safetensors file",
        "page": "https://huggingface.co/openai-community/gpt2",
        "license": "MIT",
        "cite": "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners. OpenAI. https://github.com/openai/gpt-2",
        "onRequest": true,
        "files": [
            { "name": "model.safetensors", "bytes": 548105171, "sha256": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707", "urls": [`${GPT2}model.safetensors`] }
        ]
    },
    "clip-tokenizer": {
        "title": "CLIP's tokenizer",
        "description": "The vocabulary and merges of CLIP's byte-pair encoding, 49,408 tokens, and its tokenizer.json",
        "page": "https://huggingface.co/openai/clip-vit-base-patch32",
        "license": "MIT",
        "cite": "Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. arXiv:2103.00020. https://github.com/openai/CLIP",
        "files": [
            { "name": "vocab.json", "bytes": 862328, "sha256": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363", "urls": [`${CLIP}vocab.json`] },
            { "name": "merges.txt", "bytes": 524657, "sha256": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85", "urls": [`${CLIP}merges.txt`] },
            { "name": "tokenizer.json", "bytes": 2224041, "sha256": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842", "urls": [`${CLIP}tokenizer.json`] }
        ]
    },
    "bert-tokenizer": {
        "title": "BERT's tokenizer",
        "description": "The WordPiece vocabulary of BERT (base, uncased), 30,522 tokens, and its tokenizer.json",
        "page": "https://huggingface.co/google-bert/bert-base-uncased",
        "license": "Apache-2.0",
        "cite": "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. arXiv:1810.04805",
        "files": [
            { "name": "vocab.txt", "bytes": 231508, "sha256": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3", "urls": [`${BERT}vocab.txt`] },
            { "name": "tokenizer.json", "bytes": 466062, "sha256": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98", "urls": [`${BERT}tokenizer.json`] }
        ]
    },
    "mobilenet-v3-small": {
        "title": "MobileNetV3-Small's weights",
        "description": "torchvision's weights of MobileNetV3-Small trained on ImageNet, 2.5 million parameters in float32, as a PyTorch file (.pth)",
        "page": "https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html",
        "license": "BSD-3-Clause (torchvision's); trained on ImageNet, whose terms apply",
        "cite": "Howard, A., Sandler, M., Chu, G., et al. (2019). Searching for MobileNetV3. arXiv:1905.02244",
        "onRequest": true,
        "files": [
            { "name": "mobilenet_v3_small-047dcff4.pth", "bytes": 10306551, "sha256": "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f", "urls": [`${TORCHVISION}mobilenet_v3_small-047dcff4.pth`] }
        ]
    },
    "efficientnet-b0": {
        "title": "EfficientNet-B0's weights",
        "description": "torchvision's weights of EfficientNet-B0 trained on ImageNet, 5.3 million parameters in float32, as a PyTorch file (.pth)",
        "page": "https://pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html",
        "license": "BSD-3-Clause (torchvision's); trained on ImageNet, whose terms apply",
        "cite": "Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019. arXiv:1905.11946",
        "onRequest": true,
        "files": [
            { "name": "efficientnet_b0_rwightman-7f5810bc.pth", "bytes": 21444401, "sha256": "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934", "urls": [`${TORCHVISION}efficientnet_b0_rwightman-7f5810bc.pth`] }
        ]
    },
    "convnext-tiny": {
        "title": "ConvNeXt-Tiny's weights",
        "description": "torchvision's weights of ConvNeXt-Tiny trained on ImageNet, 28.6 million parameters in float32, as a PyTorch file (.pth)",
        "page": "https://pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html",
        "license": "BSD-3-Clause (torchvision's); trained on ImageNet, whose terms apply",
        "cite": "Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. CVPR 2022. arXiv:2201.03545",
        "onRequest": true,
        "files": [
            { "name": "convnext_tiny-983f1562.pth", "bytes": 114419221, "sha256": "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d", "urls": [`${TORCHVISION}convnext_tiny-983f1562.pth`] }
        ]
    },
    "deit-tiny": {
        "title": "DeiT-tiny's weights",
        "description": "Facebook's DeiT-tiny (a vision transformer of 12 layers, width 192, 3 heads, patches of 16 x 16) trained on ImageNet, 5.7 million parameters in float32, as a PyTorch file and its config.json, as transformers' ViT",
        "page": "https://huggingface.co/facebook/deit-tiny-patch16-224",
        "license": "Apache-2.0; trained on ImageNet, whose terms apply",
        "cite": "Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jégou, H. (2021). Training data-efficient image transformers & distillation through attention. ICML 2021. arXiv:2012.12877",
        "onRequest": true,
        "files": [
            { "name": "config.json", "bytes": 69592, "sha256": "e8786a68c993c04b8721c4d379e4f9de6a9564fba5987704dbf8696d53b7972d", "urls": [`${DEIT_TINY}config.json`] },
            { "name": "pytorch_model.bin", "bytes": 22950127, "sha256": "e1a51b0c81ff812e079d2189352747947879fee56429e4480064a6695cb34b2c", "urls": [`${DEIT_TINY}pytorch_model.bin`] }
        ]
    },
    "bert-mini": {
        "title": "BERT-Mini's weights",
        "description": "Google's BERT-Mini (uncased; 4 layers, width 256, 4 heads), 11 million parameters in float32, as a PyTorch file and its config.json; BERT's uncased vocabulary is bert-tokenizer's",
        "page": "https://huggingface.co/google/bert_uncased_L-4_H-256_A-4",
        "license": "Apache-2.0",
        "cite": "Turc, I., Chang, M.-W., Lee, K., & Toutanova, K. (2019). Well-Read Students Learn Better: On the Importance of Pre-training Compact Models. arXiv:1908.08962",
        "onRequest": true,
        "files": [
            { "name": "config.json", "bytes": 383, "sha256": "61716a972c73e9cc1d6f1165e27e577c1f4012a3cc480e431f427a78d5071ece", "urls": [`${BERT_MINI}config.json`] },
            { "name": "pytorch_model.bin", "bytes": 45088961, "sha256": "01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4", "urls": [`${BERT_MINI}pytorch_model.bin`] }
        ]
    },
    "smollm-135m": {
        "title": "SmolLM-135M's weights and tokenizer",
        "description": "Hugging Face's SmolLM-135M, a Llama of 30 layers, width 576, 9 query and 3 key-value heads: model.safetensors (float32) and config.json, and its byte-pair tokenizer's vocab.json, merges.txt and tokenizer.json",
        "page": "https://huggingface.co/HuggingFaceTB/SmolLM-135M",
        "license": "Apache-2.0",
        "cite": "Allal, L. B., Lozhkov, A., Bakouch, E., von Werra, L., & Wolf, T. (2024). SmolLM - blazingly fast and remarkably powerful. Hugging Face. https://huggingface.co/blog/smollm",
        "onRequest": true,
        "files": [
            { "name": "config.json", "bytes": 724, "sha256": "a1fe6f43e20f7a6c6dbc6380222af9526b5cef262446391a281c038249e3e3b7", "urls": [`${SMOLLM}config.json`] },
            { "name": "model.safetensors", "bytes": 538090408, "sha256": "c7a387d6fe81ca6dd304aeb809bda3932ff1bbef3ca41c9484502f2f448dc093", "urls": [`${SMOLLM}model.safetensors`] },
            { "name": "vocab.json", "bytes": 800662, "sha256": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79", "urls": [`${SMOLLM}vocab.json`] },
            { "name": "merges.txt", "bytes": 466391, "sha256": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510", "urls": [`${SMOLLM}merges.txt`] },
            { "name": "tokenizer.json", "bytes": 2104556, "sha256": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c", "urls": [`${SMOLLM}tokenizer.json`] }
        ]
    }
};

/** The names that "all the datasets" means: every entry but those kept for when they are asked for. */
export const USUAL = Object.keys(DATASETS).filter((name) => !DATASETS[name].onRequest);
