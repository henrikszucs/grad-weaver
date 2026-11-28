// Where every dataset comes from: its files, the addresses they are downloaded from (tried in
// order), their size and SHA-256 hash, and the dataset's license and citation.
//
// Where a publisher gives a hash, the file was checked against it before its SHA-256 was taken
// here: the MD5 sums of MNIST (as torchvision lists them), of Fashion-MNIST (its README) and of
// CIFAR-10 and CIFAR-100 (their page), and scikit-learn's SHA-256 of California Housing. The
// other hashes are of the files as downloaded from their official source.
//
// CI caches the downloads under a key made from this file, so changing it downloads again.

const UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases";
const MNIST_MIRRORS = ["https://storage.googleapis.com/cvdf-datasets/mnist/", "https://ossci-datasets.s3.amazonaws.com/mnist/"];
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
    }
};
