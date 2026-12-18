export const classifierProfiles = [
    {
        id: "knn",
        name: "K-Nearest Neighbors",
        abbreviation: "KNN",
        category: "Instance-Based Learning",
        color: "#818cf8",

        variants: ["knn_1", "knn_3", "knn_5"],

        description:
            "Classifies handwritten digits by identifying the most similar images in the training dataset using Euclidean distance.",

        architecture: [
            "784 Input Features",
            "Euclidean Distance",
            "Nearest Neighbors",
            "Majority Vote",
        ],

        methodology:
            "The classifier retains the training examples and compares each new image against them. Three neighborhood configurations are evaluated: k=1, k=3, and k=5.",

        strengths: [
            "Strong validation performance",
            "No iterative parameter training",
            "Simple and interpretable decision process",
            "Supports multiple neighborhood configurations",
        ],

        limitations: [
            "Requires access to stored training examples",
            "Computationally expensive distance calculations",
            "Sensitive to input representation",
            "Inference cost increases with dataset size",
        ],

        complexity: {
            training: "O(N × D) storage preparation",
            inference: "O(N × D) distance computation",
            storage: "O(N × D)",
        },
    },

    {
        id: "naive_bayes",
        name: "Bernoulli Naive Bayes",
        abbreviation: "NB",
        category: "Probabilistic Learning",
        color: "#34d399",

        variants: ["naive_bayes"],

        description:
            "Estimates the probability of each digit class using binary pixel features, learned class priors, and conditional pixel probabilities.",

        architecture: [
            "784 Input Features",
            "Binary Threshold",
            "Class Likelihoods",
            "Posterior Scores",
        ],

        methodology:
            "Pixel intensities are converted into binary features. Class priors and conditional probabilities are estimated using the training data, with Laplace smoothing applied to avoid zero probabilities.",

        strengths: [
            "Efficient training and inference",
            "Compact learned representation",
            "Probabilistic classification",
            "Effective classical baseline",
        ],

        limitations: [
            "Assumes conditional feature independence",
            "Discards grayscale intensity information",
            "Does not explicitly learn spatial relationships",
            "Estimated probabilities may be overconfident",
        ],

        complexity: {
            training: "O(N × D)",
            inference: "O(C × D)",
            storage: "O(C × D)",
        },
    },

    {
        id: "linear",
        name: "Linear Classifier",
        abbreviation: "LC",
        category: "Linear Learning",
        color: "#fbbf24",

        variants: ["linear"],

        description:
            "Learns weighted combinations of pixel intensities to calculate classification scores for each digit.",

        architecture: [
            "784 Input Features",
            "Weight Matrix",
            "Bias Vector",
            "10 Class Scores",
        ],

        methodology:
            "The model minimizes squared-error loss against one-hot encoded labels using full-batch gradient descent. The digit with the highest raw classification score is selected.",

        strengths: [
            "Fast inference",
            "Compact parameter representation",
            "Straightforward mathematical formulation",
            "Useful optimization baseline",
        ],

        limitations: [
            "Limited to linear decision boundaries",
            "Cannot directly learn nonlinear features",
            "Raw scores are not probabilities",
            "Sensitive to optimization settings",
        ],

        complexity: {
            training: "O(E × N × D × C)",
            inference: "O(D × C)",
            storage: "O(D × C)",
        },
    },

    {
        id: "mlp",
        name: "Multilayer Perceptron",
        abbreviation: "MLP",
        category: "Deep Learning",
        color: "#ec4899",

        variants: ["mlp"],

        description:
            "Uses fully connected neural network layers and nonlinear activation to learn complex relationships between image pixels.",

        architecture: [
            "784 Input Features",
            "64 Hidden Units",
            "ReLU Activation",
            "10 Output Classes",
        ],

        methodology:
            "The neural network learns through backpropagation and mini-batch stochastic gradient descent using cross-entropy loss.",

        strengths: [
            "Learns nonlinear decision boundaries",
            "Efficient batched inference",
            "Strong optimized validation performance",
            "Flexible neural network architecture",
        ],

        limitations: [
            "Flattens the spatial image representation",
            "Requires iterative training",
            "Sensitive to hyperparameter selection",
            "May overfit with extended training",
        ],

        complexity: {
            training: "O(E × N × P)",
            inference: "O(P)",
            storage: "O(P)",
        },

        parameters: 50890,
    },

    {
        id: "cnn",
        name: "Convolutional Neural Network",
        abbreviation: "CNN",
        category: "Deep Learning",
        color: "#a855f7",

        variants: ["cnn"],

        description:
            "Learns spatial image features through convolutional filters, nonlinear activation, and pooling operations.",

        architecture: [
            "28 × 28 Image",
            "8 Convolution Filters",
            "16 Convolution Filters",
            "10 Output Classes",
        ],

        methodology:
            "Two convolutional stages with ReLU activation and max pooling extract spatial features. A fully connected output layer produces digit classification scores.",

        strengths: [
            "Preserves spatial image relationships",
            "Learns local features and digit patterns",
            "Compact trained model",
            "Strong accuracy and inference trade-off",
        ],

        limitations: [
            "Requires iterative neural network training",
            "Sensitive to training configuration",
            "May overfit with extended training",
            "Performance can decrease on unfamiliar handwriting",
        ],

        complexity: {
            training: "Depends on epochs and convolution operations",
            inference: "Depends on feature maps and filter sizes",
            storage: "O(P)",
        },

        parameters: 9098,
        isDefault: true,
    },
];