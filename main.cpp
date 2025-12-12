#include <iostream>
#include <fstream>
#include <algorithm>
#include <random>
#include "NeuralNetwork.hpp"


RowVector extractFeatures(const RowVector& imageFlat) {
    const int H = 16;
    const int W = 16;
    const float tol = 0.02f;

    Eigen::Matrix<Scalar, H, W, Eigen::RowMajor> img;
    assert(imageFlat.size() == H * W);
    for (int i = 0; i < H * W; ++i) {
        int r = i / W;
        int c = i % W;
        img(r, c) = imageFlat[i];
    }

    // left right symmetry
    int diffCount = 0;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            Scalar left = img(r, c);
            Scalar right = img(r, W - 1 - c);
            if (std::fabs(left - right) > tol) {
                diffCount++;
            }
        }
    }

    // avg intensty 
    Scalar intensity = 0.0f;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            intensity += img(r, c);
        }
    }

    RowVector feat(2);
    feat[0] = diffCount;
    feat[1] = intensity;

    return feat;
}

void loadData(const std::string& filename, std::vector<RowVector>& inputs, std::vector<Scalar>& labels){
    std::ifstream in(filename);
    if (!in) {
        std::cerr << "Could not open file: " << filename << "\n";
        return;
    }

    const int inputDim = 16 * 16;

    while (true) {
        int label;
        if (!(in >> label)) {
            break;
        }

        RowVector imgFlat(inputDim);
        for (int i = 0; i < inputDim; ++i) {
            float pix;
            if (!(in >> pix)) {
                return;
            }
            imgFlat[i] = pix;
        }

        Scalar y = (label == 1) ? Scalar(1.0f) : Scalar(-1.0f);

        RowVector feat = extractFeatures(imgFlat);

        inputs.push_back(feat);
        labels.push_back(y);
    }
}

void normalizeFeatures(std::vector<RowVector>& inputs) {
    if (inputs.empty()) return;

    Scalar symMin = inputs[0][0];
    Scalar symMax = inputs[0][0];
    Scalar intenMin = inputs[0][1];
    Scalar intenMax = inputs[0][1];

    for (const auto& x : inputs) {
        if (x[0] < symMin) symMin = x[0];
        if (x[0] > symMax) symMax = x[0];
        if (x[1] < intenMin) intenMin = x[1];
        if (x[1] > intenMax) intenMax = x[1];
    }

    auto norm = [](Scalar v, Scalar vmin, Scalar vmax) -> Scalar {
        if (std::fabs(vmax - vmin) < 1e-8f) return Scalar(0.0f);
        return Scalar(2.0f) * ((v - vmin) / (vmax - vmin)) - Scalar(1.0f);
    };

    for (auto& x : inputs) {
        x[0] = norm(x[0], symMin, symMax);
        x[1] = norm(x[1], intenMin, intenMax);
    }
}

void runVariableLRExperiment(NeuralNetwork& net, const std::vector<RowVector>& inputs, const std::vector<Scalar>& labels){
    const std::size_t N = inputs.size();

    const int maxEpochs = 2000000;
    Scalar eta = 0.01f;
    const Scalar alpha = 1.001f;
    const Scalar beta = 0.999f;
    const Scalar eta_min = 1e-2f;
    const Scalar eta_max = 0.1f;

    std::ofstream log("ein_vs_iter.txt");

    Scalar Ein_prev = net.computeEin(inputs, labels);
    Scalar lastLoggedEin = Ein_prev;

    for (int epoch = 0; epoch < maxEpochs; ++epoch) {
        net.setLearningRate(eta);

        // gradient descent step over entire dataset
        for (std::size_t n = 0; n < N; ++n) {
            net.propagateForward(inputs[n]);
            net.propagateBackward(labels[n]);
        }

        //learning rate variable adjustments
        Scalar Ein_curr = net.computeEin(inputs, labels);

        if (Ein_curr < Ein_prev) {
            eta *= alpha;
        }
        else if (Ein_curr > Ein_prev) {
            eta *= beta;
        }

        if (eta < eta_min) eta = eta_min;
        if (eta > eta_max) eta = eta_max;

        Ein_prev = Ein_curr;

        Scalar ratio = Ein_curr / lastLoggedEin;
        log << epoch << " " << Ein_curr << "\n";
        lastLoggedEin = Ein_curr;
    
        
    }
}


void runSGDExperiment(NeuralNetwork& net, const std::vector<RowVector>& inputs, const std::vector<Scalar>& labels){
    const int maxIter = 20000000;
    const Scalar eta = 0.01f;

    net.setLearningRate(eta);

    const std::size_t N = inputs.size();
    std::ofstream log("ein_vs_iter_sgd.txt");

    for (int t = 0; t < maxIter; ++t) {
        int n = std::rand() % int(N);

        net.propagateForward(inputs[n]);
        net.propagateBackward(labels[n]);

        if (t % 1000 == 0) {
            Scalar Ein = net.computeEin(inputs, labels);

            Scalar epochs = Scalar(t) / Scalar(N);

            log << epochs << " " << Ein << "\n";
        }
    }
}


void runVariableLRWithEarlyStopping(NeuralNetwork& net, const std::vector<RowVector>& Xtrain, const std::vector<Scalar>& Ytrain, const std::vector<RowVector>& Xval, const std::vector<Scalar>& Yval){
    const std::size_t N = Xtrain.size();

    const int maxEpochs = 2000000;
    Scalar eta = 0.01f;
    const Scalar alpha = 1.001f;
    const Scalar beta = 0.999f;
    const Scalar eta_min = 1e-2f;
    const Scalar eta_max = 0.1f;

    const int patience = 10000;
    int epochsSinceBest = 0;

    std::ofstream log("ein_vs_iter.txt");

    Scalar Ein_train = net.computeEin(Xtrain, Ytrain);
    Scalar Ein_val = net.computeEin(Xval, Yval);

    Scalar bestValEin = Ein_val;
    std::vector<Matrix> bestW;
    std::vector<RowVector> bestB;
    net.getParams(bestW, bestB);

    for (int epoch = 0; epoch < maxEpochs; ++epoch) {
        net.setLearningRate(eta);

        for (std::size_t n = 0; n < N; ++n) {
            net.propagateForward(Xtrain[n]);
            net.propagateBackward(Ytrain[n]);
        }

        Ein_train = net.computeEin(Xtrain, Ytrain);
        Ein_val = net.computeEin(Xval, Yval);

        Scalar Ein_prev = Ein_train;
        if (Ein_train < Ein_prev) {
            eta *= alpha;
        }
        else if (Ein_train > Ein_prev) {
            eta *= beta;
        }
        if (eta < eta_min) eta = eta_min;
        if (eta > eta_max) eta = eta_max;
        Ein_prev = Ein_train;

        log << epoch << " " << Ein_train << " " << Ein_val << "\n";

        if (Ein_val < bestValEin) {
            bestValEin = Ein_val;
            epochsSinceBest = 0;
            net.getParams(bestW, bestB);
        }
        else {
            ++epochsSinceBest;
        }

        if (epochsSinceBest > patience) {
            std::cout << "Early stopping at epoch " << epoch << " with best validation Ein = " << bestValEin << "\n";
            break;
        }
    }

    net.setParams(bestW, bestB);
}


void runSGDExperimentWithEarlyStopping(NeuralNetwork& net, const std::vector<RowVector>& Xtrain, const std::vector<Scalar>& Ytrain, const std::vector<RowVector>& Xval, const std::vector<Scalar>& Yval){
    const std::size_t Ntrain = Xtrain.size();
    const int maxIter = 20000000;
    const int patience = 50;
    const Scalar eta = 0.01f;

    net.setLearningRate(eta);

    std::ofstream log("ein_vs_iter_sgd.txt");

    Scalar bestValEin = net.computeEin(Xval, Yval);
    std::vector<Matrix> bestW;
    std::vector<RowVector> bestB;
    net.getParams(bestW, bestB);

    int sinceImprovement = 0;
    int bestIter = 0;
    Scalar bestEpoch = Scalar(0);

    for (int t = 0; t < maxIter; ++t) {
        int n = std::rand() % static_cast<int>(Ntrain);

        net.propagateForward(Xtrain[n]);
        net.propagateBackward(Ytrain[n]);

        if (t % 1000 == 0) {
            Scalar EinTrain = net.computeEin(Xtrain, Ytrain);
            Scalar EinVal = net.computeEin(Xval, Yval);

            Scalar epochs = Scalar(t) / Scalar(Ntrain);

            log << epochs << " " << EinTrain << " " << EinVal << "\n";

            if (EinVal < bestValEin) {
                bestValEin = EinVal;
                bestIter = t;
                bestEpoch = epochs;
                net.getParams(bestW, bestB);
                sinceImprovement = 0;
            }
            else {
                ++sinceImprovement;
                if (sinceImprovement >= patience) {
                    break;
                }
            }
        }
    }

    net.setParams(bestW, bestB);

    std::cout << "Best validation Ein = " << bestValEin << " at iteration t = " << bestIter << " (iteration/N ≈ " << bestEpoch << ")\n";
}



void dumpDecisionGrid(NeuralNetwork& net, const std::string& filename, int gridRes = 200){
    std::ofstream out(filename);

    for (int i = 0; i < gridRes; ++i) {
        for (int j = 0; j < gridRes; ++j) {
            Scalar sym = -1.0f + 2.0f * i / (gridRes - 1);
            Scalar inten = -1.0f + 2.0f * j / (gridRes - 1);

            RowVector x(2);
            x[0] = sym;
            x[1] = inten;

            net.propagateForward(x);
            Scalar z = net.getOutput()[0];

            out << sym << " " << inten << " " << z << "\n";
        }
    }
}

int main() {
    std::vector<RowVector> inputs;
    std::vector<Scalar> labels;

    loadData("D_train.txt", inputs, labels);
    normalizeFeatures(inputs);

    const std::size_t N = inputs.size();

    std::vector<std::size_t> idx(N);
    for (std::size_t i = 0; i < N; ++i) idx[i] = i;

    std::mt19937 rng(12345);
    std::shuffle(idx.begin(), idx.end(), rng);

    const std::size_t Ntrain = 250;
    const std::size_t Nval = 50;

    std::vector<RowVector> Xtrain, Xval;
    std::vector<Scalar> Ytrain, Yval;
    Xtrain.reserve(Ntrain);
    Ytrain.reserve(Ntrain);
    Xval.reserve(Nval);
    Yval.reserve(Nval);

    for (std::size_t i = 0; i < Ntrain; ++i) {
        std::size_t k = idx[i];
        Xtrain.push_back(inputs[k]);
        Ytrain.push_back(labels[k]);
    }
    for (std::size_t i = 0; i < Nval; ++i) {
        std::size_t k = idx[Ntrain + i];
        Xval.push_back(inputs[k]);
        Yval.push_back(labels[k]);
    }

    std::vector<unsigned int> topo = {2, 10, 1};
    NeuralNetwork net(topo, 0.01f);
    net.setOutputActivation(OutputActivation::Identity);

    runSGDExperimentWithEarlyStopping(net, Xtrain, Ytrain, Xval, Yval);

    std::vector<RowVector> test_inputs;
    std::vector<Scalar> test_labels;
    loadData("D_test.txt", test_inputs, test_labels);
    normalizeFeatures(test_inputs);

    Scalar testEin = net.computeEin(test_inputs, test_labels);
    std::cout << "Test Ein = " << testEin << "\n";

    dumpDecisionGrid(net, "decision_grid.txt", 200);

    return 0;
}