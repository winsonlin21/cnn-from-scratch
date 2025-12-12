#include "NeuralNetwork.hpp"
#include <cassert>
#include <cmath>
#include <random>

// constructor
NeuralNetwork::NeuralNetwork(const std::vector<unsigned int>& topology_, Scalar learningRate_) {
    this->topology = topology_;
    this->learningRate = learningRate_;
    const std::size_t L = topology.size();

    neuronLayers.resize(L);
    cacheLayers.resize(L);
    deltas.resize(L);
    biases.resize(L);

    for (std::size_t l = 0; l < L; ++l) {
        const unsigned int layerSize = topology[l];

        neuronLayers[l] = RowVector::Zero(layerSize);
        cacheLayers[l] = RowVector::Zero(layerSize);
        deltas[l] = RowVector::Zero(layerSize);
        biases[l] = RowVector::Zero(layerSize);
    }


    weights.resize(L - 1);
    for (std::size_t l = 0; l < L - 1; ++l) {
        const unsigned int inSize = topology[l];
        const unsigned int outSize = topology[l + 1];

        weights[l] = 0.1f * Matrix::Random(inSize, outSize);
    }
}


void NeuralNetwork::propagateForward(const RowVector& input) {
    neuronLayers[0] = input;
    cacheLayers[0] = input;
    const std::size_t L = topology.size();

    for (std::size_t l = 1; l < L; ++l) {
        const std::size_t prev = l - 1;

        cacheLayers[l] = neuronLayers[prev] * weights[prev];
        cacheLayers[l] += biases[l];

        
        bool isLast = (l == L - 1);
        if (!isLast) {
            for (int i = 0; i < neuronLayers[l].size(); ++i) {
                neuronLayers[l][i] = std::tanh(cacheLayers[l][i]);
            }
        } 
        else {
            if (outAct == OutputActivation::Identity) {
                neuronLayers[l] = cacheLayers[l];
            } 
            else if (outAct == OutputActivation::Tanh) {
                for (int i = 0; i < neuronLayers[l].size(); ++i) {
                    neuronLayers[l][i] = std::tanh(cacheLayers[l][i]);
                }
            } 
            else if (outAct == OutputActivation::Sign) {
                for (int i = 0; i < neuronLayers[l].size(); ++i) {
                    Scalar z = cacheLayers[l][i];
                    neuronLayers[l][i] = (z >= Scalar(0.0f)) ? Scalar(1.0f) : Scalar(-1.0f);
                }
            }
        }
    }
}


void NeuralNetwork::propagateBackward(Scalar target) {
    const std::size_t L = topology.size();

    //output layer
    RowVector& a_L = neuronLayers[L - 1];
    RowVector& delta_L = deltas[L - 1];

    assert(a_L.size() == 1);

    Scalar y_hat = a_L[0];
    Scalar diff = y_hat - target;

    if (outAct == OutputActivation::Identity || outAct == OutputActivation::Sign) {
        delta_L[0] = Scalar(0.5f) * diff;
    } 
    else if (outAct == OutputActivation::Tanh) {
        Scalar gprime_out = Scalar(1.0f) - y_hat * y_hat;
        delta_L[0] = Scalar(0.5f) * diff * gprime_out;
    }


    // hidden layer to calc gradients
    for (int l = static_cast<int>(L) - 2; l > 0; --l) {
        const Matrix& W_next = weights[l];
        const RowVector& a_l = neuronLayers[l];
        const RowVector& delta_next = deltas[l + 1];

        RowVector weighted = delta_next * W_next.transpose();

        RowVector gprime(a_l.size());
        for (int i = 0; i < gprime.size(); ++i) {
            gprime[i] = Scalar(1.0f) - a_l[i] * a_l[i];
        }

        deltas[l] = weighted.cwiseProduct(gprime);
    }

    // grad desc
    for (std::size_t l = 0; l < L - 1; ++l) {
        const RowVector& a_l = neuronLayers[l];
        const RowVector& delta_next = deltas[l + 1];

        Matrix gradW = a_l.transpose() * delta_next;
        RowVector gradB = delta_next;

        // used for problem 1
        // std::cout << "Layer " << l << " -> " << (l + 1) << ":\n";
        // std::cout << "dEin/dW[" << l << "] =\n" << gradW << "\n";
        // std::cout << "dEin/db[" << (l + 1) << "] = " << gradB << "\n\n";

        weights[l] -= learningRate * (gradW + lambdaDecay * weights[l]);
        biases[l + 1] -= learningRate * gradB;
    }
}

Scalar NeuralNetwork::computeEin(const std::vector<RowVector>& inputs, const std::vector<Scalar>& targets){
    const std::size_t N = inputs.size();
    Scalar totalSqErr = 0.0f;

    for (std::size_t n = 0; n < N; ++n) {
        propagateForward(inputs[n]);
        Scalar y_hat = neuronLayers.back()[0];
        Scalar diff  = y_hat - targets[n];
        totalSqErr  += diff * diff;
    }

    return totalSqErr / (4.0f * static_cast<Scalar>(N));
}

Scalar NeuralNetwork::getSignedOutput() const {
    const RowVector& out = neuronLayers.back();
    assert(out.size() == 1);

    Scalar z = out[0];
    return (z >= Scalar(0.0f)) ? Scalar(1.0f) : Scalar(-1.0f);
}


const RowVector& NeuralNetwork::getOutput() const {
    return neuronLayers.back();
}

void NeuralNetwork::setAllParams(Scalar scale) {
    const std::size_t L = topology.size();

    for (std::size_t l = 0; l < L - 1; ++l) {
        weights[l] = scale * Matrix::Random(weights[l].rows(), weights[l].cols());
    }

    for (std::size_t l = 1; l < L; ++l) {
        biases[l] = scale * RowVector::Random(biases[l].size());
    }
}


void NeuralNetwork::getParams(std::vector<Matrix>& W, std::vector<RowVector>& b) const {
    W = weights;
    b = biases;
}

void NeuralNetwork::setParams(const std::vector<Matrix>& W, const std::vector<RowVector>& b) {
    weights = W;
    biases  = b;
}
