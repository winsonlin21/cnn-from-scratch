#include <eigen3/Eigen/Eigen>
#include <vector>
#include <iostream>

enum class OutputActivation {
    Identity,
    Tanh,
    Sign
};

typedef float Scalar;
typedef Eigen::MatrixXf Matrix;
typedef Eigen::RowVectorXf RowVector;

class NeuralNetwork {
public:
    NeuralNetwork(const std::vector<unsigned int>& topology, Scalar learningRate = Scalar(0.01f));

    void propagateForward(const RowVector& input);

    void propagateBackward(Scalar target);

    Scalar computeEin(const std::vector<RowVector>& inputs, const std::vector<Scalar>& targets) const;

    Scalar getSignedOutput() const;

    Scalar getLearningRate() const {return learningRate;}

    const RowVector& getOutput() const;

    Scalar computeEin(const std::vector<RowVector>& inputs, const std::vector<Scalar>& targets);

    void getParams(std::vector<Matrix>& W, std::vector<RowVector>& b) const;
    void setParams(const std::vector<Matrix>& W, const std::vector<RowVector>& b);


    void setAllParams(Scalar base);

    void setOutputActivation(OutputActivation act) {outAct = act;}
    void setLearningRate(Scalar lr) {learningRate = lr;}
    void setWeightDecay(Scalar lambda) {lambdaDecay = lambda;}

private:
    std::vector<unsigned int> topology;
    Scalar learningRate;

    std::vector<RowVector> neuronLayers;
    std::vector<RowVector> cacheLayers;
    std::vector<RowVector> deltas;
    std::vector<Matrix> weights;
    std::vector<RowVector> biases;

    Scalar lambdaDecay = Scalar(0.0f);

    OutputActivation outAct = OutputActivation::Identity;


};
