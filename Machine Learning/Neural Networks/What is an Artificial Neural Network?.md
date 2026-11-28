
- motivate the subject of ANNs by modeling linear regression with a single-layer perceptron and logistic regression by multi-layer perceptron

# 1. Definitions (from Wikipedia)

## 1.1. [Artificial Neural Networks](https://en.wikipedia.org/wiki/Neural_network_(machine_learning)):
"
	*In [machine learning](https://en.wikipedia.org/wiki/Machine_learning "Machine learning"), a **neural network** (**NN**) or **artificial neural network** (**ANN**) is a [computational model](https://en.wikipedia.org/wiki/Computational_model "Computational model") inspired by the structure and functions of [biological neural networks](https://en.wikipedia.org/wiki/Biological_neural_networks "Biological neural networks").[1](https://en.wikipedia.org/wiki/Neural_network_\(machine_learning\)#cite_note-1)[2](https://en.wikipedia.org/wiki/Neural_network_\(machine_learning\)#cite_note-2)[3](https://en.wikipedia.org/wiki/Neural_network_\(machine_learning\)#cite_note-3)***
	.
	*A neural network consists of connected units or nodes called [artificial neurons](https://en.wikipedia.org/wiki/Artificial_neuron "Artificial neuron"), which loosely model the [neurons](https://en.wikipedia.org/wiki/Neuron "Neuron") in the brain. These are connected by edges, which model the [synapses](https://en.wikipedia.org/wiki/Synapse "Synapse") in the brain. Each artificial neuron receives signals from connected neurons, then processes them and sends a signal to other connected neurons. The "signal" is a [real number](https://en.wikipedia.org/wiki/Real_number "Real number"), and the output of each neuron is computed by some non-linear function of the totality of its inputs, called the [activation function](https://en.wikipedia.org/wiki/Activation_function "Activation function"). The strength of the signal at each connection is determined by a weight, which adjusts as part of the training process.
	.	
	Groups of neurons are aggregated into layers. Each layer performs a transformation on its inputs. Signals travel from the first layer (the input layer) to the last layer (the output layer), typically passing through multiple intermediate layers ([hidden layers](https://en.wikipedia.org/wiki/Hidden_layer "Hidden layer")). A network is typically called a [deep neural network](https://en.wikipedia.org/wiki/Deep_neural_network "Deep neural network") if it has at least two hidden layers. Deep neural networks are capable of learning sophisticated hierarchical representations.[4](https://en.wikipedia.org/wiki/Neural_network_\(machine_learning\)#cite_note-4)[5](https://en.wikipedia.org/wiki/Neural_network_\(machine_learning\)#cite_note-5)
	.
	Training neural networks is a compute-intensive process, accelerated by the use of [graphics processing units](https://en.wikipedia.org/wiki/Graphics_processing_units "Graphics processing units") (GPUs), and large datasets.

<div align="center" width="100%" height="100%">
	<img src="assets/MLP.svg">
</div>
## Definition

In machine learning, A **Neuron** is a mathematical structure _vaguely_ inspired by the biological neuron, so let's start by looking at that first. from Wikipedia:

<div>
  <img src="images/Blausen_0657_MultipolarNeuron.png" align="left" width="40%" height="100%" style="margin-right: 20px; margin-bottom: 10px;">
  <p>
    “A <b>neuron</b> (American English), <b>neurone</b> (British English), or <b>nerve cell</b>, is a cell that is <b>excitable</b>, firing electric signals called <b>action potentials</b> across a <b>neural network</b> in the <b>nervous system</b>, mainly in the central nervous system, and helps to receive and conduct <b>impulses</b>. Neurons communicate with other cells via <b>synapses</b>, which are specialized connections that commonly use minute amounts of chemical neurotransmitters to pass the electric signal from the presynaptic neuron to the target cell through the synaptic gap.” TODO: add a reference
  </p>
</div>

while the anatomy of such a neuron is quite complexe, the mathematically inspired model of it is much more accessible. In machine learning, we abstract a few key behaviors:

- **Excitability**: The neuron's ability to be excited or, in machine learning terms, **activated**, in response to input signals
- **Signal propagation**: an activated neuron can transmit signals to other neurons in the network
- **Weighted connections**: some inputs influence the neuron more strongly than others

We usually visualize such an abstraction as a mathematical construct illustrated in the following diagram:
<div align="center" width="100%" height="100%"> <img src="tex/nn/neuron.svg"> </div>
We first need to define a **linear combination** of vectors (or vector components) as an expression where you multiply each term by a scalar and sum the results.

TODO: illustrate

We can therefore write the complete formula for the activation of a neuron, noted $z$, as the linear combination of the **input vector** $x = (x_1, x_2, ..., x_n)$  and a **weight vector** $w=(w_1, w_2, ..., w_n)$, plus a **constant offset** $b$:
$$ z = \sum_{i=0}^n w_i x_i + b = x_1 w_1 + x_2 w_2 + \dots + x_n w_n + b $$
TODO: motivate the bias

We usually want to chain such neurons to form **neural networks** as illustrated:

<div align="center" width="100%" height="100%"> <img src="tex/nn/ann.svg"> </div>

TODO: motivate the activation function

## The Perceptron

Let us start by looking at the simplest form of a neural network developed in the 1950s (although neural networks themselves were first invented in 1943).

The **Perceptron** is a **supervised learning** algorithm for **binary classification**.

TODO: definition and truth table learning
TODO: XOR, linear separability, and MLPs
# Gradient Descent
[[Chap_1_Cous_DL _Gaceb_c.pdf#page=23&selection=60,11,60,52|Chap_1_Cous_DL _Gaceb_c, page 23]]
Let's consider a simple neural network with only 4 neurons:

<div align="center" width="100%" height="100%"> <img src="tex/nn/gradient_descent_example.svg"> </div>

TODO: switch to a linear regression example for how it demonstrates gradient descent

...
