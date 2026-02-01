from neuralNetwork import *
inputnodes = 3
hiddennodes = 3
outputnodes = 3
learningrate = 0.3
inputs_list = [1,1,1]
network = neuralNetwork(inputnodes, hiddennodes, outputnodes, learningrate)
print(network.predict(inputs_list))