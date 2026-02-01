import numpy as np
class neuralNetwork:
    def __init__(self,inputnodes, hiddennodes, outputnodes, learningrate):
        self.inodes = inputnodes
        self.hnodes = hiddennodes
        self.onodes = outputnodes
        self.lr = learningrate
        self.wih = np.random.normal(0.0,pow(self.hnodes,-0.5),(self.hnodes,self.inodes))
        self.who = np.random.normal(0.0,pow(self.onodes,-0.5),(self.onodes,self.inodes))
        self.activation_function = lambda x: 1/(1+np.exp(-x))
    def train(self,inputs_list,targets_list):
        inputs = np.array(inputs_list).T
        targets = np.array(targets_list).T
        hidden_inputs = self.wih @ inputs
        hidden_outputs = self.activation_function(hidden_inputs)
        final_inputs = self.who @ hidden_outputs
        final_outputs = self.activation_function(final_inputs)
        error = targets_list - final_outputs
        hidden_error = self.who.T @ error

        self.who += self.lr * np.dot((error * final_outputs * (1- final_outputs)), hidden_outputs.T)
        self.wih += self.lr* np.dot((hidden_error * hidden_outputs * (1- hidden_outputs)), inputs.T)
    def predict(self,inputs_list):
        inputs = np.array(inputs_list).T
        hidden_inputs = self.wih @ inputs
        hidden_outputs = self.activation_function(hidden_inputs)
        final_inputs = self.who @ hidden_outputs
        final_outputs = self.activation_function(final_inputs)
        return final_outputs