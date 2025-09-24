import pandas as pd 
import numpy as np 
import math 
import matplotlib.pyplot as plt 
#import SEED

np.random.seed(987)


class Network():
    def __init__(self,inputData:int,outputData:int,*hiddenLayers:int):
        """
        Gather the information about the structure of the neural network:
            -Size of the input
            -Size of the Output
            -Size of the hidden layers

        """

        try:
            total_layers=inputData+outputData+len(hiddenLayers)
            if len(hiddenLayers)==0:
                raise "Hidden layers can not be 0"
            elif len(hiddenLayers)==1:
                self.weight_matrices=[np.random.rand(inputData,hiddenLayers[0]),np.random.rand(hiddenLayers[0],outputData)]
            else:
            
                self.weight_matrices=[np.random.rand(inputData,hiddenLayers[0]),np.random.rand(hiddenLayers[-1],outputData)]
                for i in range(len(hiddenLayers) -2):
                    
                    self.weight_matrices.append(np.random.rand(hiddenLayers[i],hiddenLayers[i+1]))
                self.weight_matrices.append(np.random.rand(hiddenLayers[-1],outputData))
        except:
            print("Error creating the weight matrices")
        try:
            self.inputData=np.random.rand(inputData)
            self.outputData=np.random.rand(outputData)
            self.hiddenLayers=[]
            for layer in hiddenLayers:
                self.hiddenLayers.append(np.random.rand(layer))
        except:
            print("Error creating the layers")  


class Neuron():
    def __init__(self):
        pass





NN=Network(4,2,5,3,2,9)

print(len(NN.weight_matrices))