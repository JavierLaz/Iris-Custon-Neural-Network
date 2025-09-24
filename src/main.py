import pandas as pd 
import numpy as np 
import math 
import matplotlib.pyplot as plt 
import random

random.seed(987)
np.random.seed(987)

data=pd.read_csv("data/cleaned_iris.csv")



class Network():
    def __init__(self,inputData:int,outputData:int,*hiddenLayers:int):
        """
        Gather the information about the structure of the neural network:
            -Size of the input
            -Size of the Output
            -Size of the hidden layers

        """

        try:
           
            if len(hiddenLayers)==0:
                raise "Hidden layers can not be 0"
            elif len(hiddenLayers)==1:
                self.weight_matrices=[np.random.rand(inputData,hiddenLayers[0]),np.random.rand(hiddenLayers[0],outputData)]
                self.bias=[np.random.rand(hiddenLayers[0]),np.random.rand(outputData)]

            else:
                
                self.weight_matrices=[np.random.rand(inputData,hiddenLayers[0])]
                self.bias=[]
                for i in range(len(hiddenLayers) -1):
                    
                    self.weight_matrices.append(np.random.rand(hiddenLayers[i],hiddenLayers[i+1]))
                    self.bias.append(np.random.rand(hiddenLayers[i]))
                self.weight_matrices.append(np.random.rand(hiddenLayers[-1],outputData))
                self.bias.append(np.random.rand(outputData))
        except:
            print("Error creating the weight matrices")
       

#TODO: Differentiate whether the 
    def forwardPropagation(self,data,level):

        if level>=len(self.weight_matrices):
            return data
        

        new_data=sigmoid(data @ self.weight_matrices[level]+self.bias[level])
        print(new_data)
    
        new_data_2=self.forwardPropagation(new_data,level+1)
        return new_data_2



class Neuron():
    def __init__(self):
        pass


def train_test_split(df):
    train=random.sample(range(len(df)),int(0.8*len(df)))
    test=[]
    for i in range(len(df)):
        if i not in train:
            test.append(i)
    
    traindf=df.iloc[train]
    testdf=df.iloc[test]
    return traindf,testdf

def sigmoid(x):
    return 1/(1+(math.e)**(-x) )


def sig_der(x):
    return x*(1-x)



NN=Network(4,2,5)




print(NN.forwardPropagation(np.array([0.4,0.1,0.4,0.04]),0))

train,test=train_test_split(data)

print(train)