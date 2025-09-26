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
            self.hiddenLayers=hiddenLayers
            self.data=[]
            if len(hiddenLayers)==0:
                raise "Hidden layers can not be 0"
            elif len(hiddenLayers)==1:
                self.weight_matrices=[np.random.rand(hiddenLayers[0],inputData),np.random.rand(outputData,hiddenLayers[0])]
                self.bias=[np.random.rand(hiddenLayers[0]),np.random.rand(outputData)]

            else:
                
                self.weight_matrices=[np.random.rand(hiddenLayers[0],inputData)]
                self.bias=[]
                for i in range(len(hiddenLayers) -1):
                    
                    self.weight_matrices.append(np.random.rand(hiddenLayers[i+1],hiddenLayers[i]))
                    self.bias.append(np.random.rand(hiddenLayers[i]))
                self.weight_matrices.append(np.random.rand(outputData,hiddenLayers[-1]))
                self.bias.append(np.random.rand(outputData))
                
        except:
            print("Error creating the weight matrices")
       

#TODO: Differentiate whether the 
    def forwardPropagation(self,data,level,first=1):
        if first !=1:
            self.data.append(np.array(data))
        if level>=len(self.weight_matrices):
            return data
        

        new_data=sigmoid(self.weight_matrices[level] @ data +self.bias[level])
        try:
            self.data[level+1]=np.array(new_data)
        except IndexError:
            self.data.append(np.array(new_data))
        

    
        new_data_2=self.forwardPropagation(new_data,level+1)
        
        return new_data_2

    
    def calculateError(self,x,sol):
        y=self.forwardPropagation(x,0)
        return 0.5*np.dot((sol-y),(sol-y)) 
    
    def backpropagation(self,out,sol):
        deriv=[[] for _ in self.weight_matrices] #List of the matrix derivatives,
        
 
        levels=len(self.hiddenLayers)+1
        print(sol)
        print(out)
        delt=self.delta(levels,out,0,sol)
       
     
        i=levels
     
      
        while i > 0:
           
            
            #Error checking REMOVE LATER
           
       
            #print(f"The level {i}, with the data shape,{self.data[i-1].shape} and value {self.data[i-1]}, with previous delta {delt}\n Gave an error")
            print("The value of data and the value of delt are:")
            print(self.data[i])
            print(delt)
            print("-------------------------------------------")
            deriv[i-1]=np.outer(delt , self.data[i-1] )
        
            delt=self.delta(i-1,self.data[i-2],delt)
            
            print(f"The {i-1}th delta was successfull")
            print(delt)
            i-=1
        
        return deriv
    

        


    def errorDerivative(self,output,sol,currDerivatives):
        
        delta0=sigDer(output)*(output-sol)
        #TODO VAlue is der


    def weightDerivative(self,output,sol,deltai):
        
        
        

        pass
    

    def delta(self,level,out,delta_0,sol=[]):
        if level == len(self.hiddenLayers)+1:

            print("the first delta is: ")
            
            return np.array(sigDer(out)*(out-sol))
        
        elif level>0:
       
           
         
            f=sigDer(self.data[level])
   
            return sigDer(self.data[level])*( self.weight_matrices[level].T @ delta_0)
        

        
        
        



def trainTestSplit(df):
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


def sigDer(x):
    return x*(1-x)




NN=Network(4,2,5)


changes=NN.backpropagation((NN.forwardPropagation(np.array([0.3,0.1,0.5,0.8]),0,0)),np.array([1,1]))


print(changes)





