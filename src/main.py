import pandas as pd 
import numpy as np 
import math 
import matplotlib.pyplot as plt 
import random

random.seed(987)
np.random.seed(987)

data=pd.read_csv("data/cleaned_iris.csv")


class Network():
    def __init__(self,alpha,inputData:int,outputData:int,*hiddenLayers:int):
        """
        Gather the information about the structure of the neural network depending on :
            -Size of the input
            -Size of the Output
            -Size of the hidden layers

        It creates the Weight matrices and the biases.

        """
        
        try:
            self.alpha=alpha
            self.hiddenLayers=hiddenLayers
            self.data=[[] for _ in range(len(hiddenLayers)+2)]
            if len(hiddenLayers)==0 or outputData==0 or inputData==0:
                raise ValueError("Layers can not have 0 neurons")
            elif len(hiddenLayers)==1:
                self.weight_matrices=[np.random.rand(hiddenLayers[0],inputData),np.random.rand(outputData,hiddenLayers[0])]
                self.bias=[np.random.rand(hiddenLayers[0]),np.random.rand(outputData)]

            else:
                
                self.weight_matrices=[np.random.rand(hiddenLayers[0],inputData)]
                self.bias=[np.random.rand(self.hiddenLayers[0])]
                for i in range(len(hiddenLayers)-1):
                    
                    self.weight_matrices.append(np.random.rand(hiddenLayers[i+1],hiddenLayers[i]))
                    self.bias.append(np.random.rand(hiddenLayers[i+1]))
                self.weight_matrices.append(np.random.rand(outputData,hiddenLayers[-1]))
                self.bias.append(np.random.rand(outputData))
                
        except:
            raise ValueError("Can not initialize the Network")

        

#TODO: Differentiate whether the 
    def forwardPropagation(self,data,level=0,first=1):
        try:
            if level == len(self.hiddenLayers)+1:
                
                return data
        except :
            print(f"This is the error level \n\n\n\n")
            print(level)
        
        if first ==1:
            self.data[0]=np.array(data)
       
        

        new_data=sigmoid(self.weight_matrices[level] @ data +self.bias[level])
        try:
            self.data[level+1]=np.array(new_data)
        except IndexError:
            self.data.append(np.array(new_data))

        

    
        new_data_2=self.forwardPropagation(new_data,level+1,0)
        
        return new_data_2

    

    def calculateError(self,x,sol):
        y=self.predict(x)
        return 0.5*np.dot((sol-y),(sol-y)) 
    
    def calculateFloat(self,x,sol):
        y=self.forwardPropagation(x)
        return 0.5*np.dot((sol-y),(sol-y)) 

    def backpropagation(self,out,sol):
        deriv_weights=[[] for _ in self.weight_matrices] #List of the matrix deriv_weightsatives,
        
        deriv_bias=[[] for _ in self.bias] 

        levels=len(self.hiddenLayers)+1

        delt=self.delta(levels,out,0,sol)
        #print(deriv_bias)
  
        #print(deriv_bias)
     
        i=levels
     
      
        while i > 0:
           
            
            #Error checking REMOVE LATER
           
       
            ##print(f"The level {i}, with the data shape,{self.data[i-1].shape} and value {self.data[i-1]}, with previous delta {delt}\n Gave an error")
            
           
            
            
            deriv_weights[i-1]=np.array(np.outer(delt , self.data[i-1] ))
           
            deriv_bias[i-1]=delt
            delt=self.delta(i-1,self.data[i-2],delt)
            #print(i-1)
            
   
            i-=1

        return deriv_weights,deriv_bias
    

        

    def delta(self,level,out,delta_0,sol=[]):
        if level == len(self.hiddenLayers)+1:

            #print("the first delta is: ")
            
            return np.array(sigDer(out)*(out-sol)) # Since this is the gradient, we want to move in the direction of greatest descent, -\grad{f}
        
        
        elif level>0:
       
           
         
            f=sigDer(self.data[level])
   
            return sigDer(self.data[level])*( self.weight_matrices[level].T @ delta_0)
        

    
    def iterate(self,data,sol):
        indices = np.random.permutation(len(data))
        for i in indices:
            #print("The row ", i)
            #print(data[i,:])
            changes=self.backpropagation(self.forwardPropagation(data[i]),sol[i])
            
            #print(f"CHANGES \n\n\n\n\n\n\n\n")

            #print(changes)

            #print(f"------------------------------------\n\n\n\n\n")
            for i in range(len(self.hiddenLayers)+1):


                self.weight_matrices[i]-= self.alpha*changes[0][i]
                self.bias[i]-= self.alpha*changes[1][i]
            


    def train(self,data,sol):
        records=[]
        tim=[]
        for epoch in range(1,2500):
            
            if epoch%80==0:
                
                tim.append(epoch)
                er = np.mean([self.calculateError(data[i], sol[i]) for i in range(len(data))])
                if epoch>1800 and er <0.05:
                    return records

                
                
                records.append(er)
       
            self.iterate(data,sol)
          
            


        return records


    def predict(self,x):
        sol1=self.forwardPropagation(x)
        sol2=[]
        for i in sol1:
            sol2.append(round(i))

        return sol2
        

    def test(self,data,sol):
        records=[]
        true_positives=np.array([0,0,0])
        test_positive=np.array([0,0,0])
        confusion_matrix=np.zeros((3,4)) 
        mapp={'00':0,'01':1,'10':2,'11':3}
        y_prediction=[]
        identity=0
        for i in range(len(data)):
            y=self.predict(data[i])
            y_prediction.append("".join(str(x) for x in y))
        
        for pred,tru in zip(y_prediction,sol):
            j=mapp[pred]
            i=mapp["".join(str(x) for x in tru )]
            confusion_matrix[i,j]+=1
        


            

        return confusion_matrix
    @staticmethod
    def test2(train_data, train_sol, test_data, test_sol):
        fig, ax = plt.subplots(2, 5, figsize=(20, 8))  # fix order and add figure size
        records = []
        tests = []

        for i in range(5):  # indices 0 to 4
            records.append([])
            tests.append([])
            alpha = (i+1)/50.0
            NN = Network(alpha, 4, 2, 5)
            record = NN.train(train_data, train_sol)
            records[i] = record  
            for j in range(len(test_data)):
                tests[i].append(NN.calculateFloat(test_data[j], test_sol[j]))

        for ind, k in enumerate(records):
            x = list(range(len(k)))
            x2 = list(range(len(tests[ind])))
            ax[0, ind].plot(x, k)
            ax[0, ind].set_title(f'Train {ind+1} with {alpha}')
            ax[1, ind].plot(x2, tests[ind])
            ax[1, ind].set_title(f'Test {ind+1}')

        plt.tight_layout()
        plt.show()



        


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
    return 1/(1+(np.exp(-(x-0.5))) )


def sigDer(x):
    
    return x*(1-x)

def create_train_test(data):
    train,test=trainTestSplit(data)
    train_data=train[["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm"]]
    train_sol=train[["S1","S2"]]
    train_data=train_data.to_numpy()
    train_sol=train_sol.to_numpy()
    test_data=test[["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm"]].to_numpy()

    test_sol=test[["S1","S2"]].to_numpy()
    return (train_data,train_sol,test_data,test_sol)


train_data,train_sol,test_data,test_sol=create_train_test(data)

if __name__=="__main__":
    NN=Network(0.05,4,2,5)
    #print(NN.weight_matrices)
    #Network.test2(train_data,train_sol,test_data,test_sol)
    NN.train(train_data,train_sol)
    print(NN.weight_matrices)
    print(NN.bias)
    #plt.show()
    


  