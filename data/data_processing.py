import pandas as pd 
import numpy as np 
import random

random.seed=999
irisDb=pd.read_csv("data/Iris.csv",sep=";")
def normalizeColumn(column):
    min_col=column.min()
    max_col=column.max()
    new_col=column.apply(lambda x: (x-min_col)/(max_col-min_col))
    return new_col


def turnFloat(column):
    return column.str.replace(',','.').astype(float)


    
#Id;SepalLengthCm;x1;SepalWidthCm;x2;PetalLengthCm;x3;PetalWidthCm;x4;Species;s1;s2
irisDb["SepalLengthCm"]=normalizeColumn(irisDb["SepalLengthCm"].str.replace(',','.').astype(float)) # Turn the 8,9 format to 8.9 format and into a float
irisDb["SepalWidthCm"]=normalizeColumn(turnFloat(irisDb["SepalWidthCm"]))
irisDb["PetalLengthCm"]=normalizeColumn(turnFloat(irisDb["PetalLengthCm"]))
irisDb["PetalWidthCm"]=normalizeColumn(turnFloat(irisDb["PetalWidthCm"]))


# Encoding the Species into the output variables S1 and S2
irisDb["S1"]=irisDb["Species"].apply(lambda x: int(x.split("-")[1]=='versicolor'))
irisDb["S2"]=irisDb["Species"].apply(lambda x: int(x.split("-")[1]=='virginica'))


cleanedIris=irisDb[["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm","Species","S1","S2"]]

cleanedIris.to_csv("data/cleaned_iris.csv")
