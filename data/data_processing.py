import pandas as pd 
import numpy as np 
import random

random.seed=999
irisDb=pd.read_csv("data/Iris.csv",sep=";")
def normalize_column(column):
    min_col=column.min()
    max_col=column.max()
    new_col=column.apply(lambda x: (x-min_col)/(max_col-min_col))
    return new_col


def turn_float(column):
    return column.str.replace(',','.').astype(float)


    
#Id;SepalLengthCm;x1;SepalWidthCm;x2;PetalLengthCm;x3;PetalWidthCm;x4;Species;s1;s2
irisDb["SepalLengthCm"]=normalize_column(irisDb["SepalLengthCm"].str.replace(',','.').astype(float)) # Turn the 8,9 format to 8.9 format and into a float
irisDb["SepalWidthCm"]=normalize_column(turn_float(irisDb["SepalWidthCm"]))
irisDb["PetalLengthCm"]=normalize_column(turn_float(irisDb["PetalLengthCm"]))
irisDb["PetalWidthCm"]=normalize_column(turn_float(irisDb["PetalWidthCm"]))


# Encoding the Species into the output variables S1 and S2
irisDb["S1"]=irisDb["Species"].apply(lambda x: int(x.split("-")[1]=='versicolor'))
irisDb["S2"]=irisDb["Species"].apply(lambda x: int(x.split("-")[1]=='virginica'))


cleanedIris=irisDb[["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm","Species","S1","S2"]]

cleanedIris.to_csv("data/cleaned_iris.csv")
