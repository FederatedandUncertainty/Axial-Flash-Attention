import numpy as np
import pandas as pd
import os
from numpy import matlib
from AFOA import AFOA
from FHGT_LA import FHGT_LA
from Global_Vars import Global_vars
from Model_ASAP_RPT1_OSS_AFAPL import Model_ASAP_RPT1_OSS_AFAPL
from Model_Deep_CFL import Model_Deep_CFL
from Model_DenseNet121 import Model_DenseNet121
from Model_XG_FedAIT import Model_XG_FedAIT
from POA import POA
from Plot_Results import *
from Proposed import Proposed
from TDO import TDO
from WOA import WOA
from objfun import  objfun
No_Of_Dataset = 3

def convert_to_numeric(df, columns):
    for col in columns:
        unique_values = df[col].unique()
        value_map = {val: idx for idx, val in enumerate(unique_values)}
        df[col] = df[col].map(value_map)
    return df


# Read Dataset 1
an = 0
if an == 1:
    Datas = []
    Targets = []
    path = './Dataset/Dataset_1/archive/'
    dir = os.listdir(path)
    for i in range(len(dir)):
        if dir[i] == 'X_train_2025.csv':
            path1 = path + dir[i]
            df = pd.read_csv(path1)
            df = df.fillna(0)
        else:
            path2 = path + dir[i]
            tar = pd.read_csv(path2)
            tar = tar.fillna(0)
    Datas = np.asarray(df).astype(int)
    Targets = np.asarray(tar).astype(int)
    np.save('Datas_1.npy', Datas)
    np.save('Targets_1.npy', Targets)

# Read Dataset 2
an = 0
if an == 1:
    path = './Dataset/Dataset_2/archive/ARDS_Dataset.csv'
    df = pd.read_csv(path)
    df = df.fillna(0)
    Tar = df['Mortality']
    df = df.drop('Mortality', axis=1)
    Datas = np.asarray(df).astype(int)
    Targets = np.asarray(Tar).astype(int).reshape(-1, 1)
    np.save('Datas_2.npy', Datas)
    np.save('Targets_2.npy', Targets)

# Read Dataset 3
an = 0
if an == 1:
    path =  './Dataset/Dataset_3/archive/hospital data analysis.csv'
    df = pd.read_csv(path)
    columns_to_convert = ['Gender', 'Condition', 'Procedure', 'Readmission', 'Outcome']
    df = convert_to_numeric(df, columns_to_convert)
    df = df.fillna(0)
    Tar = df['Readmission']
    df = df.drop('Readmission', axis=1)
    Datas = np.asarray(df).astype(int)
    Targets = np.asarray(Tar).astype(int).reshape(-1, 1)
    np.save('Datas_3.npy', Datas)
    np.save('Targets_3.npy', Targets)

# Data Harmonization
an = 0
if an == 1:
    for n in range(No_Of_Dataset):
        Data = np.load('Datas_' + str(n + 1) + '.npy', allow_pickle=True) # Load Datas
        Harmonized_Data = FHGT_LA(Data)
        np.load('Harmonized_data_' + str(n + 1) + '.npy', Harmonized_Data) # Save Harmonized data

# Optimization for  Classification
an = 0
if an == 1:
    Bestsol=[]
    Fitness=[]
    for n in range(No_Of_Dataset):
        Data = np.load('Harmonized_data_' + str(n + 1) + '.npy', allow_pickle=True) # Load Harmonized data
        Target = np.load('Targets_' + str(n + 1) + '.npy', allow_pickle=True) # Load Targets
        Global_vars.Data = Data
        Global_vars.Target = Target
        Npop = 10
        Ch_len = 3  # Hidden Neuron Count, Learning Rate,  Steps per epoch in SAP-RPT-1-OSS
        xmin = matlib.repmat([5, 0.0001 , 100], Npop, 1)
        xmax = matlib.repmat([255, 0.001, 500], Npop, 1)
        fname = objfun
        initsol = np.zeros(xmax.shape)
        for p1 in range(Npop):
            for p2 in range(xmax.shape[1]):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])

        Max_iter = 50

        print("TDO...")
        [bestfit1, fitness1, bestsol1, time1] = TDO(initsol, fname, xmin, xmax, Max_iter)  # Tasmanian Devil Optimization (TDO)

        print("AFOA...")
        [bestfit2, fitness2, bestsol2, time2] = AFOA(initsol, fname, xmin, xmax, Max_iter) # African Bison Optimization Algorithm (AFOA)
        #
        print("WOA...")
        [bestfit3, fitness3, bestsol3, time3] = WOA(initsol, fname, xmin, xmax, Max_iter) # Wombat Optimization Algorithm (WOA)

        print("POA...")
        [bestfit4, fitness4, bestsol4, time4] = POA(initsol, fname, xmin, xmax, Max_iter) # Pelican Optimization Algorithm (POA)

        print("PROPOSED...")
        [bestfit5, fitness5, bestsol5, time5] = Proposed(initsol, fname, xmin, xmax, Max_iter) # Enhanced Pelican Optimization Algorithm (EPOA)

        bests = [bestsol1, bestsol2, bestsol3, bestsol4, bestsol5]
        Bestsol.append(bests)

        fitness = [fitness1.squeeze(), fitness2.squeeze(), fitness3.squeeze(), fitness4.squeeze(), fitness5.squeeze()]
        Fitness.append(fitness)

        np.save('Fitness.npy', np.asarray(fitness)) # Save Fitness
        np.save('BestSol.npy', Bestsol) # Save Best Sol

# Classification
an = 0
if an == 1:
    Evall_All = []
    for n in range(No_Of_Dataset):
        Data = np.load('Harmonized_data_' + str(n + 1) + '.npy', allow_pickle=True) # Load Harmonized data
        Target = np.load('Targets_' + str(n + 1) + '.npy', allow_pickle=True) # Load Targets
        BestSol = np.load('BestSol.npy', allow_pickle=True) # Load Bestsol
        EVAL = []
        k_fold = 5
        Per = 1 / k_fold
        Perc = round(Data.shape[0] * Per)
        for i in range(k_fold):
            Test_Data = Data[i * Perc: ((i + 1) * Perc), :]
            Test_Target = Target[i * Perc: ((i + 1) * Perc), :]
            test_index = np.arange(i * Perc, ((i + 1) * Perc))
            total_index = np.arange(Data.shape[0])
            train_index = np.setdiff1d(total_index, test_index)
            Train_Data = Data[train_index, :]
            Train_Target = Target[train_index, :]
            Eval = np.zeros((10, 27))
            for j in range(len(BestSol)):
                sol = BestSol[i, :]
                Eval[j, :], pred = Model_ASAP_RPT1_OSS_AFAPL(Train_Data, Train_Target, Test_Data, Test_Target,
                                                       sol=None)  # MASAP-RPT-1-OSS-AFAPL (With Optimisation)
            Eval[5, :], pred1 = Model_Deep_CFL(Train_Data, Train_Target, Test_Data, Test_Target)  # Deep-CFL
            Eval[6, :], pred2 = Model_XG_FedAIT(Train_Data, Train_Target, Test_Data, Test_Target)  # XG-FedAIT
            Eval[7, :], pred3 = Model_DenseNet121(Train_Data, Train_Target, Test_Data, Test_Target)  # DenseNet121
            Eval[8, :], pred4 = Model_ASAP_RPT1_OSS_AFAPL(Train_Data, Train_Target, Test_Data,
                                                        Test_Target)  # ASAP-RPT-1-OSS-AFAPL (Without Optimisation)
            Eval[9, :] = Eval[4, :]
            EVAL.append(Eval)
        Evall_All.append(EVAL)
        np.save('Eval_ALL_Fold.npy', np.asarray(Evall_All))  # Save  Eval all Fold

Plot_Conv()
Plot_Confusion()
ROC_curve()
plot_Fold()
Plot_EP_Tables()
Plot_Fold_Mean_Std()
Plot_Fitness()
Plot_Computational_Space()