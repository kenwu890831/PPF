"""
Dataset loading functions used during model training.

@Author yuhui.yang
"""

import numpy as np
import pandas as pd
import glob

#原本隨便擺的
# dist_index = {'淡水區': 0, '北投區': 1, '士林區': 2, '內湖區': 3, '汐止區': 4, '南港區': 5, '信義區': 6, '松山區': 7, '大安區': 8, '文山區': 9, '中正區': 10,
#     '中山區': 11, '大同區': 12, '萬華區': 13, '永和區': 14, '中和區': 15, '新店區': 16, '土城區': 17, '樹林區': 18, '板橋區': 19, '新莊區': 20, '三重區': 21, '蘆洲區': 22,'泰山區': 23,'三峽區': 24}

# n_dist_index = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7,  8: 8,  9: 9, 10: 10,
#    11: 11, 12: 12, 13: 13, 14: 14, 15: 15,  16: 16, 17: 17, 18: 18, 19: 19, 20: 20, 21: 21, 22: 22,23: 23,24: 24}

#實驗行政區擺放位置
# 按地理
# n_dist_index = { 0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 22, 6: 21, 7: 12, 8: 11, 9: 7, 10: 13,
#     11: 10, 12: 8, 13: 6, 14: 5, 15: 23, 16: 20, 17: 19, 18: 14, 19: 9, 20: 18, 21: 24, 22: 17,23: 15,24: 16}
# 隨便
# np.random.seed(7)#43 66 7
# randomList = np.arange(25)
# np.random.shuffle(randomList) #index
# n_dist_index = { 0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 22, 6: 21, 7: 12, 8: 11, 9: 7, 10: 13,
#     11: 10, 12: 8, 13: 6, 14: 5, 15: 23, 16: 20, 17: 19, 18: 14, 19: 9, 20: 18, 21: 24, 22: 17,23: 15,24: 16}
# n_dist_index = dict(zip(n_dist_index.keys(),randomList))
# print(n_dist_index)



def dataset(week):
    """
    Dataset loader for HA (Historical Average) model.
    The origin-destination matrix size requirement is 25*25.

    Args:
        week (str): "weekday" or "weekend"
    """
    all_A = []
    for file in glob.glob("C://Users//DBLab605//Downloads//2023楊育惠//2023楊育惠//TestData//"+week+"//A_X//*.csv"):
        if file[-14:-10] in ['2019','2020','2021','2022']:
            df = pd.read_csv(file, encoding="big5")
            arr = np.zeros((25, 25,5), dtype="float32")
            for index in range(len(df)):
                arr[int(df.loc[index][0])][int(df.loc[index][1])][0] = df.loc[index][2]
                arr[int(df.loc[index][0])][int(df.loc[index][1])][1] = df.loc[index][3]
                arr[int(df.loc[index][0])][int(df.loc[index][1])][2] = df.loc[index][4]
                arr[int(df.loc[index][0])][int(df.loc[index][1])][3] = df.loc[index][5]
                arr[int(df.loc[index][0])][int(df.loc[index][1])][4] = df.loc[index][6]
            all_A.append(arr)

    A_X = tuple(all_A)
    print(len(A_X))

    arr_node_X = np.zeros((len(all_A), 25, 9), dtype="float32")
    d = 0
    for file in glob.glob("C://Users//DBLab605//Downloads//2023楊育惠//2023楊育惠//TestData//"+week+"//node_X//*.csv"):
        if file[-14:-10] in ['2019','2020','2021','2022']:
            node_df = pd.read_csv(file, encoding="big5")
            for index in range(len(node_df)):
                arr_node_X[d][int(node_df.loc[index][0])][0] = node_df.loc[index][1]
                arr_node_X[d][int(node_df.loc[index][0])][1] = node_df.loc[index][2]
                arr_node_X[d][int(node_df.loc[index][0])][2] = node_df.loc[index][3]
                arr_node_X[d][int(node_df.loc[index][0])][3] = node_df.loc[index][4]
                arr_node_X[d][int(node_df.loc[index][0])][4] = node_df.loc[index][5]
                arr_node_X[d][int(node_df.loc[index][0])][5] = node_df.loc[index][6]
                arr_node_X[d][int(node_df.loc[index][0])][6] = node_df.loc[index][7]
                arr_node_X[d][int(node_df.loc[index][0])][7] = node_df.loc[index][8]
                arr_node_X[d][int(node_df.loc[index][0])][8] = node_df.loc[index][9]
                
            d += 1
    print(arr_node_X, arr_node_X.shape)

    all_Y = []
    for file in glob.glob("C://Users//DBLab605//Downloads//2023楊育惠//2023楊育惠//TestData//"+week+"//Y//*.csv"):
        if file[-14:-10] in ['2019','2020','2021','2022']:
            Ydf = pd.read_csv(file, encoding="big5")
            arr_Y = np.zeros((25, 25), dtype="float32")
            for index in range(len(Ydf)):
                arr_Y[int(Ydf.loc[index][0])][int(Ydf.loc[index][1])] = Ydf.loc[index][2]
               
            all_Y.append(arr_Y)

    Y = tuple(all_Y)
    print(len(Y))
    return A_X, arr_node_X, Y


def dataset_a(week):
    """
    Dataset loader for models other than HA.
    The origin-destination matrix is reshaped to (5, 5, 25).

    Args:
        week (str): "weekday" or "weekend"
    """
    all_A = []
    for file in glob.glob("C://Users//DBLab605//Downloads//2023楊育惠//2023楊育惠//TestData//"+week+"//A_X//*.csv"):
        if file[-14:-10] in ['2019','2020','2021','2022'] :
            df = pd.read_csv(file, encoding="big5")
            arr = np.zeros((25, 25,5), dtype="float32")
            n_arr = np.zeros((25,25 ,5), dtype="float32")
            n_arr_r= np.zeros((5,5,25 ,5), dtype="float32")
            for index in range(len(df)):
                arr[int(df.loc[index][0])][int(df.loc[index][1])][0] = df.loc[index][2]
                arr[int(df.loc[index][0])][int(df.loc[index][1])][1] = df.loc[index][3]
                arr[int(df.loc[index][0])][int(df.loc[index][1])][2] = df.loc[index][4]
                arr[int(df.loc[index][0])][int(df.loc[index][1])][3] = df.loc[index][5]
                arr[int(df.loc[index][0])][int(df.loc[index][1])][4] = df.loc[index][6]
            for index in range(5):
                n_arr[:,:,index] = arr[:,:,index]
                n_arr_temp = (n_arr[:,:,index]).flatten()
                n_arr_temp = np.reshape(n_arr_temp,(5,5,25))
                n_arr_r[:,:,:,index] = n_arr_temp
            all_A.append(n_arr_r)

    A_X = tuple(all_A)
    print(len(A_X))

    arr_node_X = np.zeros((len(all_A), 25, 9), dtype="float32")
    d = 0
    for file in glob.glob("C://Users//DBLab605//Downloads//2023楊育惠//2023楊育惠//TestData//"+week+"//node_X//*.csv"):
        if file[-14:-10] in ['2019','2020','2021','2022']:
            node_df = pd.read_csv(file, encoding="big5")
            for index in range(len(node_df)):
                arr_node_X[d][int(node_df.loc[index][0])][0] = node_df.loc[index][1]
                arr_node_X[d][int(node_df.loc[index][0])][1] = node_df.loc[index][2]
                arr_node_X[d][int(node_df.loc[index][0])][2] = node_df.loc[index][3]
                arr_node_X[d][int(node_df.loc[index][0])][3] = node_df.loc[index][4]
                arr_node_X[d][int(node_df.loc[index][0])][4] = node_df.loc[index][5]
                arr_node_X[d][int(node_df.loc[index][0])][5] = node_df.loc[index][6]
                arr_node_X[d][int(node_df.loc[index][0])][6] = node_df.loc[index][7]
                arr_node_X[d][int(node_df.loc[index][0])][7] = node_df.loc[index][8]
                arr_node_X[d][int(node_df.loc[index][0])][8] = node_df.loc[index][9]
            d += 1
    print(arr_node_X, arr_node_X.shape)

    all_Y = []
    for file in glob.glob("C://Users//DBLab605//Downloads//2023楊育惠//2023楊育惠//TestData//"+week+"//Y//*.csv"):
        if file[-14:-10] in ['2019','2020','2021','2022']:
            Ydf = pd.read_csv(file, encoding="big5")
            arr_Y = np.zeros((25, 25), dtype="float32")
            for index in range(len(Ydf)):
                arr_Y[int(Ydf.loc[index][0])][int(Ydf.loc[index][1])] = Ydf.loc[index][2]
        
            all_Y.append(arr_Y)

    Y = tuple(all_Y)
    print(len(Y))
    return A_X, arr_node_X, Y


#dataset_GNN('weekday')
