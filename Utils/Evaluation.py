# 规定: test函数的输入是符合Daa.Dataset_Custom规范的dataloader与符合Model.Model规范的model

import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error
import time

def test(dataloader_test, model):
    # 记录测试时间
    start_time = time.time()
    dists1_pred, dists2_pred, dists1, dists2 = [], [], [], []

    model.eval()
    with torch.no_grad():
        for batch_dt in tqdm(dataloader_test):
            distances_pred1, distances_pred2 = model.test(*batch_dt)

            dists1_pred.append(distances_pred1.cpu())
            dists2_pred.append(distances_pred2.cpu())

            dists1.append(batch_dt[0].cpu())
            dists2.append(batch_dt[1].cpu())

    # 归并
    dists1_pred = torch.cat(dists1_pred).numpy()
    dists2_pred = torch.cat(dists2_pred).numpy()
    dists1 = torch.cat(dists1).numpy()
    dists2 = torch.cat(dists2).numpy()
    
    MSE1 = mean_squared_error(dists1, dists1_pred) * (-1)
    MSE2 = mean_squared_error(dists2, dists2_pred) * (-1)

    print(f'测试 MSE1:{MSE1}; MSE2:{MSE2}')

    return {
        'MSE1': MSE1,
        'MSE2': MSE2,
        'test_time': time.time()-start_time
        }
