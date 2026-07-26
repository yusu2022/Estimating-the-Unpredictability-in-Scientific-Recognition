from Utils.Path import Path_Model_Data,Path_Data
from Utils.Random_Seed import set_random
from Utils.Evaluation import test
from Utils.generate_model_name import generate_model_name
from Utils.get_model_defination_code import get_model_defination_code
from Utils.Get_Time import get_time
from Utils.Dataset import CustomDataset
from Utils.Model import *
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup,get_cosine_schedule_with_warmup
from torch import optim
from tqdm import tqdm
import os
import json
import time
import pandas as pd


def main(dic_parameters):
    dic_parameters=dic_parameters.copy()
    dic_parameters['TrainingRecords'] = []

    # 设置时间
    dic_parameters['BuildTime'] = get_time()

    # 建立模型存储路径
    model_data_file_name=generate_model_name(dic_parameters, prefix=f"{dic_parameters['ModelName']}_{dic_parameters['DataSetName']}_{dic_parameters['BuildTime']}")
    TargetPath = f'{Path_Model_Data + model_data_file_name}'
    os.makedirs(TargetPath, exist_ok=True)

    # 统一随机性
    set_random(dic_parameters['Seed'])
    
    # 数据集导入
    df_data = pd.read_parquet(f"{Path_Data}{dic_parameters['DataSetName']}.par")
    
    dataset_train = CustomDataset(df_data[df_data['Type'] == 'train'])
    dataset_val = CustomDataset(df_data[df_data['Type'] == 'val'])
    dataset_test = CustomDataset(df_data[df_data['Type'] == 'test'])
    
    dataloader_train = DataLoader(
        dataset_train,
        batch_size=dic_parameters['BatchSize'],
        shuffle=True,
        generator=torch.Generator().manual_seed(dic_parameters['Seed']), 
        drop_last=False,
        )
    dataloader_val = DataLoader(
        dataset_val,
        batch_size=dic_parameters['BatchSize']*2,
        drop_last=False,
        )
    dataloader_test = DataLoader(
        dataset_test,
        batch_size=dic_parameters['BatchSize']*2,
        drop_last=False,
        )

    # 初始化模型
    model=globals().get(dic_parameters['ModelName'])(
        **dic_parameters['ModelArgs']
        ).to(dic_parameters['ModelArgs']['Device'])
    
    total_steps = len(dataloader_train) * dic_parameters['Epoch']
    CheckStep=total_steps//dic_parameters['CheckTime']

    # 初始化优化器
    if dic_parameters['OptimizerName'] == 'AdamW':
        optimizer = optim.AdamW(
            model.parameters(), 
            **dic_parameters['OptimizerArgs']
            )
    elif dic_parameters['OptimizerName'] == 'Adam':
        optimizer = optim.Adam(
            model.parameters(), 
            **dic_parameters['OptimizerArgs']
            )

    # 初始化学习率调度器 
    if dic_parameters['SchedulerName'] is None:
        scheduler = None
    elif dic_parameters['SchedulerName'] == 'linear_schedule_with_warmup':
        warmup_steps = int(dic_parameters['SchedulerArgs']['WarmupRatio'] * total_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    elif dic_parameters['SchedulerName'] == 'cosine_schedule_with_warmup':
        warmup_steps = int(dic_parameters['SchedulerArgs']['WarmupRatio'] * total_steps)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

    # 记录此刻的模型代码
    get_model_defination_code(
        dic_global_modules=globals(), 
        model=model, 
        model_name=dic_parameters['ModelName'],
        path_=TargetPath
        )
    
    step=0
    non_improve_step=0
    score_max=-100000000000
    total_loss=0

    start_time=time.time()
    test_total_time=0

    model.train()
    for ep in range(dic_parameters['Epoch']):
        print(f'第{ep+1}步开始训练')
        for batch_dt in tqdm(dataloader_train):
            loss = model(*batch_dt)

            loss = loss/dic_parameters['CumulateStep']
            loss.backward()

            if (step+1)% dic_parameters['CumulateStep'] == 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),  # 模型参数
                    max_norm=dic_parameters['MaxGradNorm'],
                    norm_type=2         # 范数类型，默认为L2范数
                )
                optimizer.step()
                optimizer.zero_grad()

            # 更新学习率
            if dic_parameters['SchedulerName'] is not None:
                scheduler.step()

            if (step+1) % CheckStep == 0:
                print(f"过去{CheckStep}步的总损失: {total_loss}")

                res = test(dataloader_val, model)
                res['TrainingLoss'] = total_loss
                total_loss=0
                test_total_time += res['test_time']
                dic_parameters['TrainingRecords'].append(res)

                score_test = res['MSE1'] + res['MSE2']
                if score_test > score_max:
                    torch.save(
                        model.state_dict(),
                        f'{TargetPath}/model_parameters.pth'
                        )
                    score_max=score_test
                    non_improve_step=0
                else:
                    non_improve_step+=1
                    if non_improve_step >= dic_parameters['EarlyStopStep']:
                        break

                model.train()

            total_loss+=loss.item()
            step += 1
        if non_improve_step >= dic_parameters['EarlyStopStep']:
            print(f'性能已经{non_improve_step}步没有改善，在{ep+1}轮次停止')
            break
        
    dic_parameters['TrainingTime'] = time.time()-start_time-test_total_time
    dic_parameters['EndEpoch'] = ep+1

    model.load_state_dict(torch.load(f'{TargetPath}/model_parameters.pth'))
    dic_parameters['TestResult']=test(dataloader_test, model)

    torch.save(
        model.state_dict(),
        f'{TargetPath}/model_parameters.pth'
        )

    # 记录最终数据
    with open(f'{TargetPath}/dic_parameters.json', 'w', encoding="utf-8") as f:
        json.dump(dic_parameters, f, ensure_ascii=False, indent=4)

    return TargetPath + '/'

def implement(path_, df_data):
    dic_parameters=json.load(open(path_+'dic_parameters.json', 'r'))

    # 统一随机性
    set_random(dic_parameters['Seed'])
    
    dataset_ = CustomDataset(df_data)
    
    dataloader_ = DataLoader(
        dataset_,
        batch_size=dic_parameters['BatchSize']*2,
        drop_last=False,
        )

    # 初始化模型
    model=globals().get(dic_parameters['ModelName'])(
        **dic_parameters['ModelArgs']
        ).to(dic_parameters['ModelArgs']['Device'])
    
    model.load_state_dict(torch.load(path_+'model_parameters.pth'))
    model.eval()

    lst1 = []
    lst2 = []
    with torch.no_grad():
        for batch_dt in tqdm(dataloader_):
            distances_pred1, distances_pred2 = model.test(*batch_dt)
            lst1.extend(distances_pred1.cpu().tolist())
            lst2.extend(distances_pred2.cpu().tolist())
    df_data['distance1_pred'] = lst1
    df_data['distance2_pred'] = lst2

    return df_data

            