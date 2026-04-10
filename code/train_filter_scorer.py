import argparse
import logging
import torch
import os 
import numpy as np  
from pytorch_lightning import Trainer
from scorer import LightningModule   # scorer的训练
from scorer import DataModule       # scorer的数据加载
from scorer import CustomWriter     #写入和保存metric
from lightning.pytorch.cli import LightningCLI
logger = logging.getLogger(__name__)
os.environ['TOKENIZERS_PARALLELISM'] = 'false' 


### training pseudo label scorer
def train_scorer(args):
    ## 打印日志信息
    start_info = "#" * 20 + f" Conduct Scorer Training " + "#" * 20
    logger.info(start_info)

    ## 1、实例化LIghtningModule
    model_save_path = os.path.join(args.seed_dir, "scorer")
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path)
    raw_data_path = "../scorer_train/raw_data/"   ##原始的训练集 
    preference_data_dir = "../scorer_train/comp_data"   ##标注的对比数据集
    dataset_name = args.target_domain[0]       ##打分器训练集的名称就是目标域的名字 
    model = LightningModule(
        learning_rate=3e-4,      ##学习率 
        adam_epsilon=1e-6,
        weight_decay=0.01,
        warmup_steps=100,
        seed=42,
        dataset=dataset_name,
        output_dir=model_save_path,     ##用于保存打分器模型
        quad_subname='quad',
        subname='scorer',
        model_name_or_path="../model/t5-base",
        objective='list',
        alpha=1.0,
        beta=1.0,
        setting='01234+',
        k=2500,
        init_tag='english'
    )

    ## 2、实例化DataModule
    datamodule = DataModule(
        model_name_or_path=model.model_name_or_path,
        max_seq_length=100,
        train_batch_size=4,
        eval_batch_size=32,
        seed=42,
        data_dir=raw_data_path,
        dataset=model.dataset,       ##数据集的名称
        preference_data_dir=preference_data_dir,
        setting=model.setting,
        k=model.k,
        use_ai_preference=True,
        mode='train_test'
    )

    # 实例化 Trainer
    trainer = Trainer(max_epochs=args.score_train_epochs, accelerator="gpu", devices=1 if torch.cuda.is_available() else 0)
    # print("type:", isinstance(model, LightningModule))  # 应返回 True 
    # 开始训练
    trainer.fit(model, datamodule)



## 打分器的预测
def precit_scorer(args,filter_path,task_output): 
    ## 打印日志信息
    start_info = "#" * 20 + f" Conduct Scorer Predicting " + "#" * 20
    logger.info(start_info)
    logger.info(f"{filter_path} is filtering...")  

    ## 设置保存路径，保存结果
    save_filter_path = os.path.join(args.seed_dir, "filter")
    dataset_name = args.target_domain[0]     ##打分器训练集的名称就是目标域的名字, 和预测阶段是共用的 
    if not os.path.exists(save_filter_path):
        os.makedirs(save_filter_path)
    scorer_dict_path = os.path.join(args.seed_dir, f"scorer/model/dataset={dataset_name},b=scorer,seed=42")
    model = LightningModule(
        model_name_or_path=scorer_dict_path,   ##预测阶段应该使用训练好的scorer 
        output_dir=save_filter_path,
        dataset="",
        subname="scorer",
        seed=42,
        init_tag='english'
    )

    datamodule = DataModule(
        model_name_or_path=model.model_name_or_path,
        max_seq_length=100,
        eval_batch_size=80,
        seed=42,
        data_dir=filter_path,     ##待过滤的文件
        dataset="",
        mode='filter',  # 确保这是正确的模式
        preference_data_dir=""
    )
    print(os.path.exists(datamodule.data_dir))

    # 获取预测数据加载器
    datamodule.setup(stage='filter')
    predict_dataloader = datamodule.predict_dataloader()

    # 实例化 Trainer
    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1 if torch.cuda.is_available() else 0,
        precision="bf16-mixed"              #确保这是正确的精度设置
    )

    # 执行预测 
    predictions = trainer.predict(model, predict_dataloader)  
    scores = []
    sentences = []
    quad_seqs = []
    for batch in predictions:
        scores.extend(batch['scores'].tolist())
        for example in batch['examples']:
            sentences.append(example['sentence'])
            quad_seqs.append(example['quad_seq'])

    scores = np.array(scores)
    max_score = np.max(scores, axis=1)
    nums = int(scores.shape[0] * 0.5)
    # print(max_score)
    # print(list(zip(max_score, sentences, quad_seqs))) 
    # print(scores.shape)
    filter = sorted(list(zip(max_score, sentences, quad_seqs)), key=lambda e: e[0], reverse=True)[:nums]
    inputs = [i[1] for i in filter] 
    outputs = [i[2] for i in filter]
    ## 将过滤后的结果进行保存
    with open(os.path.join(save_filter_path, f"{task_output}_filter.txt"), "w",encoding='utf-8') as f:
        for input_,output in zip(inputs,outputs):     ##保存测试集的预测结果
            f.write(f"{input_} ===> {output}\n")
    logger.info(f"{filter_path} is filtered and saved to {task_output}_filter.txt...")  
    return inputs,outputs  




