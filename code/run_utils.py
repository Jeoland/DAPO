import logging
import re
import os
import random
import json

import torch
from torch.utils.data import DataLoader,Dataset
import torch.nn.functional as F
from tqdm import tqdm, trange
from transformers import (AutoModelForSeq2SeqLM,
                          AutoTokenizer, get_linear_schedule_with_warmup)
from torch.optim import AdamW

from constants import *
from pytorch_lightning import Trainer
from data_utils import (ABSADataset, filter_none, filter_invalid,
                        get_dataset, get_inputs, normalize_augment,get_dataset2,get_dataset_depression)
from model_utils import (prepare_constrained_tokens, prepare_tag_tokens,RewardModel)
from scorer import LightningModule, DataModule, CustomWriter,cli_main
from train_filter_scorer import train_scorer,precit_scorer
from lightning.pytorch.cli import LightningCLI
# from .augmentation.paraphrasing import load_data 
# from llm_aug import ABSADataset2  
logger = logging.getLogger(__name__) 
logger.setLevel(logging.INFO)

def get_confidence(input_ids,scores,model):
    # input_ids = generated_outputs
    attention_mask = get_mask(input_ids,model)[:, 1:]  # 1: to remove decoder_start_id

    ## 以概率值作为置信度的值
    probs = torch.stack(scores, dim=1)
    probs = F.log_softmax(probs, dim=-1)
    confidence = probs.max(dim=-1)[0]  ### 将每一个token的概率值取最大的作为最终的概率值

    confidence[~attention_mask.bool()] = 0
    min_confidence = confidence.min(dim=-1)[0].exp().detach().cpu().numpy()

    avg_confidence = confidence.sum(dim=-1) / attention_mask.sum(dim=-1)
    avg_confidence = avg_confidence.exp().detach().cpu().numpy()

    return min_confidence, avg_confidence

def get_mask(input_ids,model):
    eos_token_id = model.config.eos_token_id
    pad_token_id = model.config.pad_token_id

    eos_flag = (input_ids == eos_token_id)
    eos_flag = torch.cat([eos_flag[:, :1], eos_flag[:, :-1]], dim=1)
    attention_mask = torch.cumsum(eos_flag, dim=1)
    attention_mask = (attention_mask == 0).bool()

    return attention_mask.long()

class Prefix_fn_cls():
    def __init__(self, tokenizer, special_tokens, input_enc_idxs):
        self.tokenizer=tokenizer
        self.input_enc_idxs = input_enc_idxs
        self.special_ids = [element for l in self.tokenizer(special_tokens, add_special_tokens=False)['input_ids'] for element in l]
        self.special_ids = list(set(self.special_ids))

    def get(self, batch_id, previous_tokens):
        # get input
        inputs = list(set(self.input_enc_idxs[batch_id].tolist()))+self.special_ids
        return inputs


###模型的训练过程,包括提取模型、生成模型、和最终的评估任务 
def train(args, tokenizer, model, train_dataset, task, epochs, lr, bs, acc_step=None, save_ckpt=False, save_last=False,cross_domain=None):
    start_info = "#"*20+f" Conduct {task} Training "+"#"*20
    logger.info("#"*len(start_info))
    logger.info(start_info)
    logger.info("#"*len(start_info))

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        { "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay, },
        { "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0, },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=lr, eps=args.adam_epsilon)

    if acc_step is None:
        acc_step = args.gradient_accumulation_steps   ##2

    ## 将数据集封装成迭代器，使其能够以batch的形式进行训练
    train_dataloader = DataLoader(train_dataset, batch_size=bs, drop_last=True, shuffle=True, num_workers=4)
    t_total = (
        (len(train_dataloader.dataset) // (bs * max(1, len(args.n_gpu))))
        // acc_step
        * float(epochs)
    )
    ## 调度器
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=t_total)
    train_iterator = trange(int(epochs), dynamic_ncols=True, desc="Epoch")

    # visualize input
    ## Training examples out of 3045:
    logger.info(f"Training examples out of {len(train_dataset)}:")
    for i in range(3):
        logger.info('Input : {}'.format(tokenizer.decode(train_dataset[i]['source_ids'], skip_special_tokens=True)))
        logger.info('Output: {}'.format(tokenizer.decode(train_dataset[i]['target_ids'], skip_special_tokens=True)))

    ## Model emb weights of <pad> tensor([-0.7539,  0.5977, -2.4375,  5.5625,  0.1777], device='cuda:0',
    ## grad_fn=<SliceBackward0>)
    logger.info(f"Model emb weights of <pad> {model.shared.weight[0][:5]}")
    # 开始训练
    for n_epoch, _ in enumerate(train_iterator):
        epoch_train_loss = 0.0
        epoch_iterator = tqdm(train_dataloader, dynamic_ncols=True, desc="Iteration",disable=True) 
        for step, batch in enumerate(epoch_iterator):
            model.train()

            lm_labels = batch["target_ids"]
            lm_labels[lm_labels[:, :] == tokenizer.pad_token_id] = -100

            ### 模型的前向传播的计算
            outputs = model(
                batch["source_ids"].to(args.device),
                attention_mask=batch["source_mask"].to(args.device),
                labels=lm_labels.to(args.device),
                decoder_attention_mask=batch['target_mask'].to(args.device),
                decoder_input_ids=None,
            )

            loss = outputs[0]
            loss.backward()
            epoch_train_loss += loss.item()      ### 把每一批batch的损失相加

            if (step+1) % acc_step == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                model.zero_grad()  ##梯度归零
        ## save_last_k 3  在训练和评估过程中，保存最后三次模型用于最后的评估比较
        ### sace_ckpt表示是否保存检查点
        if save_ckpt and n_epoch in range(args.num_train_epochs)[-args.save_last_k:]:
            ckpt_dir = os.path.join(args.seed_dir, f"checkpoint-e{n_epoch}")
            if not os.path.exists(ckpt_dir):
                os.makedirs(ckpt_dir)
            ## 将模型和分词器进行保存
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            # json.dump(args, open(f"{ckpt_dir}/args.json", 'w'), indent=4)
            logger.info(f"Save model checkpoint to {ckpt_dir}") 

        ## 记录每一个epoch的平均损失
        logger.info(f"Epoch {n_epoch} Avg epoch train loss: {epoch_train_loss / len(epoch_iterator):.5f} lr: {scheduler.get_last_lr()}")
    ### 最后提取模型或者生成模型的保存
    if save_last:
        ckpt_dir = os.path.join(args.seed_dir, f"{task}-model")
        if not os.path.exists(ckpt_dir):
            os.makedirs(ckpt_dir)
        ## 将模型和分词器进行保存到指定路径
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        logger.info(f"Save model checkpoint to {ckpt_dir}")      ### 打印日志

    logger.info("Finish training!")


## 大模型的增强训练
def llm_aug_train(args,tokenizer, model, train_dataset, task, epochs, lr, bs, acc_step=None, save_ckpt=False, save_last=False):
    start_info = "#"*20+f" Conduct {task} Training "+"#"*20
    logger.info("#"*len(start_info))
    logger.info(start_info)
    logger.info("#"*len(start_info))

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        { "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay, },
        { "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0, },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=lr, eps=args.adam_epsilon)

    if acc_step is None:
        acc_step = args.gradient_accumulation_steps   ##2

    ## 将数据集封装成迭代器，使其能够以batch的形式进行训练
    train_dataloader = DataLoader(train_dataset, batch_size=bs, drop_last=True, shuffle=True, num_workers=4)
    t_total = (
        (len(train_dataloader.dataset) // (bs * max(1, len(args.n_gpu))))
        // acc_step
        * float(epochs)
    )
    ## 调度器
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=t_total)
    train_iterator = trange(int(epochs), dynamic_ncols=True, desc="Epoch")

    # visualize input
    ## Training examples out of 3045:
    logger.info(f"Training examples out of {len(train_dataset)}:")
    for i in range(3):
        logger.info('Input : {}'.format(tokenizer.decode(train_dataset[i]['source_ids'], skip_special_tokens=True)))
        logger.info('Output: {}'.format(tokenizer.decode(train_dataset[i]['target_ids'], skip_special_tokens=True)))

    ## Model emb weights of <pad> tensor([-0.7539,  0.5977, -2.4375,  5.5625,  0.1777], device='cuda:0',
    ## grad_fn=<SliceBackward0>)
    logger.info(f"Model emb weights of <pad> {model.shared.weight[0][:5]}")
    # 开始训练
    ### 模型保存的目录
    saved_model = f"../augmentation/{args.cross_domain}/aug_model/"
    for n_epoch, _ in enumerate(train_iterator):
        epoch_train_loss = 0.0
        epoch_iterator = tqdm(train_dataloader, dynamic_ncols=True, desc="Iteration",disable=True)
        for step, batch in enumerate(epoch_iterator):
            model.train()

            lm_labels = batch["target_ids"]
            lm_labels[lm_labels[:, :] == tokenizer.pad_token_id] = -100

            ### 模型的前向传播的计算
            outputs = model(
                batch["source_ids"].to(args.device),
                attention_mask=batch["source_mask"].to(args.device),
                labels=lm_labels.to(args.device),
                decoder_attention_mask=batch['target_mask'].to(args.device),
                decoder_input_ids=None,
            )

            loss = outputs[0]
            loss.backward()
            epoch_train_loss += loss.item()      ### 把每一批batch的损失相加

            if (step+1) % acc_step == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                model.zero_grad()  ##梯度归零
        ## save_last_k 3  在训练和评估过程中，保存最后三次模型用于最后的评估比较
        ### sace_ckpt表示是否保存检查点
        if save_ckpt and n_epoch in range(args.num_train_epochs)[-args.save_last_k:]:
            ckpt_dir = os.path.join(saved_model, f"checkpoint-e{n_epoch}")
            if not os.path.exists(ckpt_dir):
                os.makedirs(ckpt_dir)
            ## 将模型和分词器进行保存
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            # json.dump(args, open(f"{ckpt_dir}/args.json", 'w'), indent=4)
            logger.info(f"Save model checkpoint to {ckpt_dir}")

        ## 记录每一个epoch的平均损失
        logger.info(f"Epoch {n_epoch} Avg epoch train loss: {epoch_train_loss / len(epoch_iterator):.5f} lr: {scheduler.get_last_lr()}")
    ### 最后提取模型或者生成模型的保存
    if save_last:
        ckpt_dir = os.path.join(saved_model, f"{task}-model")
        if not os.path.exists(ckpt_dir):
            os.makedirs(ckpt_dir)
        ## 将模型和分词器进行保存到指定路径
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        logger.info(f"Save model checkpoint to {ckpt_dir}")      ### 打印日志

    logger.info("Finish training!")


def aux_training(args, tokenizer, model, train_dataset):

    return_values = {}
    if args.data_gene:
        return_values["data_gene_dataset"] = data_gene(args, tokenizer, model, train_dataset)
    if args.pseudo:
        return_values["pseudo_dataset"] = pseudo_label(args, tokenizer, model, train_dataset)

    return return_values


def load_datasets(data_type,data_path):
    logging.info(f"====================== {data_path} was loaded ====================== ")
    inputs,outputs = [],[]
    data = open(data_path, 'r', encoding='utf-8-sig').readlines()
    data = [d.strip() for d in data]
    for d in data:
        if data_type in ['source_train']:  ##如果是源域和目标域增强数据
            sentence, label = d.split("===>")
        else:
            sentence,label = d.split("####")
        inputs.append((sentence.strip()))
        outputs.append(label.strip())
    logging.info(f"para_aug has {len(inputs)}") 
    return inputs,outputs

### 对测试集进行预测
def infer(args, dataset, model, tokenizer, name, is_constrained=False, constrained_vocab=None, keep_mask=False, **decode_dict):
    ## 测试集的dataloader
    dataloader = DataLoader(dataset, batch_size=args.eval_batch_size, num_workers=4)
    min_con_thre = 0.7
    avg_con_thre = 0.9
    if keep_mask:
        # can't skip special directly, will lose extra_id
        unwanted_tokens = [tokenizer.eos_token, tokenizer.unk_token, tokenizer.pad_token]
        unwanted_ids = tokenizer.convert_tokens_to_ids(unwanted_tokens)
        def filter_decode(ids):
            ids = [i for i in ids if i not in unwanted_ids]
            tokens = tokenizer.convert_ids_to_tokens(ids)
            sentence = tokenizer.convert_tokens_to_string(tokens)
            return sentence

    # inference
    inputs, outputs, targets = [], [], []
    logger.info(f"Inferencing on {name} ...")
    model.eval()
    with torch.no_grad():    ##梯度
        for batch in tqdm(dataloader):  ### 对测试集进行预测
            if is_constrained:
                prefix_fn_obj = Prefix_fn_cls(tokenizer, constrained_vocab, batch['source_ids'].to(args.device))
                prefix_fn = lambda batch_id, sent: prefix_fn_obj.get(batch_id, sent)
            else:
                prefix_fn = None

            outs_dict = model.generate(input_ids=batch['source_ids'].to(args.device),
                                        attention_mask=batch['source_mask'].to(args.device),
                                        max_length=128,
                                        prefix_allowed_tokens_fn=prefix_fn,
                                        output_scores=True,
                                        return_dict_in_generate=True,
                                        **decode_dict,
                                        )
            outs = outs_dict["sequences"]    ##得到测试集预测后的结果 

            if keep_mask:
                input_ = [filter_decode(ids) for ids in batch["source_ids"]]
                dec = [filter_decode(ids) for ids in outs]
                target = [filter_decode(ids) for ids in batch["target_ids"]]
            else:
                input_ = [tokenizer.decode(ids, skip_special_tokens=True) for ids in batch["source_ids"]]
                dec = [tokenizer.decode(ids, skip_special_tokens=True) for ids in outs]
                target = [tokenizer.decode(ids, skip_special_tokens=True) for ids in batch["target_ids"]]
            
            ## 是否在用置信度过滤
            """
            采用置信度过滤来替代伪标签过滤,将过滤后的
            """
            if args.confidence:
                logger.info("confidence filtering")
                min_con, avg_con = get_confidence(outs, outs_dict.scores, model)
                index = (min_con > min_con_thre) * (avg_con > avg_con_thre)
                print(sum(index))
                input_ = [input_[ids] for ids in range(len(index)) if index[ids] == 1]
                dec = [dec[ids] for ids in range(len(index)) if index[ids] == 1]
            
            inputs.extend(input_)  ##测试集真实的输入
            outputs.extend(dec)  ## 测试集的预测输出
            targets.extend(target)   ## 测试集的真实输出

    decode_txt = "constrained" if is_constrained else "greedy"
    with open(os.path.join(args.inference_dir, f"{name}_{decode_txt}_output.txt"), "w",encoding='utf-8') as f: 
        for i, o in enumerate(outputs):   ##保存测试集的预测结果
            f.write(f"{inputs[i]} ===> {o}\n")

    return inputs, outputs,targets

### 得到最后的增强数据 = 过滤后的伪标签数据 + 原始源域数据
## 得到最后增强的text数据
def data_gene(args, tokenizer, model, train_dataset):

    # 1. extract label
    ## 获取目标域的伪标签
    if args.data_gene_extract:
        extract_task = f"extract_{args.task}"
        ## 得到句子和对应的标签,保存为json格式
        target_extract_inputs, target_extract_outputs = extract_model(args, tokenizer, model, extract_task)
        print("\nTarget extract inputs:",target_extract_inputs)
        print("\nTarget extract outputs:",target_extract_outputs)  
        samples = []
        for sents, quad in zip(target_extract_inputs, target_extract_outputs): 
            samples.append({
                "sentence": sents,
                "quad_seq": quad
            })
        task = f"target_extract_{args.task}_output.json"
        save_path = os.path.join(args.inference_dir, task)
        # print(samples) 
        with open(save_path, "w", encoding='utf-8') as f:
            json.dump(samples, f,indent=4)
        
        logging.info(f"{save_path} is saved")    

    ##2 添加pseudo scorer的训练和过滤
    ## 2.1如果是打分器训练，包括数据集、模型的保存路径等参数
    ## 由于训练和预测过滤的参数不完全一样，所以需要根据不同任务来指定特定的参数 
    if args.score_train:
        train_scorer(args)   

   ## 进行过滤，获取过滤后的数据
    if args.score_filter:
        logger.info(f"==============pseudo label optimizer filtering....==============")
        ## 2.2 用于打分器的过滤
        task_output = f"target_extract_{args.task}_output"
        filter_path = os.path.join(args.inference_dir, task_output + ".json")  ##待过滤文件
        # target_extract_inputs, target_extract_outputs = [], []
        target_extract_inputs,target_extract_outputs = precit_scorer(args,filter_path,task_output)

         
    # 3. gene train & infer
    ### 为伪标签生成text，得到标签和句子
    """
    在后续生成任务中，不再使用置信度过滤，因此要将args.confidence置为False
    """
    args.confidence = False
    print(args.confidence)
    target_gene_aug_inputs, target_gene_aug_outputs = gene_model(
        args, tokenizer, model, target_extract_inputs, target_extract_outputs
    ) 
    # print("\nTarget gene input:",target_gene_aug_inputs)
    # print("\nTarget gene output:",target_gene_aug_outputs) 
    # 4. postprocess
    # change direction & post process
    target_gene_aug_inputs_processed, target_gene_aug_targets_processed = postprocess_gene_outputs(args, target_gene_aug_inputs, target_gene_aug_outputs)

    # 4.1 use the extract model to do filtering
    if args.model_filter:
        target_gene_aug_inputs_processed, target_gene_aug_targets_processed = model_filter(args, target_gene_aug_inputs_processed, target_gene_aug_targets_processed)
        logger.info(f"Aug num after filtering: {len(target_gene_aug_inputs_processed)}")
        
    logger.info(f"Aug num: {len(target_gene_aug_inputs_processed)}")
    
    # 4.2 control number of augmentation number
    if args.data_gene_aug_num:
        target_gene_aug_inputs_processed, target_gene_aug_targets_processed = \
            target_gene_aug_inputs_processed[:args.data_gene_aug_num], target_gene_aug_targets_processed[:args.data_gene_aug_num]
    if args.data_gene_aug_ratio:  ##目标域增强样本的比例
        aug_num = int(len(target_gene_aug_inputs_processed) * args.data_gene_aug_ratio)
        target_gene_aug_inputs_processed, target_gene_aug_targets_processed = \
            target_gene_aug_inputs_processed[:aug_num], target_gene_aug_targets_processed[:aug_num]
    logger.info(f"the percent of reserved generated samples is {args.data_gene_aug_ratio}")
    logger.info(f"Aug num final: {len(target_gene_aug_inputs_processed)}")


    # 5. merge dataset
    ### 将目标域生成的数据target_gene_aug_dataset和原始训练数据train_dataset合并作为增强数据集
    target_gene_aug_dataset = ABSADataset(args, tokenizer, inputs=target_gene_aug_inputs_processed,
                                          targets=target_gene_aug_targets_processed, name="target_gene_aug") 
    ## 合并后的
    if args.para_aug:
        augment_path = f"../augmentation/{args.cross_domain}/aug_data/para_aug.txt"
        target_aug_inputs, target_aug_outputs = load_datasets('aug_data', augment_path)
        augment_data = ABSADataset2(args, tokenizer, inputs=target_aug_inputs, targets=target_aug_outputs)
        target_gene_aug_dataset = ABSADataset2(args, tokenizer, dataset_list=[augment_data,target_gene_aug_dataset])
        
    # train_dataset_merged = ABSADataset(args, tokenizer, dataset_list=[train_dataset, target_gene_aug_dataset],flu_filter=args.fluency_filter)
    train_dataset_merged = ABSADataset(args, tokenizer, dataset_list=[train_dataset, target_gene_aug_dataset])
    return target_gene_aug_dataset
    
    


### 将训练好的text_to_label模型用于目标域的预测伪标签
def pseudo_label(args, tokenizer, model, train_dataset):
    # 1. train absa on train
    train(args, tokenizer, model, train_dataset, task=f"pseudo_{args.task}", epochs=args.num_train_epochs, lr=args.learning_rate, bs=args.train_batch_size, save_ckpt=False, save_last=True)

    # 2. inference on target unlabel
    ## 加载目标域数据集，并在目标域数据上进行推理
    target_dataset = get_dataset(args, task=args.task, data_type="target-unlabel", tokenizer=tokenizer)
    target_pseudo_inputs, target_pseudo_outputs, _ = infer(
        args, target_dataset, model, tokenizer, name=f"target_pseudo_{args.task}",
        is_constrained=True, constrained_vocab=prepare_constrained_tokens(tokenizer, args.task, args.paradigm),
    )
    ## 是否进行伪标签过滤
    if args.pseudo_skip_none:
        target_pseudo_inputs, target_pseudo_outputs = pseudo_filter_none(target_pseudo_inputs, target_pseudo_outputs)

    # 3. merge pseudo labelled data
    ## 将生成的伪标签和提取模型的训练集（源域的训练集）合并
    target_pseudo_aug_dataset = ABSADataset(args, tokenizer, inputs=target_pseudo_inputs, targets=target_pseudo_outputs, name="target_pseudo_absa")
    train_dataset_merged = ABSADataset(args, tokenizer, dataset_list=[train_dataset, target_pseudo_aug_dataset])
    return train_dataset_merged

## 过滤掉不存在的伪标签
def pseudo_filter_none(inputs, outputs):
    new_inputs, new_outputs = [], []
    for idx in range(len(outputs)):
        if "none" not in outputs[idx]:
            new_inputs.append(inputs[idx])
            new_outputs.append(outputs[idx])
    return new_inputs, new_outputs

def load_data(data_path):
    data = open(data_path,'r',encoding='utf-8-sig').readlines()
    data = [d.split("===>") for d in data]
    inputs = [d[0].strip() for d in data]
    outputs = [d[1].strip() for d in data]
    return inputs,outputs
    
    

class ABSADataset2(Dataset):
    def __init__(self, args, tokenizer, inputs=None, targets=None, dataset_list=None, name=None,flu_filter=None):
        self.args = args
        self.tokenizer = tokenizer
        self.inputs, self.targets = inputs or [], targets or []
        self.inputs_tensor_list, self.targets_tensor_list = [], []
        self.name = name or []
        # self.cross_domain = cross_domain

        # If a dataset_list is provided, merge the datasets
        ### 如果传入多个数据集，表明是要将其合并的
        if dataset_list:
            for d in dataset_list:
                self.inputs += d.inputs
                self.targets += d.targets
                self.inputs_tensor_list += d.inputs_tensor_list
                self.targets_tensor_list += d.targets_tensor_list

                if isinstance(d.name, list):
                    self.name.extend(d.name)
                else:
                    self.name.append(d.name)

            # Write merged data to a file
            ### 将源域训练集、目标域生成数据集、LLM增强的数据集合并
            # processed_path = f"../augmentation/{args.cross_domain}/aug_data/target_LLM_aug_merged.txt"
            # processed_path = f"../augmentation/{args.cross_domain}/aug_data/target_extract_aug_merged.txt"
            processed_path = os.path.join(self.args.data_dir,"target_extract_aug_merged.txt") 

            with open(processed_path, "w") as f:
                for i in range(len(self.inputs)):
                    f.write(f"{self.inputs[i]} ===> {self.targets[i]}\n")
            ## ['train_ate', 'target_gene_aug'] is merged.
            logger.info(f"{self.name} is merged.")
            logger.info(f"{processed_path} is written.")
            logger.info(f"target_extract_aug_merged has {len(self.inputs)}") 
        ## 如果传入的不是合并的数据列表，就说明传入的inputs和targets都是具体的文本和标签信息
        else:
            # If no dataset_list is provided, behave like ABSADataset
            self.max_len = args.max_seq_length
            self.inputs_tensor_list, self.targets_tensor_list = self.encode(self.inputs, self.targets)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):   ## 最后返回的编码格式{}
        source_ids = self.inputs_tensor_list[index]["input_ids"].squeeze()
        target_ids = self.targets_tensor_list[index]["input_ids"].squeeze()

        src_mask = self.inputs_tensor_list[index]["attention_mask"].squeeze()
        target_mask = self.targets_tensor_list[index]["attention_mask"].squeeze()

        ## 以字典的形式返回输入和输出的内容和掩码
        return {"source_ids": source_ids, "source_mask": src_mask,
                "target_ids": target_ids, "target_mask": target_mask}

    ### 将数据集进行编码
    def encode(self, inputs=[], targets=[]):
        inputs_tensor_list, targets_tensor_list = [], []

        for i in range(len(inputs)):
            input_i = ' '.join(inputs[i]) if isinstance(inputs[i], list) else inputs[i]
            target_i = ' '.join(targets[i]) if isinstance(targets[i], list) else targets[i]

            # Tokenize input and target data
            tokenized_input = self.tokenizer.batch_encode_plus(
                [input_i], max_length=self.max_len, padding='max_length', truncation=True,
                return_tensors="pt",
            )
            tokenized_target = self.tokenizer.batch_encode_plus(
                [target_i], max_length=self.max_len, padding='max_length', truncation=True,
                return_tensors="pt"
            ) 
            ## 最后得到已经编码的输入和输出
            inputs_tensor_list.append(tokenized_input)
            targets_tensor_list.append(tokenized_target)

        return inputs_tensor_list, targets_tensor_list

    

### text-to-label 的训练和推理结果
def extract_model(args, tokenizer, model, extract_task):

    # 1. train extract model
    if args.extract_model:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.extract_model).to(args.device)
        tokenizer = AutoTokenizer.from_pretrained(args.extract_model, use_fast=False)
        logger.info(f"Model reloaded with {args.extract_model}")
        logger.info(f"Tokenizer len: {len(tokenizer)}")
    elif args.runned_folder:
        model_path = os.path.join(args.runned_folder, f"seed-{args.seed}",
        f"{args.source_domain}-{args.target_domain[0]}", f"extract_{args.task}-model")
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(args.device)
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        logger.info(f"Model reloaded with {model_path}")

    ## 获取提取模型的训练数据 - 源域标注的数据集
    # train_extract_dataset = get_dataset(args, task=extract_task, data_type="train", tokenizer=tokenizer)
    
    '''用于测试不同源域数量对训练的影响'''
    train_extract_dataset = get_dataset2(args, task=extract_task, data_type="train.txt", tokenizer=tokenizer)
    
    ## 提取模型的训练
    train(args, tokenizer, model, train_extract_dataset, task=extract_task, epochs=args.data_gene_extract_epochs, lr=args.learning_rate, bs=args.train_batch_size, save_ckpt=False, save_last=True)

    # 2. infer on target domain
    ## 加载目标域数据和对其进行推理提取，得到推理的输入和输出格式
    ## 由于加载抑郁症数据和原始餐厅、笔记本数据的格式不一致，因此使用get_dataset_depression函数来加载
    # target_extract_dataset = get_dataset(args, task=extract_task, data_type="target-unlabel", tokenizer=tokenizer)
    target_extract_dataset = get_dataset_depression(args, task=extract_task, data_type="target-unlabel", tokenizer=tokenizer)
    
    
    if args.paraphrase:
        target_aug = "../augmentation/para_aug_lap16.txt" 
        logger.info(f"=============={target_aug} is loading...==============")
        ## 添加：对目标域的伪标签的提取测试集进行增强

        target_aug_inputs, target_aug_outputs = load_data(target_aug)
        target_extract_aug_dataset = ABSADataset2(args, tokenizer, inputs=target_aug_inputs, targets=target_aug_outputs)

        target_extract_dataset = ABSADataset2(args,tokenizer,dataset_list=[target_extract_dataset,target_extract_aug_dataset])

    
    ### 解码之后的具体的句子和标签
    target_extract_inputs, target_extract_outputs,_ = infer(
        args, target_extract_dataset, model, tokenizer,
        name=f"target_{extract_task}", is_constrained=True, constrained_vocab=prepare_tag_tokens(args)
    )
    return target_extract_inputs, target_extract_outputs


## label-to-text 的训练和推理结果
def gene_model(args, tokenizer, model, target_extract_inputs, target_extract_outputs):

    ## 生成模型的训练
    if args.gene_model:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.gene_model).to(args.device)
        tokenizer = AutoTokenizer.from_pretrained(args.gene_model, use_fast=False)
        logger.info(f"Model reloaded with {args.gene_model}")
    elif args.runned_folder:
        model_path = os.path.join(args.runned_folder, f"seed-{args.seed}",
        f"{args.source_domain}-{args.target_domain[0]}", f"gene_{args.task}-model")
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(args.device)
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        logger.info(f"Model reloaded with {model_path}")
    # 0. load a new model
    elif args.data_gene_same_model or args.use_same_model:
        logger.info(f"Model keep the same.")
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name_or_path).to(args.device)
        model.resize_token_embeddings(len(tokenizer))
        logger.info(f"Model reloaded with {args.model_name_or_path}")
    logger.info(f"Tokenizer len: {len(tokenizer)}")

    # 1. train gene model
    ### 获取生成器的训练集 - 源域数据
    # train_gene_dataset = get_dataset(args, task=f"gene_{args.task}", data_type="train", tokenizer=tokenizer)
    
    '''用于测试不同数量的源域数据对模型训练的影响'''
    train_gene_dataset = get_dataset2(args, task=f"gene_{args.task}", data_type="train.txt", tokenizer=tokenizer)

    train(args, tokenizer, model, train_gene_dataset, task=f"gene_{args.task}", epochs=args.data_gene_epochs, lr=args.learning_rate, bs=args.train_batch_size, save_ckpt=False, save_last=True)

    # 2. infer gene model
    # 2.0 prepare infer dataset
    if args.data_gene_extract:
        target_gene_inputs, target_gene_targets = target_extract_outputs, target_extract_inputs

        # ate, uabsa may contain [none] token, need to append rand word to generate diverse output
        for idx in range(len(target_gene_inputs)):
            if args.data_gene_none_word_num > 0 and NONE_TOKEN in target_gene_inputs[idx]:
                add_rand = False
                if args.task in ["ate", "uabsa"]:
                    add_rand = True
                if add_rand:
                    words = target_gene_targets[idx].split()
                    sample_num = min(len(words), args.data_gene_none_word_num)
                    random_words = " ".join(random.sample(words, sample_num))
                    target_gene_inputs[idx] += " " + random_words

        target_gene_dataset = ABSADataset(args, tokenizer, inputs=target_gene_inputs, targets=target_gene_targets, name="target_gene")

    # 2.1 constrained decoding, but may not be used depends on args.data_gene_wt_constrained
    target_domain_words = prepare_gene_vocab(args)

    # 2.2 inference
    decode_dict = {"min_length": args.data_gene_min_length,}
    specific_dict = {
        "greedy": {"do_sample": False},
        "top_p": {"do_sample": True, "top_p": args.data_gene_top_p},
        "beam": {"num_beams": args.data_gene_num_beam, "early_stopping": True},
    }
    if args.data_gene_decode:
        decode_dict.update(specific_dict[args.data_gene_decode])

    is_constrained = False if args.data_gene_wt_constrained else True
    target_gene_aug_inputs, target_gene_aug_outputs, _ = infer(
        args, target_gene_dataset, model, tokenizer, name="target_gene",
        is_constrained=is_constrained, constrained_vocab=target_domain_words, **decode_dict
    )

    return target_gene_aug_inputs, target_gene_aug_outputs

"""
为生成的增强文本进行正则化和过滤空值和不满足格式的
"""
def postprocess_gene_outputs(args, target_gene_aug_inputs, target_gene_aug_outputs):
    # process input & output
    target_gene_aug_inputs_processed = target_gene_aug_outputs
    target_gene_aug_targets_processed = [i.strip() for i in target_gene_aug_inputs]

    # normalize and filter
    target_gene_aug_inputs_processed, target_gene_aug_targets_processed = normalize_augment(args, target_gene_aug_inputs_processed, target_gene_aug_targets_processed)
    target_gene_aug_inputs_processed, target_gene_aug_targets_processed = filter_none(target_gene_aug_inputs_processed, target_gene_aug_targets_processed, args.data_gene_none_remove_ratio)
    target_gene_aug_inputs_processed, target_gene_aug_targets_processed = filter_invalid(target_gene_aug_inputs_processed, target_gene_aug_targets_processed)

    return target_gene_aug_inputs_processed, target_gene_aug_targets_processed


def extract_label_words(inputs):
    label_words = []
    for i in inputs:
        i = re.sub("<\w+>", "", i)
        label_words += i.strip().split()
    return label_words


def prepare_gene_vocab(args):
    # Get target inputs
    target_inputs = get_inputs(args, data_type_file="target-unlabel")
    # Create a set to avoid duplicates and improve performance
    target_domain_words = set(" ".join(target_inputs).split())
    # Extend with tag tokens
    target_domain_words.update(prepare_tag_tokens(args))
    logger.info(f"{len(target_domain_words)} target domain words")
    target_domain_words = list(target_domain_words)

    # add punctuatio words and stop words
    import string
    target_domain_words.extend(list(string.punctuation))
    target_domain_words.extend(STOP_WORDS)

    return target_domain_words

### 加载提取模型用于模型的过滤，去掉不好的
def model_filter(args, inputs, outputs):

    extract_path = os.path.join(args.seed_dir, f"extract_{args.task}-model")
    model2 = AutoModelForSeq2SeqLM.from_pretrained(extract_path).to(args.device)
    tokenizer2 = AutoTokenizer.from_pretrained(extract_path, use_fast=False)
    logger.info(f"{extract_path} loaded.")
    logger.info(f"Model emb weights of <pad> {model2.shared.weight[0][:5]}")

    filter_dataset = ABSADataset(args, tokenizer2, inputs=inputs, targets=outputs, name="target_filter")
    filter_inputs, filter_outputs, _  = infer(
        args, filter_dataset, model2, tokenizer2,
        name=f"target_filter", is_constrained=True, constrained_vocab=prepare_tag_tokens(args)
    )

    assert len(filter_inputs) == len(inputs)

    removed = []

    new_inputs, new_outputs = [], []
    filter_num = 0
    for i in range(len(outputs)):
        if filter_outputs[i].strip() != outputs[i].strip():
            # if predict none, then use generated results to allow more tgt domain exploration
            if args.model_filter_skip_none and args.task in ["ate", "uabsa"]:
                    if "none" in filter_outputs[i].strip():
                        new_inputs.append(inputs[i])
                        new_outputs.append(outputs[i])
                        continue
            filter_num += 1
            removed.append(' #### '.join([inputs[i], outputs[i], filter_outputs[i]]))
            continue
        else:
            new_inputs.append(inputs[i])
            new_outputs.append(outputs[i])

    logger.info(f"{filter_num} augmentations out of {len(inputs)} are removed by model.")

    with open(os.path.join(args.inference_dir, f"model_filter.txt"), "w",encoding="utf-8") as f:
        for i, o in enumerate(removed):
            f.write(f"{o}\n")
    ## 保留有效样本
    with open(os.path.join(args.inference_dir, f"target_gene_filtered.txt"), "w") as f:
        for i in range(len(new_inputs)): 
            f.write(f"{new_inputs[i]}" + '####' + f"{new_outputs[i]}\n")  

    return new_inputs, new_outputs