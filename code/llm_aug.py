import random
import re
import time
import os
import openai
from tqdm import tqdm
import json
import logging
import sys

from torch.utils.data import Dataset
from pytorch_lightning import seed_everything
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from data_utils import ABSADataset
from run_utils import train,llm_aug_train
from preprocess import prepare_raw_data 
from model_utils import prepare_tag_tokens,init_tag,prepare_constrained_tokens
from data_utils import read_line_examples_from_file
from setup import init_args
from run_utils import infer
from eval_utils import compute_scores 

  
# 配置日志级别为 INFO
logging.basicConfig(level=logging.INFO)

# 创建 logger 对象
logger = logging.getLogger(__name__)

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
            processed_path = f"../augmentation/{args.cross_domain}/aug_data/target_LLM_aug_merged.txt"

            with open(processed_path, "w") as f:
                for i in range(len(self.inputs)):
                    f.write(f"{self.inputs[i]} ===> {self.targets[i]}\n")
            ## ['train_ate', 'target_gene_aug'] is merged.
            logger.info(f"{self.name} is merged.")
            logger.info(f"{processed_path} is written.")
            logger.info(f"target_LLM_aug_merged.txt has {len(self.inputs)}")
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
                [input_i], max_length=self.max_len, pad_to_max_length=True, truncation=True,
                return_tensors="pt",
            )
            tokenized_target = self.tokenizer.batch_encode_plus(
                [target_i], max_length=self.max_len, pad_to_max_length=True, truncation=True,
                return_tensors="pt"
            )
            ## 最后得到已经编码的输入和输出
            inputs_tensor_list.append(tokenized_input)
            targets_tensor_list.append(tokenized_target)

        return inputs_tensor_list, targets_tensor_list



## 获取真实数据，包括原始的源域训练集、目标域增强数据和LLM增强数据
def load_datasets(data_type,data_path):
    logging.info(f"{data_path} is loading...")
    inputs,outputs = [],[]
    data = open(data_path, 'r', encoding='utf-8-sig').readlines()
    data = [d.strip() for d in data] 
    for d in data:
        if data_type in ['source_train']:  ##如果是源域和目标域增强数据  
            sentence, labels = d.split("===>")
        else:
            sentence,labels = d.split("####")
        inputs.append((sentence.strip()))
        outputs.append(labels.strip())
    return inputs,outputs



def evaluate(args, tokenizer, dataset, model, paradigm, task, sents, split, is_constrained, eval_set_count_dict=None, silent=False):
    """
    Compute scores given the predictions and gold labels
    """

    decode_txt = "constrained" if is_constrained else "greedy"
    logger.info(f"Eval set count dict: {eval_set_count_dict}")

    inputs, outputs, targets = infer(
        args, dataset, model, tokenizer, name=f"{split}_{task}",
        is_constrained=is_constrained, constrained_vocab=prepare_constrained_tokens(tokenizer, task, paradigm)
    )

    start_idx = 0
    score_dict = {
        "raw_scores": {k: 0 for k in eval_set_count_dict.keys()},
        "fixed_scores": {k: 0 for k in eval_set_count_dict.keys()},
    }
    pred_dict = {
        "labels": {k: 0 for k in eval_set_count_dict.keys()},
        "preds": {k: 0 for k in eval_set_count_dict.keys()},
        "preds_fixed": {k: 0 for k in eval_set_count_dict.keys()},
    }

    verbose = True if split == "dev" else False
    for l, num in eval_set_count_dict.items():
        raw_score, fixed_score, label, pred, pred_fixed = compute_scores(
                                                outputs[start_idx: start_idx+num],
                                                targets[start_idx: start_idx+num],
                                                sents[start_idx: start_idx+num],
                                                paradigm, task, verbose)
        start_idx += num

        score_dict["raw_scores"][l] = raw_score
        score_dict["fixed_scores"][l] = fixed_score
        pred_dict["labels"][l] = label    ## 真实标签
        pred_dict["preds"][l] = pred     ###
        pred_dict["preds_fixed"][l] = pred_fixed

    """
        score_dict = {
            "raw_scores": {
                "en": {"precision": 0, "recall": 0, "f1": 0},
                "all": {"precision": 0, "recall": 0, "f1": 0},
            }
            "fixed_score": {
            }
        }
    """

    if not silent:
        for score_type in ["raw_scores", "fixed_scores"]:

            logger.info('='*100)
            logger.info(score_type)
            logger.info('\t'.join(list(score_dict[score_type].keys())))
            f1_list = [i["f1"] for i in list(score_dict[score_type].values())]
            logger.info('\t'.join([f"{i*100:.2f}" for i in f1_list]))

    with open(os.path.join(args.aug_score, f"{split}_{decode_txt}_errors.txt"), "w") as f:
        counter = 0
        for lang in pred_dict['labels'].keys():
            for i in range(len(pred_dict['labels'][lang])):
                label_i = pred_dict['labels'][lang][i]
                pred_i = pred_dict['preds'][lang][i]
                pred_fixed_i = pred_dict['preds_fixed'][lang][i]
                test_i = ' '.join(sents[counter])
                if label_i != pred_i:
                    f.write(f"{test_i} === {label_i} === {pred_i} === {pred_fixed_i} \n")
                counter += 1

    # return  {k: score_dict["fixed_scores"]["all w/t en"][k] for k in ["precision", "recall", "f1"]}
    return score_dict, pred_dict


### 评估模型
def eval_metric(args,saved_model,tokenizer,score_dir,aug_inference): 
    logger.info("*" * 20 + " Conduct Evaluating " + "*" * 20)


    all_checkpoints = []
    # retrieve all the saved checkpoints for model selection 
    if args.do_eval:
        for f in os.listdir(saved_model):
            file_name = os.path.join(saved_model, f)
            if 'checkpoint' in file_name:
                all_checkpoints.append(file_name)
    else:
        ## T5-base
        all_checkpoints.append(args.model_name_or_path)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)

    # conduct some selection (or not)
    logger.info(f"We will perform validation on the following checkpoints: {all_checkpoints}")

    # 加载验证集和测试集，分别为源域数据和目标域数据
    logger.info(f"Loading {args.cross_domain} source devset and target testset...")
    data_path = f"../outputs/aste/cross_domain/{args.run_time}/seed-42/{args.cross_domain}/data/"
    ## 获取验证集和测试集
    test_sents, _ = read_line_examples_from_file(os.path.join(data_path,'test.txt'))   ##
    dev_sents, _ = read_line_examples_from_file(os.path.join(data_path,"dev.txt"))

    source_dev_inputs, source_dev_outputs = load_datasets('source_train', os.path.join(data_path,'dev_aste_processed.txt'))
    target_test_inputs, target_test_outputs = load_datasets('source_train', os.path.join(data_path,'test_aste_processed.txt'))

    ## 进行编码
    dev_dataset = ABSADataset2(args,tokenizer,source_dev_inputs,source_dev_outputs)
    test_dataset = ABSADataset2(args, tokenizer, target_test_inputs, target_test_outputs)

    decode_list = [False, True]
    if args.no_greedy:
        decode_list = [True]

    ## 必要的参数
    args.data_dir = data_path
    args.source_domain = args.cross_domain.split("-")[0]
    args.target_domain = [args.cross_domain.split("-")[1]]
    args.inference_dir = aug_inference   ##更新推理的路径 
    args.aug_score = score_dir 
    ### 对应领域数据集中句子个数字典eval/test count dict: {'service': 747}
    eval_count_dict, test_count_dict = prepare_raw_data(args)  ##准备验证和测试样本的初始数据集（带元祖的标签）

    for is_constrained in decode_list:

        decode_txt = "constrained" if is_constrained else "greedy"
        logger.info("%" * 100)
        logger.info(f"Decode by {decode_txt}")
        best_f1, best_checkpoint, best_epoch = -999999.0, None, None
        best_score_dict, best_pred_dict = None, None
        all_epochs = []

        score_dicts = {"dev": [], "test": []}

        for checkpoint in all_checkpoints:
            epoch = checkpoint.split('-')[-1][1:]
            all_epochs.append(epoch)

            # reload the model and conduct inference
            logger.info(f"Load the trained model from {checkpoint}...")
            model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
            model.to(args.device)

            score_dict_dev, pred_dict_dev = evaluate(args, tokenizer, dev_dataset, model, args.paradigm, args.task,
                                                     dev_sents, "dev",
                                                     is_constrained=is_constrained, eval_set_count_dict=eval_count_dict,
                                                     silent=True)
            score_dict_test, pred_dict_test = evaluate(args, tokenizer, test_dataset, model, args.paradigm, args.task,
                                                       test_sents, "test",
                                                       is_constrained=is_constrained,
                                                       eval_set_count_dict=test_count_dict, silent=True)

            if args.dataset == "cross_domain":
                best_condition = score_dict_dev["raw_scores"][args.source_domain]['f1']
            if best_condition > best_f1:
                best_f1 = best_condition
                best_checkpoint = checkpoint
                best_epoch = epoch
                best_score_dict = score_dict_test
                best_pred_dict = pred_dict_test

            score_dicts["dev"].append(score_dict_dev)
            score_dicts["test"].append(score_dict_test)

        ## 保存最后的评估分数

        json.dump(best_score_dict, open(f"{score_dir}" + f"test_{decode_txt}_score.json", 'w'), indent=4)
        json.dump(best_pred_dict, open(f"{score_dir}" + f"test_{decode_txt}_pred.json", 'w'), indent=4)
 
        # visualize evaluation results
        for split_i in ["dev", "test"]:
            separator = "\t"
            logger.info('=' * 100)
            logger.info(f"{split_i} result over from epochs {all_epochs}")
            for score_type in ["raw_scores", "fixed_scores"]:
                logger.info(score_type)
                langs = list(score_dicts[split_i][0][score_type].keys())
                logger.info(f"lang{separator}" + f"{separator}".join(langs))
                for i, epoch_i in enumerate(all_epochs):
                    if epoch_i == best_epoch:
                        print_line = f"epoch-{epoch_i}[best]{separator}"
                    else:
                        print_line = f"epoch-{epoch_i}{separator}"
                    for lang in langs:
                        for metric_i in ["precision", "recall", "f1"]:
                            print_line += "{:.2f}".format(
                                100 * score_dicts[split_i][i][score_type][lang][metric_i]) + "/"
                        print_line += separator
                    logger.info(print_line)

        # print test results over last few steps
        logger.info(f"The best checkpoint is {best_checkpoint}")

    # only training's model needs to be deleted
    if args.clear_model and args.do_train:
        import shutil
        for checkpoint in all_checkpoints:
            if args.save_best and checkpoint == best_checkpoint:
                continue
            else:
                shutil.rmtree(checkpoint)
                logger.info(f"{checkpoint} is removed")




### 使用大模型增强后的数据集训练ASTE模型，用于最后的预测和评估
def main(args):
    start_info = "#" * 20 + f" Conduct {args.task} augmentation Training " + "#" * 20
    logger.info("#" * len(start_info))
    logger.info(start_info)
    logger.info("#" * len(start_info))

    seed_everything(args.seed)
    score_dir = f"../augmentation/{args.cross_domain}/score/"
    aug_model = f"../augmentation/{args.cross_domain}/aug_model/" 
    # aug_model = f"../outputs/aste/cross_domain/{args.run_time}/seed-42/{args.cross_domain}/" 
    aug_data = f"../augmentation/{args.cross_domain}/aug_data/"
    aug_inference = f"../augmentation/{args.cross_domain}/aug_inference/"
    os.makedirs(os.path.dirname(score_dir), exist_ok=True) 
    os.makedirs(os.path.dirname(aug_model), exist_ok=True)
    os.makedirs(os.path.dirname(aug_data), exist_ok=True)
    os.makedirs(os.path.dirname(aug_inference), exist_ok=True) 

    ## Tag tokens: ['[none]', '<aspect>', '<sep>']
    tag_tokens = prepare_tag_tokens(args)       ## 获取universal标记

    ###加载分词器和模型  T5-base模型
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name_or_path)

    ## 使用
    # training process
    if args.do_train:
        # add special tokens
        special_tokens = tag_tokens  ## universal标记
        tokenizer.add_tokens(special_tokens)  ## 向词汇表中添加新的特殊标记，
        model.resize_token_embeddings(len(tokenizer))  ##并重新调整的嵌入大小

        ## Tokens added into embedding: ['[none]', '<aspect>', '<sep>']
        logger.info(f"Tokens added into embedding: {special_tokens}")
        ### Tokenizer len: 32103
        logger.info(f"Tokenizer len: {len(tokenizer)}")

        ## 将输出标签<aspect>进行编码
        ## [none] is init by none
        # <aspect> is init by aspect
        if args.init_tag:  ###更新模型的标签的嵌入信息，english
            init_tag(args, tokenizer, model, tag_tokens)

        ## 准备源域的初始训练集、目标域的生成数据集、LLM的增强数据
        source_path = f'../outputs/aste/cross_domain/{args.run_time}/seed-42/{args.cross_domain}/data/train_aste_processed.txt'
        target_gene_path = f"../outputs/aste/cross_domain/{args.run_time}/seed-42/{args.cross_domain}/inference/target_gene_filtered.txt"
        augment_path = f"../augmentation/{args.cross_domain}/aug_data/para_aug.txt" 
        ##加载文件数据
        source_inputs,source_outputs = load_datasets('source_train',source_path)
        target_gene_inputs, target_gene_outputs = load_datasets('target_gene', target_gene_path)
        target_aug_inputs, target_aug_outputs = load_datasets('aug_data', augment_path)

        ## 对数据进行编码
        original_data = ABSADataset2(args, tokenizer, inputs=source_inputs, targets=source_outputs)
        target_gene_data = ABSADataset2(args,tokenizer,inputs=target_gene_inputs,targets=target_gene_outputs)
        augment_data = ABSADataset2(args, tokenizer, inputs=target_aug_inputs, targets=target_aug_outputs)

        ## 将三者合并,，用于最终的训练
        train_dataset_merged = ABSADataset2(args, tokenizer, dataset_list=[original_data,target_gene_data,augment_data]) 
        logger.info(f"LLM augmentation merged sample has {len(train_dataset_merged)}") 
        # show one sample to check the sanity of the code and the expected output
        logger.info(f"Here is an example (from dev set) under `{args.paradigm}` paradigm:") 
        ## 打印训练数据的格式范例
        for i in range(3):
            ## 输出三个当前任务下的input和target
            logger.info('Input : {}'.format(tokenizer.decode(train_dataset_merged[i]['source_ids'], skip_special_tokens=True)))
            logger.info('Output: {}'.format(tokenizer.decode(train_dataset_merged[i]['target_ids'], skip_special_tokens=True)))

        model.to(args.device)  ## 将模型送入GPU中
        llm_aug_train(args, tokenizer, model, train_dataset_merged, task=args.task, epochs=args.num_train_epochs, lr=args.learning_rate,
              bs=args.train_batch_size, save_ckpt=True)

    if args.do_eval:
        # special_tokens = tag_tokens  ## universal标记  
        # tokenizer.add_tokens(special_tokens)  ## 向词汇表中添加新的特殊标记，
        # # model.resize_token_embeddings(len(tokenizer))  ##并重新调整的嵌入大小

        # ## Tokens added into embedding: ['[none]', '<aspect>', '<sep>']
        # logger.info(f"Tokens added into embedding: {special_tokens}") 
        # ### Tokenizer len: 32103
        # logger.info(f"Tokenizer len: {len(tokenizer)}")

        # ## 将输出标签<aspect>进行编码
        # ## [none] is init by none
        # # <aspect> is init by aspect
        # if args.init_tag:  ###更新模型的标签的嵌入信息，english
        #     init_tag(args, tokenizer, model, tag_tokens) 
        eval_metric(args,aug_model,tokenizer,score_dir,aug_inference) 






if __name__ == '__main__':
    
    args = init_args()
    main(args)







