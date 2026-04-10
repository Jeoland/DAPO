# This file contains all data loading and transformation functions
import logging
import random
import re
import os

from torch.utils.data import Dataset
from utils import load_json,load_line_json
from constants import *
from fluency_scorer import FluencyScorer 

logger = logging.getLogger(__name__)

senttag2word = {'POS': 'positive', 'NEG': 'negative', 'NEU': 'neutral'}


### 将生成模型的输入（特定格式的情感元素）进行筛选，筛选掉不满足格式的和空的
def filter_invalid(inputs, outputs):
    new_inputs, new_outputs = [], []
    rm_num = 0
    for idx in range(len(inputs)):
        valid = True
        aps = re.findall(r"(<\w+>)(.*?)(?=<\w+>|$)", outputs[idx])
        for ap in aps:
            for ele in ap:
                # some element is missing
                if len(ele) == 0:
                    valid = False
                    break
            if valid is False:
                break
        if valid:
            new_inputs.append(inputs[idx])
            new_outputs.append(outputs[idx])
        else:
            rm_num += 1
            logger.info(f"Output is invalid: {outputs[idx]}")
    logger.info(f"Filterd out {rm_num} invalid samples")
    return new_inputs, new_outputs

##过滤掉none的
def filter_none(inputs, outputs, ratio=0):
    if ratio > 0:
        new_inputs = []
        new_outputs = []
        rm_num = 0
        none_num = 0
        import random
        for idx in range(len(inputs)):
            if outputs[idx].strip() == NONE_TOKEN:
                none_num += 1
                if random.random() < ratio:  ## 随即删除，并不是删除所有
                    rm_num += 1
                    continue
            new_inputs.append(inputs[idx])
            new_outputs.append(outputs[idx])
        logger.info(f"Filtered out {rm_num} [none] samples out of {none_num} [none]")
        return new_inputs, new_outputs
    else:
        return inputs, outputs

### 数据标准化，
def normalize_augment(args, inputs, outputs):
    new_inputs = []
    new_outputs = []
    rm_num = 0
    for idx in range(len(inputs)):
        # rm added random word
        if args.data_gene_none_word_num > 0 and NONE_TOKEN in outputs[idx]:
            if args.task in ["uabsa", "ate"]:    ##二元组任务
                # just keep none token
                outputs[idx] = NONE_TOKEN      ##直接替换成None
        new_inputs.append(inputs[idx])
        new_outputs.append(outputs[idx])
    return new_inputs, new_outputs


### 读取最原始的文件，获取分词的sentence和元组的label 
def read_line_examples_from_file(data_path):
    """
    Read data from file, each line is: sent####labels
    Return List[List[word]], List[Tuple]
    The keyboard is too slick .####[([1], [4], 'NEG')] 
    """
    sents, labels = [], []
    with open(data_path, 'r', encoding='UTF-8') as fp:
        words, labels = [], []
        for line in fp:
            line = line.strip()
            if line != '':
                words, tuples = line.split('####')
                sents.append(words.split())
                labels.append(eval(tuples))
    logger.info(f"{data_path.split('/')[-1]}\tTotal examples = {len(sents)} ")
    return sents, labels


## 将原始的训练集中json数据变成<>格式，用于扩充对比数据集来进行训练
def make_quads_seq(example):
    senti_dict = {"positive":"<pos>","negative":"<neg>","neutral":"<neu>"}
    quads_seq = []
    ## "quads": ["place","not any longer","restaurant general","negative"]
    for aspect, opinion, category, sentiment in example['quads']:

        if aspect == 'NULL':
            aspect = 'none'
        if opinion == 'NULL':
            opinion = 'none'

        # quad_seq = ' | '.join([category, sentiment, aspect, opinion])
        quad_seq = f"{senti_dict[sentiment]} {aspect} <opinion> {opinion}"
        quads_seq.append(quad_seq)
    ##c1 | s1 | a1 | o1 ; · · · ; cn | sn | an | on
    return ' '.join(quads_seq)


###数据加载，并将其进行编码，用汉语模型的训练
class ABSADataset(Dataset):
    def __init__(self, args, tokenizer, inputs=None, targets=None, dataset_list=None, name=None,flu_filter=False):
        self.args = args
        self.tokenizer = tokenizer
        self.inputs, self.targets = inputs or [], targets or []
        self.inputs_tensor_list, self.targets_tensor_list = [], []
        self.name = name or []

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
            ### 将源域数据和生成的数据合并，用于最后整个模型的评估训练
            processed_path = f"{d.args.data_dir}/{'+'.join(self.name)}_merged_processed.txt"

            ## 流利性分数过滤
            flu_scorer = FluencyScorer("../model/parrot_fluency_model/")
            ## 计算分数
            fluency = flu_scorer.compute_flu(self.inputs,bz=50,progress_bar=False)
            condition = [True if i > 0.7 else False for i in fluency]

            ##分别对inputs和targets进行过滤
            if flu_filter:
                logger.info(f"{processed_path} is working fluency scorer filtering....")
                self.inputs = [self.inputs[i] for i in range(len(condition)) if condition[i]]
                self.targets = [self.targets[i] for i in range(len(condition)) if condition[i]] 
                self.max_len = args.max_seq_length 
                self.inputs_tensor_list, self.targets_tensor_list = self.encode(self.inputs, self.targets)

            with open(processed_path, "w",encoding='utf-8-sig') as f: 
                for i in range(len(self.inputs)):
                    f.write(f"{self.inputs[i]} ===> {self.targets[i]}\n") 
            ## ['train_ate', 'target_gene_aug'] is merged.
            logger.info(f"{self.name} is merged.")
            logger.info(f"{processed_path} is written.") 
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


### 从文件中获取句子列表，只要句子
def get_inputs(args, data_type_file="train"):
    """
        train_inputs: ["hi", "I love apples."],
    """
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    inputs, _ = read_line_examples_from_file(data_path)
    inputs = [" ".join(i) for i in inputs]
    return inputs


### (a,o)  text
def prepare_uabsa_gene(args, data_type_file="train"):
    """
        input:  I love apple.
        target: <pos> apple <opinion> love
    """
    inputs, targets = prepare_uabsa_universal(args, data_type_file=data_type_file)
    ## labels ==> texts
    labels, texts = targets, inputs
    for idx in range(len(labels)):
        # add random tokens for None
        if NONE_TOKEN in labels[idx]:
            words = texts[idx].split()
            sample_num = min(len(words), args.data_gene_none_word_num)     ##随机取句子中的一个元素和[none]组合
            random_words = " ".join(random.sample(words, sample_num))
            labels[idx] += " " + random_words
    return labels, texts


### 从跨领域的任务中及逆行读取
def prepare_uabsa_extraction(args, data_type_file="train"):
    """
    input : this camera is worth every penny , and i highly recommend it !####[([1], 'POS')]
    return : [setence,..]  ["( a,p);(a,p)","();()"...]
    """
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    sents, labels = read_line_examples_from_file(data_path)
    inputs = [" ".join(s) for s in sents]

    targets = []
    for i, label in enumerate(labels):
        if label == []:
            targets.append('None')   ##如果该sentence没有任何情感标签
        else:
            all_tri = []
            for tri in label:   #@([1], 'POS')
                # single aspect
                if len(tri[0]) == 1:
                    a = sents[i][tri[0][0]]
                else:
                    start_idx, end_idx = tri[0][0], tri[0][-1]
                    a = ' '.join(sents[i][start_idx:end_idx+1])
                c = TAG_TO_WORD[tri[1]]  ## 方面词极性
                all_tri.append((a, c))
            label_strs = ['( '+' , '.join(l)+' )' for l in all_tri]
            targets.append(' ; '.join(label_strs))
    return inputs, targets



### 将原始文件输出为带有标签格式
"""
iuput:sentence
targets:<pos> aspect
"""
def prepare_uabsa_universal(args, data_type_file="train"):
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    sents, labels = read_line_examples_from_file(data_path)
    inputs = [" ".join(s) for s in sents]

    targets = []
    for i, label in enumerate(labels):
        if label == []:
            targets.append(f"{NONE_TOKEN}")
        else:
            target_str = ""
            for tri in label:
                tag = tri[1]
                if len(tri[0]) == 1:
                    aspect = sents[i][tri[0][0]]
                else:
                    start_idx, end_idx = tri[0][0], tri[0][-1]
                    aspect = ' '.join(sents[i][start_idx: end_idx+1])
                tag_token = TAG_TO_SPECIAL[tag][0]
                target_str += f" {tag_token} {aspect}"
            targets.append(target_str)

    return inputs, targets

"""
新增1 - UABSA 提取任务, 
将Set up was easy .####[([0, 1], 'POS')] 变成 Set up was easy.  [set up | positive;]
"""
def get_uabsa_universal(args,data_type_file):
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    sents, labels = read_line_examples_from_file(data_path)
    inputs = [" ".join(s) for s in sents]    ## 变成连续的句子

    targets = []  # 用于存放每一个句子的情感标签
    for i, label in enumerate(labels):
        if label == []:    ## 如果没有任何情感，则用[none]表示
            targets.append(f"{NONE_TOKEN}")
        else:
            target_strs = []
            for tri in label:  ##tri表示一个元组
                tag = tri[1]
                if len(tri[0]) == 1:  #如果方面词的长度为1
                    aspect = sents[i][tri[0][0]]   #直接获取
                else:       ##如果长度大于1
                    start_idx, end_idx = tri[0][0], tri[0][-1]
                    aspect = ' '.join(sents[i][start_idx: end_idx+1])
                polarity = senttag2word[tag]
                target_strs.append(f"{aspect} | {polarity}")
            targets.append("["+ " ; ".join(target_strs) + "]")
    return inputs,targets


"""
新增2 - UABSA, 生成任务，相当于get_uabsa_universal()的逆向过程
[none] It ===> It was pretty inexpensive too .
"""
def get_uabsa_gene(args,data_type_file='train'):
    ## 获取text和label
    inputs,targets = get_uabsa_universal(args,data_type_file)
    labels,texts = targets,inputs
    for idx in range(len(labels)):
       if '[none]' in labels[idx]:  ## 如果
            words = texts[idx].split()
            sample_num = min(len(words), args.data_gene_none_word_num)     ##随机取句子中的一个元素和[none]组合
            random_words = " ".join(random.sample(words, sample_num))
            labels[idx] += " " + random_words
    return labels, texts



### 将句子抽取方面词aspect
def prepare_ate_extraction(args, data_type_file="train"):
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    sents, labels = read_line_examples_from_file(data_path)
    inputs = [" ".join(s) for s in sents]

    targets = []
    for i, label in enumerate(labels):
        if label == []:
            targets.append('None')
        else:
            all_tri = []
            for tri in label:
                # single aspect
                if len(tri[0]) == 1:
                    a = sents[i][tri[0][0]]
                else:
                    start_idx, end_idx = tri[0][0], tri[0][-1]
                    a = ' '.join(sents[i][start_idx:end_idx+1])
                all_tri.append(a)
            label_strs = [f"( {l} )" for l in all_tri]
            targets.append(' ; '.join(label_strs))
    return inputs, targets


## 将方面词前面加上标签<aspect>，和prepare_uy

def prepare_ate_universal(args, data_type_file="train"):
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    sents, labels = read_line_examples_from_file(data_path)
    inputs = [" ".join(s) for s in sents]

    targets = []
    for i, label in enumerate(labels):
        if label == []:
            targets.append(f"{NONE_TOKEN}")
        else:
            target_str = ""
            for tri in label:
                tag = tri[1]
                if len(tri[0]) == 1:
                    aspect = sents[i][tri[0][0]]
                else:
                    start_idx, end_idx = tri[0][0], tri[0][-1]
                    aspect = ' '.join(sents[i][start_idx: end_idx+1])
                tag_token = ASPECT_TOKEN
                target_str += f" {tag_token} {aspect}"
            targets.append(target_str)

    return inputs, targets


def prepare_ate_gene(args, data_type_file):
    # just change order
    texts, labels = prepare_ate_universal(args, data_type_file=data_type_file)
    # add a random word to NONE
    for idx in range(len(labels)):
        if NONE_TOKEN in labels[idx]:
            words = texts[idx].split()
            sample_num = min(len(words), args.data_gene_none_word_num)
            random_words = " ".join(random.sample(words, sample_num))
            labels[idx] += " " + random_words
    return labels, texts


def prepare_aste_extraction(args, data_type_file="train"):
    """
    input : The keyboard is too slick .####[([1], [4], 'NEG')]
    return : "( a1 ,o1 p1) ; (a2,o2,p2)"
    """
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    sents, labels = read_line_examples_from_file(data_path)
    inputs = [" ".join(s) for s in sents]

    targets = []
    for i, label in enumerate(labels):
        all_tri = []
        for tri in label:
            if len(tri[0]) == 1:
                a = sents[i][tri[0][0]]
            else:
                start_idx, end_idx = tri[0][0], tri[0][-1]
                a = ' '.join(sents[i][start_idx:end_idx+1])
            if len(tri[1]) == 1:
                b = sents[i][tri[1][0]]
            else:
                start_idx, end_idx = tri[1][0], tri[1][-1]
                b = ' '.join(sents[i][start_idx:end_idx+1])
            c = senttag2word[tri[2]]
            all_tri.append((a, b, c))
        label_strs = ['( '+' , '.join(l)+' )' for l in all_tri]
        targets.append(' ; '.join(label_strs))
    return inputs, targets


## 类似的，读取抑郁症的的句子和三元组
def prepare_aste_extraction_depression(args, data_type_file="train"):
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    data_dep = open(data_path,'r').readlines()
    inputs,targets = [],[]
    for sample in data_dep:
        sent,triplet = sample.split("####")
        inputs.append(sent.strip())
        targets.append(triplet.strip())
    return inputs,targets



def prepare_aste_universal(args, data_type_file="train"):
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    if "txt" in data_type_file:
        data_path = f"{args.data_dir}/{data_type_file}"
    sents, labels = read_line_examples_from_file(data_path)
    inputs = [" ".join(s) for s in sents]

    targets = []
    for i, label in enumerate(labels): 
        all_tri = []
        target_str = "" 
        for tri in label: 
            # print(tri)  
            if len(tri[0]) == 1:
                aspect = sents[i][tri[0][0]]
            else:
                start_idx, end_idx = tri[0][0], tri[0][-1]
                aspect = ' '.join(sents[i][start_idx:end_idx+1])
            if len(tri[1]) == 1:
                opinion = sents[i][tri[1][0]]
            else:
                start_idx, end_idx = tri[1][0], tri[1][-1]
                opinion = ' '.join(sents[i][start_idx:end_idx+1])
            senti_token = TAG_TO_SPECIAL[tri[2]][0]
            target_str += f" {senti_token} {aspect} {OPINION_TOKEN} {opinion}"
        targets.append(target_str.strip())
    return inputs, targets
    
## 将三元组变成带有<>的格式
def prepare_aste_universal_depression(args, data_type_file="train"):
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    data_dep = open(data_path, 'r').readlines()
    inputs, targets = [], []
    for sample in data_dep:
        target_str = ""
        sent, triplet = sample.split("####")
        inputs.append(sent.strip())
        ### 将三元组转换成
        for aspect,opinion,sentiment in eval(triplet):
            target_str += f" {TAG_TO_SPECIAL[sentiment][0]} {aspect} {OPINION_TOKEN} {opinion}"
        targets.append(target_str.strip())
    return inputs, targets


def prepare_aste_gene(args, data_type_file):
    # just change order, since there is no none

    targets, inputs = prepare_aste_universal(args, data_type_file=data_type_file)
    return inputs, targets

##输出抑郁症数据生成
def prepare_aste_gene_depression(args, data_type_file):
    # just change order, since there is no none

    targets, inputs = prepare_aste_universal_depression(args, data_type_file=data_type_file)
    return inputs, targets

def prepare_aope_extraction(args, data_type_file="train"):
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    sents, labels = read_line_examples_from_file(data_path)
    inputs = [" ".join(s) for s in sents]

    targets = []
    for i, label in enumerate(labels):
        all_tri = []
        for tri in label:
            if len(tri[0]) == 1:
                a = sents[i][tri[0][0]]
            else:
                start_idx, end_idx = tri[0][0], tri[0][-1]
                a = ' '.join(sents[i][start_idx:end_idx+1])
            if len(tri[1]) == 1:
                b = sents[i][tri[1][0]]
            else:
                start_idx, end_idx = tri[1][0], tri[1][-1]
                b = ' '.join(sents[i][start_idx:end_idx+1])
            all_tri.append((a, b))
        label_strs = ['( '+' , '.join(l)+' )' for l in all_tri]
        targets.append(' ; '.join(label_strs))

    return inputs, targets


def prepare_aope_universal(args, data_type_file="train"):
    data_path = f"{args.data_dir}/{data_type_file}.txt"
    sents, labels = read_line_examples_from_file(data_path)
    inputs = [" ".join(s) for s in sents]

    targets = []
    for i, label in enumerate(labels):
        all_tri = []
        target_str = ""
        for tri in label:
            if len(tri[0]) == 1:
                a = sents[i][tri[0][0]]
            else:
                start_idx, end_idx = tri[0][0], tri[0][-1]
                a = ' '.join(sents[i][start_idx:end_idx+1])
            if len(tri[1]) == 1:
                b = sents[i][tri[1][0]]
            else:
                start_idx, end_idx = tri[1][0], tri[1][-1]
                b = ' '.join(sents[i][start_idx:end_idx+1])
            target_str += f" {ASPECT_TOKEN} {a} {OPINION_TOKEN} {b}"
        targets.append(target_str.strip())
    return inputs, targets


def prepare_aope_gene(args, data_type_file):
    # just change order
    targets, inputs = prepare_aope_universal(args, data_type_file=data_type_file)
    return inputs, targets


### 获取生成模型的训练集
def get_generation_inputs_and_targets(args, task, data_type):
    print("当前传入的文件类型:",data_type)
    ## 检查任务类型，四个情感分析任务的生成阶段
    if task not in ["gene_ate", "gene_uabsa", "gene_aope", "gene_aste"]:
        raise NotImplementedError(f"Task {task} is not supported.")
        
    data_type = "train.txt"
    
    if data_type == "train.txt":
        ### 表示四个生成任务训练集的输入和输出
        prepare_fn = {
            "gene_ate": prepare_ate_gene,
            "gene_uabsa": prepare_uabsa_gene,
            # "gene_uabsa": get_uabsa_gene,
            "gene_aope": prepare_aope_gene,
            "gene_aste": prepare_aste_gene,
        }[task]
        ## inputs target分别表示<标签> 生成的句子
        inputs, targets = prepare_fn(args, data_type_file="train.txt")
    else:
        raise NotImplementedError(f"Data type {data_type} is not supported.")

    return inputs, targets

### 和get_gene_inputs_and_targets类似，获取指定任务task的句子和标签
## 但是提取包括提取具体的情感词（extraction）和提取带有<>标签的情感词（extraction_universal）
def get_extraction_inputs_and_targets(args, task, data_type):
    task_mapping = {
        ## 根据任务task的值进行获取
        "ate": {"extraction": prepare_ate_extraction, "extraction-universal": prepare_ate_universal},
        "extract_ate": {"extraction": prepare_ate_extraction, "extraction-universal": prepare_ate_universal},

        "uabsa": {"extraction": prepare_uabsa_extraction, "extraction-universal": prepare_uabsa_universal},
        # "uabsa": {"extraction": prepare_uabsa_extraction, "extraction-universal": get_uabsa_universal},
        "extract_uabsa": {"extraction": prepare_uabsa_extraction, "extraction-universal": prepare_uabsa_universal},
        # "extract_uabsa": {"extraction": prepare_uabsa_extraction, "extraction-universal": get_uabsa_universal},

        "aope": {"extraction": prepare_uabsa_extraction, "extraction-universal": prepare_uabsa_universal},
        "extract_aope": {"extraction": prepare_uabsa_extraction, "extraction-universal": prepare_uabsa_universal},

        "aste": {"extraction": prepare_aste_extraction, "extraction-universal": prepare_aste_universal},
        "extract_aste": {"extraction": prepare_aste_extraction, "extraction-universal": prepare_aste_universal},
    }

    if task not in task_mapping:
        raise NotImplementedError

    if args.paradigm not in task_mapping[task]:
        raise NotImplementedError

    inputs, targets = task_mapping[task][args.paradigm](args, data_type_file=data_type)

    return inputs, targets

"""
将前面get_generation_inputs_and_targets和get_extraction_inputs_and_targets
根据不同任务（提取和生成）来获取对应任务的所需数据，并保存至跨领域对文件夹中备用
对于提取任务（经过过滤）和生成任务，情感分析任务 获取输入和输出
"""
def get_inputs_and_targets(args, task, data_type):

    is_gene = True if "gene" in task else False
    if is_gene:
        inputs, targets = get_generation_inputs_and_targets(args, task, data_type)
    else:   ##提取任务
        inputs, targets = get_extraction_inputs_and_targets(args, task, data_type)
        if data_type == "train" and task in ["extract_ate", "extract_uabsa"]:
            # 如果是ate和uabsa任务的提取训练，则需要过滤为空的
            # need to filter out too much none, encourage more pairs to be detected
            inputs, targets = filter_none(inputs, targets, args.data_gene_extract_none_remove_ratio)

    # rm label to prevent potential leakage
    if data_type == "target-unlabel":
        targets = ["Label removed." for t in targets]
        logger.info("Removed label for target-unlabel.")
    ###  ../outputs/ate/cross_domain/0909_0119-run_ate/seed-42/laptop-service/data/dev_ate_processed.txt is written.
    path = f"{args.data_dir}/{data_type}_{task}_processed.txt"  ##如果是生成任务，需要移除标签
    save_inputs_and_targets(path, inputs, targets)

    return inputs, targets


## 保存用于训练（提取和生成）数据格式：input ===> output 
def save_inputs_and_targets(path, inputs, targets):
    with open(path, "w",encoding='utf-8') as f: 
        for i in range(len(inputs)):  
            f.write(f"{inputs[i]} ===> {targets[i]}\n") 
    logger.info(f"{path} is written.") 



## 得到最终编码后的数据集格式
def get_dataset(args, task, data_type, tokenizer):
    ## 根据指定任务获取对应的（句子，标签）或者（标签,句子）
    inputs, targets = get_inputs_and_targets(args, task, data_type)


    ## 将输入和输出转换成编码
    dataset = ABSADataset(args, tokenizer, inputs=inputs, targets=targets, name=f"{data_type}_{task}")
    return dataset
    


def get_dataset2(args, task, data_type, tokenizer):
    ## 根据指定任务获取对应的（句子，标签）或者（标签,句子）
    inputs, targets = get_inputs_and_targets(args, task, data_type)

    """如果使用不同源域数量训练"""
    if args.source_nums:
        nums = int(args.source_nums * len(inputs))
        print(f"用于模型训练的源域数据的比例为：{args.source_nums}, 数量为：{nums}")
        inputs,targets = inputs[:nums],targets[:nums]

    ## 将输入和输出转换成编码
    dataset = ABSADataset(args, tokenizer, inputs=inputs, targets=targets, name=f"{data_type}_{task}")
    return dataset


### 用于获取抑郁症数据集,用于伪标签的抽取，直接prepare_aste_universal_depression获取句子和带有<>的三元组
def get_dataset_depression(args, task, data_type, tokenizer):
    ## 根据指定任务获取对应的（句子，带<>标签）或者（带<>标签,句子）
    inputs, targets = prepare_aste_universal_depression(args, data_type_file=data_type)

    ## 将需要抽取的目标域数据转换成无标签数据并保存，然后使用ABSADataset转换成编码
    if data_type == "target-unlabel":
        targets = ["Label removed." for t in targets]
        logger.info("Removed label for target-unlabel.")
    ###  ../outputs/ate/cross_domain/0909_0119-run_ate/seed-42/laptop-service/data/dev_ate_processed.txt is written.
    path = f"{args.data_dir}/{data_type}_{task}_processed.txt"      
    save_inputs_and_targets(path, inputs, targets)
    ## 将输入和输出转换成编码
    dataset = ABSADataset(args, tokenizer, inputs=inputs, targets=targets, name=f"{data_type}_{task}")
    return dataset