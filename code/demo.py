
import logging
import random
import re
import os

from torch.utils.data import Dataset
from utils import load_json,load_line_json
from utils.quad import make_quads_seq
from constants import *

logger = logging.getLogger(__name__)

senttag2word = {'POS': 'positive', 'NEG': 'negative', 'NEU': 'neutral'}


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

def get_uabsa_universal(data_path):
    # data_path = f"{args.data_dir}/{data_type_file}.txt"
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
                else:  ## 如果长度大于1
                    start_idx, end_idx = tri[0][0], tri[0][-1]
                    aspect = ' '.join(sents[i][start_idx: end_idx+1])
                polarity = senttag2word[tag]
                target_strs.append(f"{aspect} | {polarity}")
            targets.append("["+ " ; ".join(target_strs) + "]")
    return inputs,targets




#
if __name__ == '__main__':
    inputs,targets = get_uabsa_universal('train.txt')
    print(inputs)
    print(targets)
