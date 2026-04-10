
from collections import Counter,defaultdict

from numpy import sort
from sklearn.model_selection import train_test_split
import json
import openai
import tqdm
import os

senti_dict = {"positive":"<pos>","negative":"<neg>","neutral":"<neu>","favorable":"<pos>","netural":"<neu>"}



def make_bgca_format(label):
    print(label)
    if label:
        format_ = ""
        if ";" in label:   ##表示多组标签
            ## 划分多组标签和划分单个标签
            labels = [l.split("|") for l in label.split(";")]
            # labels = [i.strip() for lab in labels for i in lab]
            # print(labels)
            for lab in labels:
                # print(lab)
                if len(lab) != 4:
                    continue
                asp_cate, seti, asp, op = [i.strip() for i in lab]
                # print(asp_cate,seti,asp,op)
                format_ += f" {senti_dict[seti]} {asp} <opinion> {op}"
        else:
            try:
                asp_cate, seti, asp, op = [l.strip() for l in label.split("|")]
                format_ = f" {senti_dict[seti]} {asp} <opinion> {op}"
            except:
                pass
        return format_
    else:
        return label


"""
将 [a | o | c | s] --> <polarity> aspect <opinion> o <category> c
用于训练伪标签打分器,先暂时使用三元组
"laptop | fine | laptop general | positive" --> <pos> laptop <opinion> fine
"""
def gas2bgca(dataset,datatype):
    with open(f"./{dataset}/{datatype}.json",'r',encoding='utf-8-sig')as file:
        data = json.load(file)
    result = []
    for sentence in data:
        new_quads = []
        # print(len(sentence.keys()))
        # print(sentence)
        # s,q,p,c = list(sentence.keys())[-4:]
        # print(key)
        for label in sentence['quad_preds']:
            format_ = make_bgca_format(label)
            new_quads.append(format_)
        # print(new_quads)
        d = {"sentence":sentence['sentence'],
                "quad_seq":new_quads,
                "perfered_option":int(sentence["perfered_option"])
             }
        if "quad_human" in sentence:
            d["quad_human"] = make_bgca_format(sentence["quad_human"])
        result.append(d)

    ## 对Result进行7:3划分，分别用于训练和测试验证
    # train_data, test_data = train_test_split(result, test_size=0.3, random_state=42)
    saved_dir = f"{dataset}_mine/{datatype}.json"
    os.makedirs(os.path.dirname(saved_dir), exist_ok=True)
    with open(saved_dir,'w',encoding='utf-8-sig')as file:
        json.dump(result,file,ensure_ascii=False, indent=4)


if __name__ == '__main__':
    datasets = 'acos/laptop16'
    datatype = 'test'
    gas2bgca(datasets,datatype)