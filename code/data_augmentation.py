import logging

import openai
import re
import time
import random
import os
import tqdm

logger = logging.getLogger(__name__)

## 指定特定领域的
def Aug_data(target_gene_inputs,target_gene_outputs,domain,cross_domain=None):
    """
    target_gene_inputs : 目标域生成样本的句子
    target_gene_outputs : 目标域生成样本的标签
    example：
        inputs:<pos> bartender <opinion> SEASONAL
        outputs:- bartender is SEASONAL
    """
    target_inputs_outputs = list(zip(target_gene_inputs,target_gene_outputs))
    target_inputs_outputs = [sample[0] + "####" + sample[1] for sample in target_inputs_outputs]

    target_aug_inputs,target_aug_outputs = [],[]

    # 设置OpenAI API密钥和基本URL
    openai.api_key = "sk-Ei2xGVq4lsmmbqza7b0c739eA58c45Ac99EcF320F4798e13"
    openai.base_url = "https://api.vveai.com/v1/"
    openai.default_headers = {"x-foo": "true"}

    head_breadth = f"I want you to act as a Training Data Creator for Aspect Sentiment Triplet Extraction task. " \
                   "Your goal is to draw inspiration from the #Given Training Data# to create five new training data. " \
                   f"These new training data must be comments about {domain}. " \
                   "These new training data should cover a rich variety of linguistic patterns, three sentiment polarities (positive, negative, neutral), complex sentence structures, and potentially ambiguous cases. " \
                   + "Return directly the results without explanation、Note and id.\n#Given Training Data#:\n"
    tail_breadth = "#New Training Data#:\n"

    head_depth = "I want you to act as a advanced Training Data Rewriter for Aspect Sentiment Triplet Extraction task. " \
                 "Your goal is to draw inspiration from the #Given Training Data# to rewrite a more complex version of #Given Training Data#. " \
                 "You should increase the depth and breadth of #Given Training Data#. " \
                 "The number of examples in #Rewritten Training Data# should be consistent with #Given Training Data#. Return directly the results without explanation or Note.\n#Given Training Data#:\n"
    tail_depth = "#Rewritten Training Data#:\n"

    system_message = {
        "role": "system",
        "content": "You are an AI assistant that helps with text generation tasks according to question. "
                   "The format of the input tag is '<pos> a <opinion> o',"
                   "where <pos> represents positive emotion and can also be <neu> and <neg>, a represents "
                   "aspect words, <opinion> is a fixed format, and o represents the corresponding opinion word"
    }
    aug_data_dir = f"../augmentation/{cross_domain}/aug_data/"
    os.makedirs(os.path.dirname(aug_data_dir), exist_ok=True)
    saved_dir = os.path.join(aug_data_dir, "target_aug.txt")

    for j in tqdm.tqdm(range(500), desc='Generation Processing:'):
        selected_list = random.sample(target_inputs_outputs, 5)
        body = ""
        ## 随机选择5个样本作为示例
        for index, example in enumerate(selected_list):
            body = body + example + "\n"
        ## 深度和广度交替
        if j % 2 == 0:
            question = head_breadth + body + tail_breadth
        else:
            question = head_depth + body + tail_depth
        print("\n",question)
        # gpt-3.5-turbo
        completion = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                system_message,
                {"role": "user", "content": question}
            ],
            temperature=1.2,
            max_tokens=3000,
        )
        results = completion.choices[0].message.content.split("\n")
        for sample in results:
            try:
                input_,output = sample.split("####")
                input_,output = input_.strip(),output.strip()
                extract = re.findall(r'\d+\.\s*(.*)', input_)
                if extract:
                    input_ = extract[0]
                target_aug_inputs.append(input_)
                target_aug_outputs.append(output)

                ##保存文件
                with open(saved_dir, 'a+', encoding='utf-8') as f:
                    new_sample = f"{input_}" + "####" + f"{output}" + "\n"
                    print("\nnew sample:",new_sample)
                    # print(completion.choices[0].message.content.split("\n"))
                    f.write(new_sample)
            except:
                continue
        time.sleep(random.randint(30, 50))
    return target_aug_inputs,target_aug_outputs


def load_txt(data_path):
    inputs,outputs = [],[]
    data = open(data_path,'r',encoding='utf-8-sig').readlines()
    data = [d.split("+ ' #### ' +") for d in data]
    for d in data:
        inputs.append(d[0].strip())
        outputs.append(d[1].strip())
    return inputs,outputs


if __name__ == '__main__':
    cross_domain = "laptop16_mine-rest14_mine"
    domain = "restaurant"     ###[restaurant，laptop]
    inputs,outputs = load_txt(f"../outputs/aste/cross_domain/2024-12-19_01-57-run_aste/seed-42/{cross_domain}/inference/target_gene_filtered.txt")
    aug_inputs,aug_outputs = Aug_data(inputs,outputs,domain,cross_domain)

