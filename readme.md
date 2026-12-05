# DAPO

This repo contains the data and code for our paper "Cross-domain Aspect Sentiment Triplet Extraction Based on Generative Data Augmentation and Pseudo-label Optimization"(DAPO) in PKADD 2026.

## Abstract
Cross-domain aspect sentiment triplet extraction (CD-ASTE) aims to extract sentiment triplets from unlabeled target domains by transferring knowledge from labeled source domains. However, existing CD-ASTE methods still suffer from insufficient augmented samples and semantic misalignment in pseudo-labels. To address these issues, we propose a multi-stage CD-ASTE framework that integrates extraction and generation tasks. Specifically, we employ paraphrasing-based augmentation to generate diverse target-domain texts to alleviate data sparsity. In addition, we introduce a pseudo-label optimization mechanism to filter noisy pseudo-labels and reduce semantic errors, effectively mitigating error propagation. By combining multi-stage augmentation and pseudo-label filtering, our approach fully exploits unlabeled target-domain data and enhances cross-domain transferability. Experiments on six cross-domain settings show that our model achieves new state-of-the-art (SOTA) performance compared to strong baselines.

**Keywords:** Pseudo-label Optimization, Data Augmentation, Aspect Sentiment Triplet Extraction, Data Sparsity, Cross-domain

## Link
Code：https://github.com/Jeoland/DAPO <br>
Paper：https://link.springer.com/chapter/10.1007/978-981-92-1300-9_8

## Model Description
![](./figure/DAPO.png)
First, we use pseudo-labeled target-domain samples as additional training resources.We further employ a paraphrasing model4 to generate diverse samples and reduce data sparsity. Second, inspired by generative scoring methods, we design a pseudo-label optimizer (PLO) that treats pseudo-labels as conditional sequences and calculates likelihood-based match scores. Unlike confidence-based filtering, this generative approach provides fine-grained evaluation and effectively mitigates error propagation from noisy pseudo-labels.

## Requirements

This repo is developed using the following packages:
- transformers==4.18.0
- sentencepiece==0.1.96
- pytorch_lightning==0.8.1
- editdistance==0.6.0
- scikit-learn==0.24.2
- numpy==1.22.3
- tqdm==4.64.0
- spacy==3.7.4
- sentencepiece
- rouge sacrebleu

## Code Sturcture
* `constants.py`：包含常量变量
* `data_utils.py`：包含用于为生成式模型准备输入和输出的数据处理代码
* `eval_utils.py`：包含用于提取情感要素并计算评估指标的代码
* `main.py`：包含主函数的实现代码
* `model_utils.py`：包含模型初始化相关代码
* `preprocess.py`：包含针对不同任务的数据预处理代码（ATE 和 UABSA 使用相同的数据）
* `run_utils.py`：包含训练相关代码，其中 **data_gene()** 是该仓库的核心方法
* `setup.py`：包含配置相关代码，例如参数解析（args parsing）
* `scorer.py`：包含伪标签优化（PLO）的相关实现代码
* `train_filter_scorer.py`：包含用于训练伪标签优化（PLO）模块的代码



## Usage
我们的项目需要完成以下几个步骤才能复现

- **Step 1 预训练模型下载，作为模型的`backbone`**
    - 在根目录新建路径`model`,在路径`augmentation`下新建`parapharse`路径
    - 在[Huggingface](https://huggingface.co/)上下载预训练模型[t5-base](https://huggingface.co/google-t5/t5-base)和[chatgpt_paraphraser_on_T5_base](https://huggingface.co/humarin/chatgpt_paraphraser_on_T5_base)，分别放置`model`和`paraphrase`中
    - `t5-base`作为整个模型和`PLO`的`backbone`，`chatgpt_paraphraser_on_T5_base`作为`PTA`的`backbone`  
    
- **Step 2 目标域释义增强增强（PTA）**
    - 进入`augmentation`中，修改并运行`paraphrasing.py`，需要对`data`中四个目标域进行增强
    - 增强后的目标域用于后续伪标签的抽取

- **Step 3 运行PLE、PLO和TSR**
    ```
    cd code
    bash ../scripts/run_aste.sh
    ```
    - `setup.py`中的`score_train`和`score_filter`分别用于控制`PLO`的训练和过滤

## Note
- 本项目的部分路径需要根据实际修改，同时有些文件（例如`llm_aug.py`、`data_augmentation.py`）并不起作用，请读者注意。

