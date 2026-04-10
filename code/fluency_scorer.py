from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
import torch.nn.functional as F
from tqdm import trange


def tgenerate_batch(examples, bz):
    # 100//10+0 = 10
    # 101//10+1 = 11
    n_batch = len(examples) // bz + int(len(examples) % bz > 0)
    for i in trange(n_batch):
        yield examples[i*bz: (i+1)*bz]


def generate_batch(examples, bz):
    # 100//10+0 = 10
    # 101//10+1 = 11
    n_batch = len(examples) // bz + int(len(examples) % bz > 0)
    for i in range(n_batch):
        yield examples[i*bz: (i+1)*bz]


class FluencyScorer:
    def __init__(self, model_name_or_path='prithivida/parrot_fluency_model'):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, num_labels=2
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        self.model.cuda()

    def compute_flu(self, candidates, bz=16, progress_bar=True):
        scores = []

        iterator = (tgenerate_batch(candidates, bz=bz)
                    if progress_bar else generate_batch(candidates, bz=bz))

        for text in iterator:

            kwargs = {
                'padding': 'max_length',
                'return_tensors': 'pt',
                'truncation': True,
                'max_length': 128,
                'text': ['Sentence: ' + t for t in text],
            }

            encodings = self.tokenizer(**kwargs).to('cuda')
            self.model.eval()
            predictions = self.model(**encodings)[0]
            predictions = F.softmax(predictions, dim=-1)

            # LABEL_0 = Bad Fluency, LABEL_1 = Good Fluency
            for score in predictions[:, 1].detach().cpu().numpy():
                scores.append(score)

        return scores


## 对生成的句子进行评分
def filter_sents(data_path):
    data = open(data_path, 'r', encoding='utf-8').readlines()
    sents = []
    for line in data:
        sents.append(line.split("===>")[0].strip())
    return sents


if __name__ == '__main__':

    flu_scorer = FluencyScorer("../model/parrot_fluency_model/")
    data_path = 'train_aste+target_gene_aug_merged_processed.txt'
    sents = filter_sents(data_path)
    flu = flu_scorer.compute_flu(sents, bz=100, progress_bar=False)
    print(flu)  ##[0.9304335]
