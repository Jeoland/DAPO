
import logging

import torch
from transformers import T5ForConditionalGeneration
from constants import *
import torch.nn.functional as F
logger = logging.getLogger(__name__)

### 对于不同的任务，按照不同的范式来输出不同格式的数据
def prepare_constrained_tokens(tokenizer, task, paradigm):
    special_tokens = [tokenizer.eos_token]    # add end token
    if task == "uabsa":
        if paradigm == "annotation":
            # note space will affect tokenization, make sure the special tokens align with processed method considering space
            special_tokens += ["[a|negative]", "[a|positive]", "[a|neutral]"]
        elif paradigm == "extraction":
            # (service, positive); (resturant, positive)
            special_tokens += ["( a , neutral ) ; ( a , negative ) ; ( a , positive ) "]
            special_tokens += ["None"]
        elif paradigm == "extraction-universal":
            special_tokens += [i[0] for i in TAG_TO_SPECIAL.values()]
            special_tokens += [NONE_TOKEN]
        else:
            raise NotImplementedError
    elif task == "ate":
        if paradigm == "annotation":
            special_tokens += ["[aspect]"]
        elif paradigm == "extraction":
            # (service, positive); (resturant, positive)
            special_tokens += ["( a ) ; ( a ) ;"]
            special_tokens += ["None"]
        elif paradigm == "extraction-universal":
            special_tokens += [ASPECT_TOKEN]
            special_tokens += [NONE_TOKEN]
        else:
            raise NotImplementedError
    elif task == "aste":
        if paradigm == "extraction-universal":
            special_tokens += [i[0] for i in TAG_TO_SPECIAL.values()]
            special_tokens += [OPINION_TOKEN]
        elif paradigm == "extraction":
            special_tokens += ["( a , a , negative ) ; ( a , a , neutral ) ; ( a , a , positive )"]
        else:
            raise NotImplementedError
    elif task == "aope":
        if paradigm == "extraction-universal":
            special_tokens += [ASPECT_TOKEN, OPINION_TOKEN, SEP_TOKEN]
        elif paradigm == "extraction":
            special_tokens += ["( a , a ) ; ( a , a )"]
        else:
            raise NotImplementedError
    else:
        raise NotImplementedError
    return special_tokens

## 对于不同的任务，输出不同格式的标签
def prepare_tag_tokens(args):
    tag_tokens = []
    if args.task == "uabsa":
        if "extraction-universal" in args.paradigm:
            tag_tokens += [i[0] for i in TAG_TO_SPECIAL.values()]
            tag_tokens += [NONE_TOKEN]
        if args.data_gene:
            tag_tokens += [j for i in TAG_TO_SPECIAL.values() for j in i]
            tag_tokens += [ASPECT_TOKEN, OPINION_TOKEN, EMPTY_TOKEN, SEP_TOKEN]
    elif args.task == "ate":
        if args.paradigm == "extraction-universal":
            tag_tokens += [ASPECT_TOKEN, NONE_TOKEN, SEP_TOKEN]
    elif args.task == "aste":
        if "extraction-universal" in args.paradigm:
            tag_tokens += [i[0] for i in TAG_TO_SPECIAL.values()]
            tag_tokens += [OPINION_TOKEN, SEP_TOKEN]
    elif args.task == "aope":
        if "extraction-universal" in args.paradigm:
            tag_tokens += [ASPECT_TOKEN, OPINION_TOKEN, SEP_TOKEN]
    else:
        raise NotImplementedError

    tag_tokens = list(set(tag_tokens))
    ### Tag tokens: ['[none]', '<aspect>', '<sep>']
    logger.info(f"Tag tokens: {tag_tokens}")
    return tag_tokens


def init_tag(args, tokenizer, model, tag_tokens):
    if args.init_tag == "english":
        if args.paradigm == "extraction-universal":
            import re
            map_dict = {"pos": "positive", "neg": "negative", "neu": "neutral"}
            ## Tag tokens: ['[none]', '<aspect>', '<sep>'，"<pos>",]
            for tag_word in tag_tokens:
                tag_id = tokenizer.encode(tag_word, add_special_tokens=False)[0]
                init_word = re.sub("\W", "", tag_word).strip()   ##从<pos>中获取pos
                # map senti
                if init_word in map_dict:
                    init_word = map_dict[init_word]    ##得到情感的全称
                # skip sep
                ## 如果是分隔符跳过
                elif init_word == "sep":
                    continue
                init_id = tokenizer.encode(init_word, add_special_tokens=False)[0]
                with torch.no_grad():
                    ### 带有[]和<>的标签替换成不带括号的
                    model.shared.weight[tag_id] = model.shared.weight[init_id]
                ## [none] is init by none
                # <aspect> is init by aspect
                logger.info(f"{tokenizer.decode(tag_id)} is init by {tokenizer.decode(init_id)}")
        elif args.paradigm == "extraction":
            pass
        else:
            raise NotImplementedError
    else:
        raise NotImplementedError


### 奖励机制 - 基于条件概率的值来评估伪标签和原始评论的匹配程度
class RewardModel(T5ForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)

    def get_rewards(self, input_ids, attention_mask, decoder_labels):
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=decoder_labels
        )

        lm_logits = outputs.logits

        decoder_labels[decoder_labels==-100] = 0
        logprobs = logprobs_of_labels(lm_logits, decoder_labels)
        mask = (decoder_labels!=0).to(logprobs.dtype)

        rewards = (logprobs * mask).sum(dim=-1)
        # mean_rewards = (logprobs * mask).sum(dim=-1) / mask.sum(dim=-1)

        return rewards

## 计算条件概率
def logprobs_of_labels(logits, labels):
    """Log probabilities of the labels
    These are calculated from the logits."""
    logprobs = F.log_softmax(logits, dim=-1)
    logprobs_labels = torch.gather(logprobs, dim=-1, index=labels.unsqueeze(-1))
    return logprobs_labels.squeeze(-1)

