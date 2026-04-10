## 将原始的训练集中json数据变成<>格式，用于扩充对比数据集来进行训练
def make_quads_seq(example):
    senti_dict = {"positive":"<pos>","negative":"<neg>","neutral":"<neu>"}
    quads_seq = []
    ## "quads": ["place","not any longer","restaurant general","negative"]
    for aspect, opinion, sentiment in example['quads']: 

        if aspect == 'NULL':
            aspect = 'none'
        if opinion == 'NULL':
            opinion = 'none'

        # quad_seq = ' | '.join([category, sentiment, aspect, opinion])
        quad_seq = f"{senti_dict[sentiment]} {aspect} <opinion> {opinion}" 
        quads_seq.append(quad_seq)
    ##c1 | s1 | a1 | o1 ; · · · ; cn | sn | an | on
    return ' '.join(quads_seq) 


## 处理单个标签序列，输出四元组
def parse_quad_seq(quad_seq, example):
    ## seqlabel = c1 | s1 | a1 | o1
    if quad_seq.count('|') != 3:
        return False
    ### c1 | s1 | a1 | o1
    category, sentiment, aspect, opinion = quad_seq.split('|')
    
    aspect  = aspect.strip()
    opinion = opinion.strip()
    category = category.strip()
    sentiment = sentiment.strip()

    if aspect == 'none':
        aspect = 'NULL'
    if opinion == 'none':
        opinion = 'NULL'

    if aspect != 'NULL' and (example is not None and aspect not in example['sentence']):
        return False

    if opinion != 'NULL' and (example is not None and opinion not in example['sentence']):
        return False

    if sentiment not in ('positive', 'neutral', 'negative'):
        return False

    if category not in (
        'food style_options', 'drinks quality', 'food quality', 'food prices', 'ambience general', 'restaurant miscellaneous', 'drinks style_options', 'location general', 'restaurant prices', 'service general', 'restaurant general', 'drinks prices',

        'company general', 'os usability', 'battery operation_performance', 'power_supply operation_performance', 'graphics operation_performance', 'laptop price', 'ports general', 'laptop operation_performance', 'hard_disc quality', 'display design_features', 'hardware operation_performance', 'multimedia_devices design_features', 'software quality', 'software design_features', 'fans&cooling general', 'motherboard general', 'hard_disc operation_performance', 'warranty general', 'cpu quality', 'battery general', 'optical_drives general', 'software general', 'hardware quality', 'display operation_performance', 'software usability', 'os quality', 'power_supply design_features', 'ports connectivity', 'laptop portability', 'laptop general', 'power_supply general', 'ports design_features', 'keyboard design_features', 'battery quality', 'laptop design_features', 'multimedia_devices operation_performance', 'laptop quality', 'memory general', 'support quality', 'cpu operation_performance', 'hard_disc design_features', 'power_supply quality', 'hardware usability', 'keyboard operation_performance', 'ports quality', 'keyboard quality', 'fans&cooling quality', 'os general', 'graphics design_features', 'display usability', 'multimedia_devices quality', 'memory usability', 'laptop connectivity', 'cpu general', 'graphics general', 'support general', 'software operation_performance', 'keyboard miscellaneous', 'fans&cooling operation_performance', 'ports usability', 'shipping quality', 'keyboard usability', 'shipping general', 'display quality', 'memory operation_performance', 'support operation_performance', 'memory design_features', 'battery design_features', 'shipping operation_performance', 'mouse usability', 'hardware design_features', 'multimedia_devices general', 'display general', 'keyboard general', 'os operation_performance', 'laptop usability', 'hard_disc general', 'out_of_scope design_features', 'hardware general', 'ports operation_performance', 'os design_features'
    ):

        return False

    return aspect, opinion, category, sentiment


### 处理多个四元组的序列
def parse_quads_seq(quads_seq, example=None):
    """
    quads_seq : c1 | s1 | a1 | o1 ; · · · ; cn | sn | an | on
    """
    quads = []
    valid_flag = True
    if isinstance(quads_seq, list):
        print(quads_seq)
    else:
        quad_seqs = quads_seq.split(';')
        for quad_seq in quad_seqs:
            ## 四元组quad
            quad = parse_quad_seq(quad_seq.strip(), example)
            if not quad:   ## 表示四元组是否可用
                valid_flag = False
            else:
                quads.append(list(quad))
        ### [(a,o,c,s),(),....]
    return quads, valid_flag



def get_quad_aspect_opinion_num(quads_or_quads_seq_or_example):

    if type(quads_or_quads_seq_or_example) is str:
        quads = parse_quads_seq(quads_or_quads_seq_or_example)[0]

    elif type(quads_or_quads_seq_or_example) is dict:
        example = quads_or_quads_seq_or_example
        if 'quads' in example:
            quads = example['quads']
        else:
            quads = parse_quads_seq(example['quads_seq'])[0]
    else:
        quads = quads_or_quads_seq_or_example

    ## quads:[(),(),....]
    aspects = {quad[0] for quad in quads}
    opinions = {quad[1] for quad in quads}

    q_num = len(quads)
    a_num = len(aspects)
    o_num = len(opinions)

    ## 分别计该数据集中四元组、方面术语、和观点词的个数
    return q_num, a_num, o_num


