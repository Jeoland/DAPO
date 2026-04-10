from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

device = "cuda"

tokenizer = AutoTokenizer.from_pretrained("parapharse/chatgpt_paraphraser_on_T5_base")

model = AutoModelForSeq2SeqLM.from_pretrained("parapharse/chatgpt_paraphraser_on_T5_base").to(device)

def paraphrase(
        question,
        num_beams=3,
        num_beam_groups=3,
        num_return_sequences=3,
        repetition_penalty=10.0,
        diversity_penalty=3.0,
        no_repeat_ngram_size=2,
        temperature=0.7,
        max_length=128
):
    input_ids = tokenizer(
        f'paraphrase: {question}',
        return_tensors="pt", padding="longest",
        max_length=max_length,
        truncation=True,
    ).input_ids.to(device)

    outputs = model.generate(
        input_ids, temperature=temperature, repetition_penalty=repetition_penalty,
        num_return_sequences=num_return_sequences, no_repeat_ngram_size=no_repeat_ngram_size,
        num_beams=num_beams, num_beam_groups=num_beam_groups,
        max_length=max_length, diversity_penalty=diversity_penalty
    )

    res = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    return res


def load_data(data_path):
    data = open(data_path,'r',encoding='utf-8-sig').readlines()
    data = [d.split("===>") for d in data]
    inputs = [d[0].strip() for d in data]
    outputs = [d[1].strip() for d in data]
    return inputs,outputs



def target_aug(data_path):
    data = open(data_path,'r',encoding='utf-8-sig').readlines()
    data = [d.split("===>")[0].strip() for d in data]
    # text = "Rammstein's album Mutter was recorded in the south of France in May and June 2000, and mixed in Stockholm in October of that year."
    # print(paraphrase(text))
    with open("para_aug.txt",'w',encoding='utf-8')as file:
        for i in data:
            results = paraphrase(i)
            for res in results:
                written_str = res.strip() + " ===> " + "Label removed."
                file.write(written_str)


if __name__ == '__main__':
    data_path = "../outputs/aste/cross_domain/2024-12-19_01-57-run_aste/seed-42/laptop16_mine-rest14_mine/data/target-unlabel_extract_aste_processed.txt"
    # target_aug(data_path)

