import torch
from torch.utils.data import Dataset


class NerDataset(Dataset):
    def __init__(self, data, args, tokenizer):
        self.data = data
        self.tokenizer = tokenizer
        self.label2id = args.label2id
        self.max_seq_len = args.max_seq_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        row = self.data[item]
        text = list(row['text'])[:self.max_seq_len - 2]
        # 逐字符转换，保留原文字符与 BIO 标签的一一对应关系。
        tmp_input_ids = self.tokenizer.convert_tokens_to_ids(['[CLS]'] + text + ['[SEP]'])
        pad_len = self.max_seq_len - len(tmp_input_ids)
        input_ids = tmp_input_ids + [self.tokenizer.pad_token_id] * pad_len
        attention_mask = [1] * len(tmp_input_ids) + [0] * pad_len
        data = {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
        }
        if 'labels' in row:
            labels = [self.label2id[label] for label in row['labels'][:len(text)]]
            labels = [self.label2id['O']] + labels + [self.label2id['O']] * (pad_len + 1)
            data['labels'] = torch.tensor(labels, dtype=torch.long)
        return data
