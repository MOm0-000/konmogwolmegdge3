import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchcrf import CRF
from transformers import BertModel, BertConfig


class ModelOutput:
    def __init__(self, logits, labels, loss=None):
        self.logits = logits
        self.labels = labels
        self.loss = loss


class BertNer(nn.Module):
    def __init__(self, args, pretrained=True):
        super().__init__()
        self.bert_config = BertConfig.from_pretrained(args.bert_dir, local_files_only=True)
        self.bert = (BertModel.from_pretrained(args.bert_dir, local_files_only=True)
                     if pretrained else BertModel(self.bert_config))
        self.lstm_hiden = 128
        self.max_seq_len = args.max_seq_len
        self.bilstm = nn.LSTM(self.bert_config.hidden_size, self.lstm_hiden, 1,
                             bidirectional=True, batch_first=True)
        self.linear = nn.Linear(self.lstm_hiden * 2, args.num_labels)
        self.crf = CRF(args.num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None, decode=True):
        seq_out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        batch_size, seq_len = input_ids.shape
        # 仅对真实 token 执行双向 LSTM，避免反向 LSTM 受 padding 影响。
        lengths = attention_mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(seq_out, lengths, batch_first=True, enforce_sorted=False)
        packed, _ = self.bilstm(packed)
        seq_out, _ = pad_packed_sequence(packed, batch_first=True, total_length=seq_len)
        seq_out = seq_out.reshape(batch_size, seq_len, self.lstm_hiden * 2)
        # 线性层输出每个字符在各 BIO 标签上的得分。
        emissions = self.linear(seq_out)
        mask = attention_mask.bool()
        logits = self.crf.decode(emissions, mask=mask) if decode else None
        loss = None
        if labels is not None:
            loss = -self.crf(emissions, labels, mask=mask, reduction='mean')
        return ModelOutput(logits, labels, loss)
