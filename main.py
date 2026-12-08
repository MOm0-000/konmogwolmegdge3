import argparse
import json
import random
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from seqeval.metrics import classification_report
from transformers import BertTokenizer, get_linear_schedule_with_warmup

from config import NerConfig, ensure_bert_model
from data_loader import NerDataset
from model import BertNer
from process import read_jsonl


SENTENCES = [
    '《民航客运服务会话》是 1995 年中国民航出版社出版的图书，作者是周石田',
    '再有之后的《半生缘》，蒋勤勤饰演的顾曼璐完全把林心如的曼桢衬得像是涉世未深的小姑娘，毫无半点风情',
    '裴友生，男，汉族，湖北蕲春人，1957 年 12 月出生，大专学历',
    '吴君如演的周吉是电影《花田喜事》，在周吉大婚之夜，其夫林嘉声逃走失踪，后来其夫新科状元高中回来，周吉急往城楼相识，但林嘉声却言夫妻情断，覆水难收',
]


def bio_to_entities(text, tags):
    entities = []
    start, typ = None, None
    for i, tag in enumerate(list(tags) + ['O']):
        prefix, _, new_type = tag.partition('-')
        # 只有同类的 I 标签可以延续当前实体。
        if prefix == 'I' and start is not None and new_type == typ:
            continue
        if start is not None:
            entities.append({'text': text[start:i], 'type': typ, 'start': start, 'end': i})
            start, typ = None, None
        if prefix in ('B', 'I'):
            start, typ = i, new_type
    return entities


class Trainer:
    def __init__(self, args, model, device, train_loader=None, dev_loader=None,
                 optimizer=None, schedule=None):
        self.args = args
        self.model = model
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.optimizer = optimizer
        self.schedule = schedule
        self.device = device
        self.output_dir = Path(args.output_dir)

    def save(self):
        torch.save(self.model.state_dict(), self.output_dir / 'pytorch_model_ner.bin')

    def train(self):
        start = perf_counter()
        global_step = 0
        total_steps = len(self.train_loader) * self.args.epochs
        for epoch in range(1, self.args.epochs + 1):
            self.model.train()
            epoch_start = perf_counter()
            total_loss = 0.0
            for batch in self.train_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                # 梯度清零、前向传播、反向传播、更新权重及学习率。
                self.optimizer.zero_grad()
                loss = self.model(**batch, decode=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f'训练损失异常：{loss.item()}')
                loss.backward()
                self.optimizer.step()
                self.schedule.step()
                global_step += 1
                total_loss += loss.item()
                if global_step == 1 or global_step % 50 == 0 or global_step == total_steps:
                    print(f'【train】{epoch}/{self.args.epochs} step {global_step}/{total_steps} loss: {loss.item():.6f}', flush=True)
                if global_step % self.args.save_step == 0:
                    self.save()
            print(f'Epoch {epoch}: 平均 loss={total_loss/len(self.train_loader):.6f}，耗时 {perf_counter()-epoch_start:.2f} 秒', flush=True)
        self.save()
        print(f'训练与保存总耗时：{perf_counter()-start:.2f} 秒')
        print('模型权重：', self.output_dir / 'pytorch_model_ner.bin')

    @torch.no_grad()
    def test(self):
        self.model.eval()
        preds, trues = [], []
        for batch in tqdm(self.dev_loader, desc='验证集评估'):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            output = self.model(**batch)
            lengths = batch['attention_mask'].sum(dim=1).tolist()
            labels = batch['labels'].tolist()
            for i, length in enumerate(lengths):
                # 去掉 [CLS]、[SEP] 与 padding，仅评估正文字符。
                preds.append([self.args.id2label[x] for x in output.logits[i][1:length-1]])
                trues.append([self.args.id2label[x] for x in labels[i][1:length-1]])
        return classification_report(trues, preds, digits=4, zero_division=0)


    @torch.no_grad()
    def predict(self, tokenizer, texts):
        # 长文本按最大有效长度切分；本实验原始测试集在默认长度下无需切分。
        chunks, locations = [], []
        width = self.args.max_seq_len - 2
        for i, text in enumerate(texts):
            for offset in range(0, len(text), width):
                chunks.append({'text': list(text[offset:offset+width])})
                locations.append((i, offset))
        loader = DataLoader(NerDataset(chunks, self.args, tokenizer), batch_size=self.args.dev_batch_size)
        results = [{'sentence_id': i+1, 'text': text, 'entities': []} for i, text in enumerate(texts)]
        self.model.eval()
        cursor = 0
        for batch in tqdm(loader, desc='NER 预测'):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            output = self.model(**batch)
            for path in output.logits:
                i, offset = locations[cursor]
                cursor += 1
                tags = [self.args.id2label[tag] for tag in path[1:-1]]
                fragment = texts[i][offset:offset+len(tags)]
                for entity in bio_to_entities(fragment, tags):
                    entity['start'] += offset
                    entity['end'] += offset
                    results[i]['entities'].append(entity)
        return results

    def predict_test_set(self, tokenizer):
        texts = [''.join(row['text']) for row in read_jsonl(Path(self.args.data_path) / 'test.txt')]
        results = self.predict(tokenizer, texts)
        out = self.output_dir / 'test_predictions.jsonl'
        with out.open('w', encoding='utf-8') as fp:
            for row in results:
                fp.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'测试集预测：{len(results)} 条，识别实体 {sum(len(row["entities"]) for row in results)} 个；结果：{out}')
        print('原始测试集无人工标注，实体级 P/R/F1 见验证集评估结果。')

    def predict_examples(self, tokenizer):
        examples = self.predict(tokenizer, SENTENCES)
        for row in examples:
            print(f'\n例句 {row["sentence_id"]}：{row["text"]}')
            print(json.dumps(row['entities'], ensure_ascii=False, indent=2))
        (self.output_dir / 'example_predictions.json').write_text(
            json.dumps(examples, ensure_ascii=False, indent=2), encoding='utf-8')


def build_optimizer_and_scheduler(args, model, t_total):
    no_decay = ('bias', 'LayerNorm.weight')
    groups = []
    for is_bert, lr in [(True, args.bert_learning_rate), (False, args.crf_learning_rate)]:
        for decay in [True, False]:
            params = [p for name, p in model.named_parameters()
                      if name.startswith('bert.') == is_bert
                      and (not any(key in name for key in no_decay)) == decay]
            groups.append({'params': params, 'lr': lr,
                           'weight_decay': args.weight_decay if decay else 0.0})
    optimizer = AdamW(groups, lr=args.bert_learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(args.warmup_proportion * t_total),
        num_training_steps=t_total)
    return optimizer, scheduler


def run_prediction(directory, examples_only=False):
    args = SimpleNamespace(**json.loads((directory / 'ner_args.json').read_text(encoding='utf-8')))
    args.id2label = {int(k): v for k, v in args.id2label.items()}
    args.output_dir = str(directory)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ensure_bert_model(args.bert_dir)
    tokenizer = BertTokenizer.from_pretrained(args.bert_dir, local_files_only=True)
    model = BertNer(args, pretrained=False)
    model.load_state_dict(torch.load(directory / 'pytorch_model_ner.bin', map_location='cpu', weights_only=True))
    model.to(device)
    trainer = Trainer(args, model, device)
    start = perf_counter()
    if not examples_only:
        trainer.predict_test_set(tokenizer)
    trainer.predict_examples(tokenizer)
    print(f'预测总耗时：{perf_counter()-start:.3f} 秒')


def main(data_name='duie'):
    parser = argparse.ArgumentParser(description='BERT-BiLSTM-CRF 命名实体识别训练与测试')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--max-seq-len', type=int)
    parser.add_argument('--train-limit', type=int)
    parser.add_argument('--dev-limit', type=int)
    parser.add_argument('--output-dir')
    parser.add_argument('--predict', action='store_true', help='加载已有权重进行预测')
    parser.add_argument('--checkpoint-dir', default='./checkpoint/duie')
    parser.add_argument('--examples-only', action='store_true', help='仅预测指导书中的四个例句')
    options = parser.parse_args()
    if options.predict:
        run_prediction(Path(options.checkpoint_dir), options.examples_only)
        return
    if options.examples_only:
        parser.error('--examples-only 须与 --predict 一起使用')
    args = NerConfig(data_name)
    if options.epochs is not None:
        args.epochs = options.epochs
    if options.batch_size is not None:
        args.train_batch_size = args.dev_batch_size = options.batch_size
    if options.max_seq_len is not None:
        args.max_seq_len = options.max_seq_len
    if options.output_dir:
        args.output_dir = options.output_dir
    if min(args.epochs, args.train_batch_size) < 1 or not 3 <= args.max_seq_len <= 512:
        parser.error('epochs、batch-size 须为正数，max-seq-len 须在 3 至 512 之间')
    if any(v is not None and v < 1 for v in (options.train_limit, options.dev_limit)):
        parser.error('数据条数限制须为正数')
    args.train_limit = options.train_limit
    args.dev_limit = options.dev_limit
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('训练设备：', torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU')
    ensure_bert_model(args.bert_dir)
    tokenizer = BertTokenizer.from_pretrained(args.bert_dir, local_files_only=True)
    train_data = read_jsonl(Path(args.data_path) / 'train.txt')[:options.train_limit]
    dev_data = read_jsonl(Path(args.data_path) / 'dev.txt')[:options.dev_limit]
    print(f'训练集：{len(train_data)} 条；验证集：{len(dev_data)} 条；最大序列长度：{args.max_seq_len}')
    truncated = sum(len(row['text']) > args.max_seq_len-2 for row in train_data + dev_data)
    print(f'超长截断样本：{truncated} 条；batch size：{args.train_batch_size}；epochs：{args.epochs}')
    train_dataset = NerDataset(train_data, args, tokenizer)
    dev_dataset = NerDataset(dev_data, args, tokenizer)
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=args.train_batch_size)
    dev_loader = DataLoader(dev_dataset, shuffle=False, batch_size=args.dev_batch_size)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'ner_args.json').write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding='utf-8')
    model = BertNer(args).to(device)
    optimizer, schedule = build_optimizer_and_scheduler(args, model, len(train_loader) * args.epochs)
    trainer = Trainer(args, model, device, train_loader, dev_loader, optimizer, schedule)
    trainer.train()
    report = trainer.test()
    print('验证集实体级 Precision / Recall / F1：\n', report)
    (output_dir / 'dev_report.txt').write_text(report, encoding='utf-8')


if __name__ == '__main__':
    main()
