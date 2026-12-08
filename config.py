from pathlib import Path
from huggingface_hub import snapshot_download


class CommonConfig:
    bert_dir = './models/chinese-bert-wwm-ext/'
    output_dir = './checkpoint/'
    data_dir = './data/'


def ensure_bert_model(bert_dir):
    path = Path(bert_dir)
    if ((path / 'config.json').is_file() and (path / 'vocab.txt').is_file()
            and any((path / name).is_file() for name in
                    ('pytorch_model.bin', 'model.safetensors'))):
        print(f'使用本地 BERT 模型：{path}')
        return
    print('下载 hfl/chinese-bert-wwm-ext ...')
    snapshot_download(
        repo_id='hfl/chinese-bert-wwm-ext', local_dir=str(path),
        allow_patterns=['config.json', 'pytorch_model.bin', 'model.safetensors',
                        'vocab.txt', 'tokenizer.json', 'tokenizer_config.json',
                        'special_tokens_map.json', 'added_tokens.json'],
    )
    print(f'模型下载完成：{path}')


class NerConfig:
    def __init__(self, data_name):
        cf = CommonConfig()
        self.bert_dir = cf.bert_dir
        self.output_dir = str(Path(cf.output_dir) / data_name)
        self.data_dir = cf.data_dir
        self.data_path = str(Path(self.data_dir) / data_name / 'ner_data')
        with open(Path(self.data_path) / 'labels.txt', encoding='utf-8') as fp:
            self.labels = fp.read().splitlines()
        self.bio_labels = ['O']
        for label in self.labels:
            self.bio_labels.extend([f'B-{label}', f'I-{label}'])
        self.num_labels = len(self.bio_labels)
        self.label2id = {label: i for i, label in enumerate(self.bio_labels)}
        self.id2label = {i: label for i, label in enumerate(self.bio_labels)}

        self.max_seq_len = 320
        self.epochs = 3
        self.train_batch_size = 4
        self.dev_batch_size = 4
        self.bert_learning_rate = 3e-5
        self.crf_learning_rate = 3e-3
        self.adam_epsilon = 1e-8
        self.weight_decay = 0.01
        self.warmup_proportion = 0.01
        self.save_step = 500
        self.seed = 42
