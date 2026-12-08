import json
import re
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from tqdm import tqdm


def read_jsonl(path):
    with open(path, encoding='utf-8') as fp:
        return [json.loads(line) for line in fp if line.strip()]


def normalize_type(entity_type):
    return '人物' if '人物' in entity_type else entity_type


class ProcessDuieData:
    def __init__(self):
        self.data_path = Path('./data/duie')
        self.train_file = Path('./duie_data/train.json')
        self.dev_file = Path('./duie_data/dev.json')
        self.test_file = Path('./duie_data/test.json')
        self.schema_file = Path('./duie_data/duie_schema.json')

    def get_ents(self):
        ner_dir = self.data_path / 'ner_data'
        re_dir = self.data_path / 're_data'
        ner_dir.mkdir(parents=True, exist_ok=True)
        re_dir.mkdir(parents=True, exist_ok=True)
        ents = set()
        rels = defaultdict(list)
        for data in read_jsonl(self.schema_file):
            subject_type = normalize_type(data['subject_type'])
            object_type = normalize_type(data['object_type']['@value'])
            ents.update([subject_type, object_type])
            rels[f'{subject_type}_{object_type}'].append(data['predicate'])
        # 固定标签顺序，保证训练和预测时的标签编号一致。
        self.labels = sorted(ents)
        (ner_dir / 'labels.txt').write_text('\n'.join(self.labels) + '\n', encoding='utf-8')
        (re_dir / 'rels.txt').write_text(json.dumps(rels, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'实体类型数量：{len(self.labels)}；BIO 标签数量：{1 + 2 * len(self.labels)}')
        print('实体类型：', '、'.join(self.labels))

    def get_ner_data(self, input_file, output_file):
        records = read_jsonl(input_file)
        unmatched = duplicates = overlaps = entity_count = 0
        examples = []
        with open(output_file, 'w', encoding='utf-8') as fp:
            for i, line in enumerate(tqdm(records, desc=input_file.name)):
                text = line['text']
                labels = ['O'] * len(text)
                candidates = set()
                # 按原模板，使用主语和宾语的 @value 进行实体标注。
                for spo in line['spo_list']:
                    pairs = [(spo['subject'], spo['subject_type']),
                             (spo['object']['@value'], spo['object_type']['@value'])]
                    for name, typ in pairs:
                        typ = normalize_type(typ)
                        if typ not in self.labels:
                            raise ValueError(f'未知实体类型：{typ}')
                        # 转义正则特殊字符，查找实体的每次出现（包括重叠出现）。
                        matches = list(re.finditer(f'(?={re.escape(name)})', text)) if name else []
                        if not matches:
                            unmatched += 1
                        for match in matches:
                            candidate = (match.start(), match.start() + len(name), typ)
                            if candidate in candidates:
                                duplicates += 1
                            candidates.add(candidate)
                # BIO 每个字符仅有一个标签：优先保留长实体，再按起点及类型排序。
                for start, end, typ in sorted(candidates, key=lambda x: (x[0]-x[1], x[0], x[2])):
                    if any(tag != 'O' for tag in labels[start:end]):
                        overlaps += 1
                        continue
                    labels[start] = f'B-{typ}'
                    labels[start+1:end] = [f'I-{typ}'] * (end-start-1)
                    entity_count += 1
                assert len(text) == len(labels)
                record = {'id': i, 'text': list(text), 'labels': labels}
                fp.write(json.dumps(record, ensure_ascii=False) + '\n')
                if i == 0:
                    examples = [line, record]
        print(f'{input_file.name}：输入 {len(records)} 条，输出 {len(records)} 条，长度校验通过')
        print(f'保留实体：{entity_count}；未匹配候选：{unmatched}；重复候选：{duplicates}；重叠候选：{overlaps}')
        if examples:
            print('原始 SPO 示例：', json.dumps(examples[0], ensure_ascii=False))
            print('字符与 BIO 标签：', ' '.join(f'{c}/{t}' for c, t in zip(examples[1]['text'], examples[1]['labels'])))

    def get_test_data(self):
        records = read_jsonl(self.test_file)
        with open(self.data_path / 'ner_data/test.txt', 'w', encoding='utf-8') as fp:
            for i, row in enumerate(records):
                fp.write(json.dumps({'id': i, 'text': list(row['text'])}, ensure_ascii=False) + '\n')
        print(f'test.json：{len(records)} 条无标签测试文本，供模型预测使用')


if __name__ == '__main__':
    start = perf_counter()
    processor = ProcessDuieData()
    processor.get_ents()
    ner_dir = processor.data_path / 'ner_data'
    processor.get_ner_data(processor.train_file, ner_dir / 'train.txt')
    processor.get_ner_data(processor.dev_file, ner_dir / 'dev.txt')
    processor.get_test_data()
    print(f'预处理总耗时：{perf_counter()-start:.3f} 秒（含文件读取、写入和校验，不含 Python 启动）')
