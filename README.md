# 实验3：命名实体识别（NER）

将本压缩包中的文件解压到原 `NER-code` 目录，保留原有 `duie_data/`、`ltp_small/` 和四个 `*_todo.py` 模板。本包仅提供代码及说明，不包含数据集或模型权重。若已解压旧版代码包，请删除旧版独立 `predict.py`（预测功能已合并至 `main.py`）。首次训练时自动下载 BERT；LTP 继续使用实验包附带的本地权重。

## 运行顺序

在已有 kg 环境中执行：

```bash
conda activate kg
python ltp_demo.py
python process.py
# 小规模训练，独立输出目录，验证训练和加载流程
python main.py --epochs 1 --train-limit 16 --dev-limit 16 --output-dir checkpoint/smoke
python main.py --predict --checkpoint-dir checkpoint/smoke --examples-only
# 正式训练与测试
python main.py
python main.py --predict
```

BERT 下载默认使用 Hugging Face；若访问困难，可以在运行前设置 `export HF_ENDPOINT=https://hf-mirror.com`（镜像可用性需以实际网络为准）。

在新环境中，使用 Python 3.10，并按硬件选用可用的 PyTorch CUDA 版本。本 `requirements.txt` 针对已有 Ubuntu + cu130 环境；其他平台需相应调整 torch 安装项。已有 kg 环境无需重新安装已通过检查的依赖。

## 实验内容与设置

- `ltp_demo.py`：分词、实体识别和耗时。按实际输出分析成功案例及值得讨论的案例。
- `process.py`：按模板使用 SPO 主语与宾语 `@value`，统一人物类型，固定标签顺序。匹配每个实体在原文中的全部出现位置。去重后优先保留长实体；等长冲突优先较早起点，再按类型排序。统计未匹配、重复和重叠候选；保存 train/dev BIO JSONL、无标注 test JSONL、标签及关系表。未匹配按 SPO 实体引用计数，重复及重叠按候选跨度计数。
- `data_loader.py`、`model.py`、`main.py`：逐字符 BERT 输入，BiLSTM、线性层、CRF；训练和验证。验证指标排除特殊 token 和 padding。模型保存后运行 `python main.py --predict` 可检验权重加载。
- `main.py --predict`：完整测试集预测及指导书四句例句，输出实体文本、类型及 Unicode 字符区间 `[start,end)`。原始 test.json 无标签，P/R/F1 在有标注的 dev 集计算。长文本按长度分块，跨块实体可能被拆开；本实验默认长度覆盖全部原始数据。
- `llm_prompt.txt`：两种国产大模型使用同一份提示词，实际模型输出、产品/版本、日期、使用方式及生成参数由实验者记录。

仓库原始数据为 train 10000、dev 1000、test 1000 条；最长原文 298 字。默认 `max_seq_len=320`、`batch_size=4`、`epochs=3`，考虑 8GB 显存，保留全量训练数据。可通过命令行或 config.py 调整。如果显存不足，将 batch size 调整为 2 或 1。

## 输出

- `data/duie/ner_data/{labels.txt,train.txt,dev.txt,test.txt}`
- `data/duie/re_data/rels.txt`
- `checkpoint/duie/{pytorch_model_ner.bin,ner_args.json,dev_report.txt,test_predictions.jsonl,example_predictions.json}`

模型和训练生成文件由 `.gitignore` 忽略。原始模板可保留；提交时按老师要求选择代码、报告和所需结果。
