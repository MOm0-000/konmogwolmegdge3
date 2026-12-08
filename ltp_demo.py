from time import perf_counter
from ltp import LTP
import torch


if __name__ == '__main__':
    start = perf_counter()
    ltp = LTP('./ltp_small')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ltp.to(device)
    if device == 'cuda':
        torch.cuda.synchronize()
    print(f'模型加载耗时：{perf_counter()-start:.3f} 秒（含设备迁移）')
    sentences = [
        '小明同学于今年暑假游览武汉。',
        '哈尔滨工业大学位于哈尔滨市。',
        '张伟在北京大学学习，毕业后前往上海工作。',
    ]
    for sentence in sentences:
        start = perf_counter()
        result = ltp.pipeline([sentence], tasks=['cws', 'ner'])
        if device == 'cuda':
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        print('\n原句：', sentence)
        print('分词结果：', result.cws)
        print('实体识别结果：', result.ner)
        print(f'本次推理耗时：{elapsed:.3f} 秒')
