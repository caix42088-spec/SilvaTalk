# SilvaTalk 03 · 让 Synthesizer V 开口说普通话

输入中文台词，生成可编辑的 `.svp` 工程。**31.6 万参数，1.22 MiB 权重。** 纯 CPU 预热后约一秒写完一万字，两线程从已有标注开始训练，不到一分钟导出模型。

[下载安装包](https://github.com/caix42088-spec/SilvaTalk/releases/latest) · [先做一句](#先做一句) · [长篇并行生成](#长篇并行生成) · [自己训练](training/README.md)

## 636 万字的《蛊真人》，多久能写成语调工程？

**87.07 秒，平均每秒 73,052 个原文汉字。** v0.4.0 用 6 个 CPU 工作进程共享一张 RTX 4060 Ti，预热后生成、回读并核验了 1,276 份工程。计入初始化、文本预处理和预热共 **102.28 秒**。计时只覆盖工程处理，音频另由 SV2 渲染。

![SilvaTalk 03 长篇并行实测，i5-12600KF 与 RTX 4060 Ti 处理 636 万字](benchmarks/book.png)

这份 4.0 阅读版 TXT 有 6,360,858 个汉字。数字、符号及外文等转写后共生成 **6,360,997 个音符**和 **826,803 条音高曲线**，累计写入 5.72 GiB。逐份回读后，按原顺序拼接的文字与转写输入一致。

| 同一份全文，两次独立实测 | 预热后生成与核验 | 含初始化、预处理和预热 | 原文汉字/秒 |
| --- | ---: | ---: | ---: |
| 并行实验脚本 | 90.04 秒 | 95.25 秒 | 70,646 |
| v0.4.0 长篇命令 | **87.07 秒** | 102.28 秒 | **73,052** |

两次均为单次实测，机器负载和启动开销会影响结果。[查看测试方法](benchmarks/README.md#长篇并行实测) · [统计 JSON](benchmarks/book.json) · [逐份计时 CSV](benchmarks/book.csv)

## 纯 CPU，一秒一万字

生成工程不需要显卡、PyTorch、联网或 API Key。每个字的时长、音高曲线、停顿和重音都能在 SV2 里继续调。

| i5-12600KF 实测 | 用时 | 进程峰值工作集 |
| --- | ---: | ---: |
| 一万字 → 注音与韵律预测，绑定一个逻辑 CPU | **0.255 秒** | 119 MiB |
| 一万字 → 写完 SVP，绑定一个逻辑 CPU | **0.713 秒** | 206 MiB |
| 一万字 → 写完 SVP，系统默认调度 | **0.782 秒** | 206 MiB |

> 一万字指 500 句共 10,000 个汉字，标点另计。数字取预热后独立运行 7 次的中位数。默认调度首次导入、加载和生成共 1.74 秒。**这里计时到工程写完，音频另由 SV2 渲染。** [复测命令与完整记录](benchmarks/README.md)

### 纯 CPU 从头训练，不到一分钟导出模型

**31.6 万参数，3 小时 4 分钟有效标注，5,072 句。**

- **纯 CPU 从头训练** · i5-12600KF，**2 个计算线程，无需独显**。公开脚本实测训练和验证 18 轮用时 **42.60 秒**，连启动、读入标签和导出 ONNX 共 **48.46 秒**。进程树采样内存峰值约 **775 MiB**。
- **RTX 4060 Ti 续训** · 第三版训练与验证 22 轮 **16.84 秒**，PyTorch 张量分配峰值约 **113 MiB**。含数据准备、模型加载和最终测试的脚本内计时 21.17 秒。驱动和 CUDA 上下文另占显存。

两次运行使用不同初始化和采样策略。计时都从已有标注开始，录音、对齐和提取音高另算。发布的是 GPU 续训选出的第三版 ONNX 权重。[自己训练](training/README.md) · [模型和数据](#模型和数据)

## 先做一句

用 Python 3.11 及以上版本，建议 3.12。下载 [Python 安装包（内含权重）](https://github.com/caix42088-spec/SilvaTalk/releases/download/v0.4.0/silvatalk-0.4.0-py3-none-any.whl)，或直接在虚拟环境中执行以下命令。依赖需支持你的系统和 Python 版本。

```bash
python -m pip install https://github.com/caix42088-spec/SilvaTalk/releases/download/v0.4.0/silvatalk-0.4.0-py3-none-any.whl
python -m silvatalk --text "雨停啦，要不要一起出去走走？" --out out/hello
```

打开 `out/hello/SilvaTalk.svp`，确认歌手，按播放。默认工程指向 **MEDIUM5·Shian AI 2**。请使用自己已安装并获授权的 Synthesizer V Studio 2 和声库。只想预测韵律或导出工程，可在没有安装 SV 的电脑上运行。

**换声库**　加 `--unassigned` 后进 SV 手动选歌手，或用下一条命令读取本机已有 SVP 第一轨的歌手配置。只复制歌手标识字段，原工程保持原样。其他中文声库的发音和音域可能需要微调。

```bash
python -m silvatalk --file 台词.txt --voice-project 我的歌手.svp --out out/take2 --details
```

- 单句命令支持普通话汉字、逗号、句号、问号和叹号。数字和英文请先写成实际读法。每句最多 96 个汉字，长稿用句末标点分句，换行只作空白。
- 输出目录必须是新目录，避免覆盖已调过的工程。使用 `--details` 可额外得到逐字起止信息、拼音与音高锚点。SVP 和详情文件都包含台词，分享前请自行检查。
- 可用 `--stdin` 读取 UTF-8 标准输入。所有参数见 `python -m silvatalk --help`。

## 长篇并行生成

准备一份 UTF-8 纯文本，指定一个尚不存在的输出目录。CPU 可以直接跑，内存吃紧时把 `--workers` 调到 2 或 1。

```bash
python -m silvatalk.book --file 小说.txt --workers 4 --out out/book
```

**用 NVIDIA 显卡**　先按 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 选择适合系统和驱动的 CUDA 版本，再安装 ONNX。以下命令与上面的 CPU 示例使用不同输出目录。

```bash
python -m pip install "onnx>=1.17,<2"
python -c "import torch; print(torch.cuda.is_available())"
python -m silvatalk.book --file 小说.txt --device cuda --workers 6 --batch-size 128 --out out/book-gpu
```

检查命令应输出 `True`。显卡模式从随包的第三版 ONNX 读取参数，由一个进程处理所有批次。CPU 模式支持 `--model-dir` 自训练模型。两个模式都能使用 `--voice-project`、`--unassigned`、语速和语气开关。

- 默认按句分段，每份工程最多 5,000 字。按编号依次打开 `part-00001/SilvaTalk.svp`、`part-00002/SilvaTalk.svp` 等。用 `--chunk-size` 修改上限，范围 96–20,000 字。
- 超过 96 字的单句优先在逗号处切开，找不到时按字数切分。换行作为句子边界，常用中文标点会统一处理。数字默认逐位读。遇到未指定的外文会提示补充 [JSON 读法表](benchmarks/readings.json)，用 `--readings 我的读法.json` 加载。建议先试读一段，检查专名和多音字。
- 默认保留工程。**只想测速时加 `--benchmark`**，程序会将工程写到新建的临时目录，回读后立即清理，仅保留 `results.json` 和 `chunks.csv`。两种模式都会核对文字、时序和音高曲线数量。核验失败时不生成成功报告。

## 调整语气

| 开关 | 默认值 | 效果 |
| --- | --- | --- |
| `--rate` | 0.90 | 越大读得越快，范围 0.65–1.5 |
| `--gain` | 1.08 | 调整音高起伏，范围 0.5–1.7，不改变音量 |
| `--gender` | −0.08 | 写入性别参数，范围 −0.5–0.5，设为 0 可使用中性值 |
| `--pause` | 330 | 逗号停顿毫秒数，范围 110–750。独立叹词后略短，句间为 480 毫秒 |
| `--learned-pause` | 关闭 | 使用预测的逗号时长，实验性功能 |
| `--no-style` | 关闭 | 关闭额外的重音、语气和尾字修正 |
| `--model-dir` | 内置第三版 | 目录内需有匹配的 model.json 和 prosody.onnx |

## 在自己的程序里用

多次调用时复用一个 Engine，省去反复加载的时间。

```python
from silvatalk import Engine

engine = Engine()
for sentence, f0, duration, probability, pause in engine.predict("真的下雪了吗？"):
    print(sentence["chars"], f0.shape, duration.tolist())

path = engine.generate("雪落在窗台上了。", "out/snow", details=True)
print(path)
```

`predict` 输出每句的字与拼音、每字 12 个基频点（MIDI 半音值）、字长（毫秒）、停顿概率和预计停顿时长（毫秒）。`generate` 再应用语气规则、插值和平滑，按 5 毫秒间隔写入绝对音高。生成项目后可在 SV 中调整。

## 模型和数据

五层一维空洞卷积，输入汉字、声韵母、声调、标点和位置。模型从合成普通话参考语音中学习韵律，发声由用户选择的 SV 声库负责。第三版训练数据包含模板扩写，经过自动校验和抽听，仍可能出现多音字、专名、连读或情绪偏差。

仓库提供推理代码、ONNX、词表、网络与训练脚本。不分发训练录音、原始文本、聊天记录、声库或 SV 软件。公开训练脚本支持用自己的对齐标签从头训练。

## 源码安装与检查

```bash
git clone https://github.com/caix42088-spec/SilvaTalk.git
cd SilvaTalk
python -m pip install ".[bench]"
python -m unittest discover -s tests
python benchmark.py --mode svp --runs 7
```

## 许可

代码及随附的自有模型权重采用 [MIT + NO CLAUDE（MITNC-1.0）](LICENSE)，含排除条款，属于非标准源码公开许可。第三方依赖、SV 软件与声库分别遵循各自许可。