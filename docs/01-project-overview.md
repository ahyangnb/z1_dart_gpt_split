# 项目总览

这个项目实现了一个非常小的字符级 GPT。它把“训练”和“推理”拆成两个入口，便于观察模型从学习到生成的全过程。

## 三个核心文件

### `bin/train.dart`

训练入口。它负责把训练流程串起来：

1. 从环境变量读取输入路径、模型输出路径、训练步数
2. 读取 `input.txt`
3. 构建字符表
4. 初始化新模型
5. 调用训练函数
6. 保存 `model.json`

默认运行：

```bash
dart run bin/train.dart
```

### `bin/infer.dart`

推理入口。它不重新训练，只加载已经保存的模型，然后生成文本。

默认运行：

```bash
dart run bin/infer.dart
```

### `bin/gpt_core.dart`

核心文件。它包含：

- 自动求导节点 `Value`
- 数据读取和 tokenizer
- 模型参数初始化
- GPT 前向传播
- softmax、RMSNorm、线性层等基础函数
- 训练循环
- 推理采样
- checkpoint 保存和加载

## 整体数据流

```mermaid
flowchart TD
  A["input.txt 每行一条样本"] --> B["读取非空行"]
  B --> C["收集所有字符，建立字符表"]
  C --> D["把字符转换成 token id"]
  D --> E["初始化 GPT 参数"]
  E --> F["训练：预测下一个字符"]
  F --> G["反向传播计算梯度"]
  G --> H["Adam 更新参数"]
  H --> I["保存 model.json"]
  I --> J["推理时加载 model.json"]
  J --> K["从 BOS 开始逐字生成"]
```

## 这是字符级模型

常见大模型通常会把文本切成词、子词或 byte token。这个项目为了教学简单，直接按字符切分。

比如训练样本：

```text
小明
```

会被拆成：

```text
小
明
```

代码还会额外加入一个特殊 token：`BOS`。在这个项目里，`BOS` 同时表示“开始”和“结束”。

所以训练序列是：

```text
BOS -> 小 -> 明 -> BOS
```

模型要学习的是：

```text
看到 BOS，预测 小
看到 小，预测 明
看到 明，预测 BOS
```

## 模型很小

核心配置在 `gpt_core.dart` 顶部：

```dart
const nLayer = 1;
const nEmbd = 16;
const blockSize = 16;
const nHead = 4;
```

含义是：

- `nLayer = 1`：只有 1 层 Transformer
- `nEmbd = 16`：每个 token 用 16 维向量表示
- `blockSize = 16`：最多处理 16 个位置
- `nHead = 4`：注意力分成 4 个 head

这个模型很小，训练效果有限，但非常适合学习原理。

## 训练和推理为什么要拆开

拆开后更接近真实机器学习项目：

- 训练比较慢，只在数据或参数变化时运行
- 推理比较快，可以反复加载同一个模型生成结果
- `model.json` 成为训练和推理之间的桥梁

第一次训练：

```bash
dart run bin/train.dart
```

之后推理：

```bash
dart run bin/infer.dart
```
