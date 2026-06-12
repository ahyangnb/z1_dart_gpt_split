# 推理流程

推理入口在 [`../bin/infer.dart`](../bin/infer.dart)。推理的意思是：不再更新参数，只用已经训练好的模型生成新文本。

## 推理入口做了什么

`infer.dart` 的流程很短：

```dart
final modelPath = Platform.environment['Z1_DART_GPT_MODEL'] ?? 'model.json';
final sampleCount = intFromEnvironment('Z1_DART_GPT_SAMPLES', 20);
final temperature = doubleFromEnvironment('Z1_DART_GPT_TEMPERATURE', 0.5);

loadCheckpoint(modelPath);
runInference(sampleCount: sampleCount, temperature: temperature);
```

可以理解成：

```text
读取参数 -> 加载模型 -> 生成样本
```

## 加载模型

默认读取：

```text
model.json
```

如果文件不存在，会提示先运行：

```bash
dart run bin/train.dart
```

加载 checkpoint 时，代码会恢复：

- 字符表 `uChars`
- 特殊 token `bos`
- 词表大小 `vocabSize`
- 所有模型参数 `stateDict`

这些信息恢复后，模型就可以继续做前向传播。

## 从 BOS 开始生成

推理从 `bos` 开始：

```dart
var tokenId = bos;
final sample = <String>[];
```

然后循环最多 `blockSize` 次。

每一步都会：

1. 把当前 token 输入模型
2. 得到下一个 token 的概率
3. 按概率随机抽一个 token
4. 如果抽到 `bos`，生成结束
5. 否则把字符加入结果

所以一次生成可能是：

```text
BOS -> 小 -> 明 -> BOS
```

最终输出：

```text
小明
```

## 为什么生成是随机的

模型不是永远选择概率最大的 token，而是用 `sampleWeighted()` 按概率抽样。

如果概率是：

```text
小：0.50
王：0.30
张：0.20
```

那么“小”最容易被抽到，但“王”和“张”也有机会出现。

这样模型可以生成多样化结果。

## temperature 的作用

推理时会这样处理 logits：

```dart
final probs = softmax([for (final l in logits) l / temperature]);
```

`temperature` 控制随机程度。

### temperature 小

例如：

```bash
Z1_DART_GPT_TEMPERATURE=0.3 dart run bin/infer.dart
```

结果更稳定，更偏向模型最有把握的字符。

### temperature 大

例如：

```bash
Z1_DART_GPT_TEMPERATURE=1.2 dart run bin/infer.dart
```

结果更随机，更容易出现意外组合。

### 默认值

默认是：

```text
0.5
```

对小模型来说，这是比较保守的设置。

## 生成多少个样本

默认生成 20 个：

```text
Z1_DART_GPT_SAMPLES 默认值 = 20
```

可以改成 5 个：

```bash
Z1_DART_GPT_SAMPLES=5 dart run bin/infer.dart
```

也可以同时调整模型和温度：

```bash
Z1_DART_GPT_MODEL=name_model.json \
Z1_DART_GPT_SAMPLES=5 \
Z1_DART_GPT_TEMPERATURE=0.7 \
dart run bin/infer.dart
```

## 推理不会学习

推理阶段不会调用：

```dart
loss.backward();
```

也不会更新参数。

它只做：

```text
前向传播 -> softmax -> 采样
```

所以同一个 `model.json` 可以反复用来生成结果。

## 常见问题

### 为什么提示缺少 checkpoint

说明还没有训练，或者模型路径写错了。

先运行：

```bash
dart run bin/train.dart
```

或者指定正确模型路径：

```bash
Z1_DART_GPT_MODEL=name_model.json dart run bin/infer.dart
```

### 为什么生成结果很短

模型采样到 `bos` 就会停止。如果模型认为结束概率很高，结果就会短。

可以尝试：

- 增加训练数据
- 增加训练步数
- 调高 temperature

### 为什么生成乱码或不自然

这个模型非常小，训练数据如果少，效果会明显受限。

可以尝试：

- 给 `input.txt` 增加更多样本
- 训练更多步
- 降低 temperature
