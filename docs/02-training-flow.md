# 训练流程

训练入口在 [`../bin/train.dart`](../bin/train.dart)。这个文件很短，因为它只负责“安排流程”，真正的细节在 `gpt_core.dart`。

## 训练入口做了什么

`main()` 的主要流程是：

```dart
final inputPath = Platform.environment['Z1_DART_GPT_INPUT'] ?? 'input.txt';
final modelPath = Platform.environment['Z1_DART_GPT_MODEL'] ?? 'model.json';
final numSteps = intFromEnvironment('Z1_DART_GPT_STEPS', 1000);

final docs = loadDocs(inputPath);
docs.shuffle(rng);

prepareTokenizer(docs);
final charToId = buildCharToId();

initNewModel();
train(docs, charToId, numSteps);
saveCheckpoint(modelPath, trainedSteps: numSteps);
```

可以把它理解成：

```text
读数据 -> 建字符表 -> 初始化模型 -> 训练 -> 保存模型
```

## 第一步：读取训练数据

默认读取：

```text
input.txt
```

`loadDocs()` 会：

1. 检查文件是否存在
2. 逐行读取
3. 去掉每行前后空白
4. 丢弃空行
5. 返回样本列表

如果 `input.txt` 内容是：

```text
小明
小红
小刚
```

那么 `docs` 大概是：

```text
["小明", "小红", "小刚"]
```

## 第二步：建立字符表

`prepareTokenizer(docs)` 会收集训练集中出现过的所有字符。

例如：

```text
小明
小红
小刚
```

字符集合是：

```text
小、明、红、刚
```

排序后保存到 `uChars`。每个字符的位置就是它的 token id。

代码还会设置：

```dart
bos = uChars.length;
vocabSize = uChars.length + 1;
```

也就是说，如果有 4 个普通字符，那么：

```text
小  -> 0
刚  -> 1
明  -> 2
红  -> 3
BOS -> 4
```

实际顺序取决于字符排序结果。

## 第三步：初始化模型

`initNewModel()` 会创建所有参数矩阵。

核心参数包括：

- `wte`：token embedding
- `wpe`：position embedding
- `lm_head`：把隐藏向量转换成每个 token 的分数
- `attn_wq`：生成 query
- `attn_wk`：生成 key
- `attn_wv`：生成 value
- `attn_wo`：attention 输出投影
- `mlp_fc1`：MLP 第一层
- `mlp_fc2`：MLP 第二层

这些参数一开始都是小的随机数。训练的目的就是不断调整这些数。

## 第四步：构造训练序列

训练时，每条文本会被转换成：

```text
BOS + 文本字符 + BOS
```

例如：

```text
小明
```

会变成：

```text
[BOS, 小, 明, BOS]
```

模型学习的是“下一个字符”：

| 当前输入 | 目标输出 |
| --- | --- |
| BOS | 小 |
| 小 | 明 |
| 明 | BOS |

这就是语言模型最核心的训练方式。

## 第五步：前向传播

每个位置都会调用一次：

```dart
final logits = gpt(tokenId, posId, keys, values);
```

`logits` 是一组分数，长度等于 `vocabSize`。

如果词表里有 5 个 token，logits 可能表示：

```text
token 0 的分数
token 1 的分数
token 2 的分数
token 3 的分数
token 4 的分数
```

分数越高，模型越认为下一个 token 应该是它。

## 第六步：计算 loss

代码会先把 logits 变成概率：

```dart
final probs = softmax(logits);
```

然后取正确答案对应的概率：

```dart
probs[targetId]
```

loss 使用负对数：

```dart
losses.add(-probs[targetId].log());
```

直觉是：

- 正确 token 概率越高，loss 越小
- 正确 token 概率越低，loss 越大

## 第七步：反向传播

所有位置的 loss 会取平均：

```dart
final loss = sumValues(losses) * (1.0 / n);
```

然后调用：

```dart
loss.backward();
```

这一步会沿着计算图反向传播，把每个参数的 `grad` 算出来。

`grad` 的意思是：

```text
如果这个参数稍微变大一点，loss 会怎么变化
```

## 第八步：更新参数

代码使用 Adam 优化器更新参数。

可以先把它简单理解成：

```text
根据梯度，往降低 loss 的方向调整参数
```

每一步更新后，会把梯度清零：

```dart
p.grad = 0.0;
```

这样下一步训练不会混入上一步的梯度。

## 第九步：保存模型

训练结束后保存：

```dart
saveCheckpoint(modelPath, trainedSteps: numSteps);
```

默认输出：

```text
model.json
```

这个文件保存了：

- 模型版本
- 训练步数
- 模型配置
- 字符表
- 所有参数矩阵

推理时会读取这个文件，不需要重新训练。

## 常用训练命令

默认训练 1000 步：

```bash
dart run bin/train.dart
```

快速试跑：

```bash
Z1_DART_GPT_STEPS=10 dart run bin/train.dart
```

指定输入和输出：

```bash
Z1_DART_GPT_INPUT=input.txt \
Z1_DART_GPT_MODEL=name_model.json \
dart run bin/train.dart
```
