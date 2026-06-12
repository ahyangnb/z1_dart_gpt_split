# 动手实验

理解这个项目最好的方式是改一点、跑一下、观察变化。下面这些实验都围绕现有代码，不需要引入额外依赖。

## 实验 1：先快速跑通

先准备 `input.txt`，每行一条样本。

例如：

```text
小明
小红
小刚
小华
```

快速训练 10 步：

```bash
Z1_DART_GPT_STEPS=10 dart run bin/train.dart
```

然后推理：

```bash
dart run bin/infer.dart
```

观察点：

- 是否生成了 `model.json`
- loss 是否能正常打印
- 推理是否能输出样本

## 实验 2：增加训练步数

训练 10 步：

```bash
Z1_DART_GPT_STEPS=10 dart run bin/train.dart
```

训练 1000 步：

```bash
Z1_DART_GPT_STEPS=1000 dart run bin/train.dart
```

比较两次推理结果：

```bash
dart run bin/infer.dart
```

观察点：

- 训练步数多时，生成结果是否更像训练数据
- loss 是否整体更低
- 是否出现过拟合，也就是总生成很接近训练样本

## 实验 3：调整 temperature

保守生成：

```bash
Z1_DART_GPT_TEMPERATURE=0.3 dart run bin/infer.dart
```

随机生成：

```bash
Z1_DART_GPT_TEMPERATURE=1.2 dart run bin/infer.dart
```

观察点：

- temperature 小时，结果是否更重复
- temperature 大时，结果是否更多样
- temperature 太大时，结果是否更容易奇怪

## 实验 4：换训练数据

把 `input.txt` 换成另一类数据。

例如中文名字：

```text
小明
小红
志强
建国
美玲
```

或者短句：

```text
春天来了
天气很好
我喜欢学习
```

重新训练：

```bash
dart run bin/train.dart
```

再推理：

```bash
dart run bin/infer.dart
```

观察点：

- 生成结果是否跟训练数据风格接近
- 字符表变化后，旧 `model.json` 是否应该重新训练

重要提醒：换训练数据后，最好重新训练。因为字符表和模型参数都依赖训练数据。

## 实验 5：保存多个模型

训练一个模型：

```bash
Z1_DART_GPT_MODEL=name_model_100.json \
Z1_DART_GPT_STEPS=100 \
dart run bin/train.dart
```

训练另一个模型：

```bash
Z1_DART_GPT_MODEL=name_model_1000.json \
Z1_DART_GPT_STEPS=1000 \
dart run bin/train.dart
```

分别推理：

```bash
Z1_DART_GPT_MODEL=name_model_100.json dart run bin/infer.dart
```

```bash
Z1_DART_GPT_MODEL=name_model_1000.json dart run bin/infer.dart
```

观察点：

- 不同训练步数下，模型效果有什么区别
- 保存多个 checkpoint 是否方便比较实验

## 实验 6：观察模型大小

打开 `model.json`，观察里面的结构。

重点看：

- `config`
- `uChars`
- `stateDict`

你会看到所有参数本质上都是数字矩阵。

这有助于建立一个直觉：

```text
训练模型 = 调整大量数字
保存模型 = 保存这些数字
推理模型 = 读取这些数字做计算
```

## 实验 7：修改模型配置

可以尝试修改 `gpt_core.dart` 顶部参数：

```dart
const nLayer = 1;
const nEmbd = 16;
const blockSize = 16;
const nHead = 4;
```

比如把 `nEmbd` 改大：

```dart
const nEmbd = 32;
```

注意：

- 改模型配置后，需要重新训练
- 旧 checkpoint 通常不能继续加载
- 参数变多后，训练会变慢

观察点：

- 参数数量是否变多
- 训练速度是否变慢
- 生成质量是否有变化

## 实验 8：阅读 loss

训练时会打印：

```text
step    1 / 1000 | loss 1.2345
```

loss 可以先简单理解成：

```text
模型预测错误的程度
```

一般来说，训练过程中 loss 下降表示模型在学习。

不过小数据、小模型下 loss 可能波动，不必期待每一步都下降。

## 推荐学习路径

如果你是第一次学习，建议这样做：

1. 不改代码，跑通训练和推理
2. 改训练步数，看 loss 和结果变化
3. 改 temperature，看随机程度变化
4. 换 `input.txt`，看模型如何学习新风格
5. 最后再改 `nEmbd`、`nHead` 等模型配置

每次只改一个变量，更容易知道变化来自哪里。
