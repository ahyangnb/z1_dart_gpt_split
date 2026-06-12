# z1_dart_gpt_split

这个项目把原来“训练完成后立刻推理”的流程拆成两个入口：

- `bin/train.dart`：读取 `input.txt`，训练模型，并保存 checkpoint 文件。
- `bin/infer.dart`：加载已经保存的 checkpoint 文件，直接生成结果，不再重新训练。
- `bin/gpt_core.dart`：训练和推理共用的极小 GPT、自动求导、采样和 checkpoint 逻辑。

默认 checkpoint 路径是：

```text
model.json
```

这个文件是训练产物，已在 `.gitignore` 里忽略。

## 训练

默认训练 1000 步，并输出 `model.json`：

```bash
dart run bin/train.dart
```

快速试跑可以减少步数：

```bash
Z1_DART_GPT_STEPS=10 dart run bin/train.dart
```

也可以指定输入和模型输出位置：

```bash
Z1_DART_GPT_INPUT=input.txt \
Z1_DART_GPT_MODEL=name_model.json \
dart run bin/train.dart
```

## 推理

推理只加载模型文件，不会训练：

```bash
dart run bin/infer.dart
```

也可以指定模型、生成数量和温度：

```bash
Z1_DART_GPT_MODEL=name_model.json \
Z1_DART_GPT_SAMPLES=5 \
Z1_DART_GPT_TEMPERATURE=0.7 \
dart run bin/infer.dart
```

## 推荐流程

第一次或数据变化后：

```bash
Z1_DART_GPT_STEPS=1000 dart run bin/train.dart
```

之后反复生成结果：

```bash
dart run bin/infer.dart
```

## 学习文档

面向新手的分章教学文档见 [`docs/README.md`](docs/README.md)。

# 训练后内容截图
![img.png](img.png)
