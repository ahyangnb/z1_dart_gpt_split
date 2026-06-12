# 教学文档目录

这组文档面向刚接触 GPT、自动求导和训练流程的新手。阅读目标不是把所有数学细节一次讲完，而是帮助你顺着代码看懂完整链路：

```text
input.txt -> token -> GPT 前向传播 -> loss -> backward -> 参数更新 -> model.json -> 推理生成
```

建议按下面顺序阅读：

1. [项目总览](01-project-overview.md)
2. [训练流程](02-training-flow.md)
3. [核心实现](03-gpt-core.md)
4. [推理流程](04-inference-flow.md)
5. [动手实验](05-learning-experiments.md)

对应的源码入口：

- [`../bin/train.dart`](../bin/train.dart)：训练入口
- [`../bin/infer.dart`](../bin/infer.dart)：推理入口
- [`../bin/gpt_core.dart`](../bin/gpt_core.dart)：模型、自动求导、训练、推理、checkpoint 的核心逻辑

这个项目刻意写得很小，便于学习。它不是高性能深度学习框架，也不是生产级 GPT，而是一个可以从头读懂的字符级教学模型。
