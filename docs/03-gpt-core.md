# 核心实现

核心代码在 [`../bin/gpt_core.dart`](../bin/gpt_core.dart)。这个文件同时包含自动求导、模型结构、训练、推理和 checkpoint。

## 先理解 `Value`

`Value` 是一个“会记录计算过程的数字”。

普通数字只知道自己的值：

```text
3.14
```

`Value` 还知道：

- `data`：当前数值
- `grad`：当前值对最终 loss 的梯度
- `_children`：这个值由哪些子节点算出来
- `_localGrads`：对每个子节点的局部导数

例如：

```dart
final z = x * y;
```

如果 `x` 和 `y` 都是 `Value`，那么 `z` 会记录：

```text
z.data = x.data * y.data
z 的孩子 = [x, y]
z 对 x 的局部导数 = y.data
z 对 y 的局部导数 = x.data
```

这就是反向传播能工作的原因。

## `backward()` 做了什么

`loss.backward()` 会：

1. 从 loss 出发，找到所有参与计算的 `Value`
2. 做一次拓扑排序，保证先处理后面的节点
3. 把 `loss.grad` 设为 `1.0`
4. 反向遍历计算图
5. 用链式法则把梯度累加到每个子节点

链式法则可以先这样理解：

```text
最终 loss 受 z 影响
z 又受 x 影响
所以 loss 也间接受 x 影响
```

## 参数矩阵

模型参数都存放在：

```dart
final stateDict = <String, List<List<Value>>>{};
```

它像一个字典，key 是参数名，value 是矩阵。

例如：

```text
wte
wpe
lm_head
layer0.attn_wq
layer0.attn_wk
layer0.attn_wv
layer0.attn_wo
layer0.mlp_fc1
layer0.mlp_fc2
```

每个矩阵里的元素都是 `Value`，所以它们都可以参与自动求导。

## embedding 是什么

字符 token 本身只是整数 id。模型不能直接理解整数，所以要查 embedding。

```dart
final tokEmb = stateDict['wte']![tokenId];
final posEmb = stateDict['wpe']![posId];
```

这里得到的是两个向量：

- token embedding：这个字符是谁
- position embedding：这个字符在第几个位置

然后相加：

```dart
var x = [for (var i = 0; i < nEmbd; i++) tokEmb[i] + posEmb[i]];
```

这样模型同时知道：

```text
当前位置是什么字符
这个字符出现在什么位置
```

## RMSNorm

`rmsnorm(x)` 是一种归一化。

它的直觉作用是：

```text
把向量的整体大小调整到比较稳定的范围
```

这样训练更稳定。

这个项目没有加可学习的 norm 权重，是为了保持代码简单。

## 线性层

`linear(x, w)` 表示矩阵乘向量。

输入是一个向量 `x`，权重是矩阵 `w`，输出是另一个向量。

很多神经网络层本质上都是：

```text
输出 = 权重矩阵 * 输入
```

在这个项目里，attention 和 MLP 都大量使用线性层。

## self-attention 的核心直觉

attention 的问题是：

```text
生成当前位置时，应该重点参考前面哪些位置？
```

每个位置会产生三种向量：

- query：我现在想找什么信息
- key：我这里有什么特征
- value：如果别人关注我，我能提供什么内容

当前 query 会和历史 key 做点积：

```dart
dot(qH, kH[t])
```

点积越大，说明当前位置越应该关注那个历史位置。

然后用 softmax 变成权重，再对 value 加权求和。

## 为什么有多个 head

`nHead = 4` 表示把 16 维向量拆成 4 组，每组 4 维。

每个 head 可以学习不同的关注方式。

直觉上：

```text
一个 head 可能关注开头
一个 head 可能关注上一个字符
一个 head 可能关注某种字符组合
```

这个项目很小，不一定真的学出清晰规律，但结构上是多头注意力。

## 因果注意力

语言模型不能偷看未来。

预测第 2 个字符时，只能看：

```text
BOS、第 1 个字符
```

不能看第 3 个字符。

这个项目通过按位置一步一步调用 `gpt()`，并把历史 key/value 放进缓存，实现了这种限制。

```dart
keys[li].add(k);
values[li].add(v);
```

当前位置只能访问已经加入缓存的历史内容。

## 残差连接

attention 后有残差连接：

```dart
x = [for (var i = 0; i < x.length; i++) x[i] + xResidual[i]];
```

MLP 后也有残差连接。

残差连接的直觉是：

```text
新计算结果可以在原信息基础上做修改，而不是完全覆盖原信息
```

这让深层网络更容易训练。虽然这里模型只有 1 层，但结构和 GPT 类似。

## MLP

attention 负责“看上下文”，MLP 负责“对当前位置的信息做非线性加工”。

这个项目的 MLP 是：

```text
RMSNorm -> Linear -> ReLU -> Linear -> Residual
```

第一层把维度从 `nEmbd` 放大到 `4 * nEmbd`，第二层再压回 `nEmbd`。

## logits 和 softmax

`gpt()` 最后返回 logits：

```dart
return linear(x, stateDict['lm_head']!);
```

logits 是每个 token 的原始分数。

softmax 会把分数转换成概率：

```dart
final probs = softmax(logits);
```

概率越大，模型越认为下一个 token 应该是它。

## checkpoint

`saveCheckpoint()` 会把模型保存成 JSON。

`loadCheckpoint()` 会把 JSON 读回来，并恢复：

- 字符表
- `bos`
- `vocabSize`
- 参数矩阵

加载时还会检查配置：

```dart
validateCheckpointConfig(config);
```

如果你改了模型结构，比如 `nEmbd` 或 `nHead`，旧 checkpoint 可能无法继续使用，需要重新训练。
