import 'dart:collection';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

// 固定种子，便于复现实验结果。
final rng = math.Random(42);

const checkpointVersion = 1;
const nLayer = 1;
const nEmbd = 16;
const blockSize = 16;
const nHead = 4;
const headDim = nEmbd ~/ nHead;

late List<String> uChars;
late int bos;
late int vocabSize;
late List<Value> params;

final stateDict = <String, List<List<Value>>>{};

// 标量自动求导节点：保存数值、梯度和局部导数。
class Value {
  Value(num data, [List<Value>? children, List<double>? localGrads])
      : data = data.toDouble(),
        _children = children ?? const <Value>[],
        _localGrads = localGrads ?? const <double>[];

  double data;
  double grad = 0.0;
  final List<Value> _children;
  final List<double> _localGrads;

  Value operator +(Object other) {
    final o = _asValue(other);
    return Value(data + o.data, <Value>[this, o], <double>[1.0, 1.0]);
  }

  Value operator *(Object other) {
    final o = _asValue(other);
    return Value(data * o.data, <Value>[this, o], <double>[o.data, data]);
  }

  Value operator -() => this * -1.0;

  Value operator -(Object other) => this + (-_asValue(other));

  Value operator /(Object other) => this * _asValue(other).pow(-1.0);

  Value pow(double exponent) {
    final out = math.pow(data, exponent).toDouble();
    final localGrad = exponent * math.pow(data, exponent - 1).toDouble();
    return Value(out, <Value>[this], <double>[localGrad]);
  }

  Value log() => Value(math.log(data), <Value>[this], <double>[1.0 / data]);

  Value exp() {
    final out = math.exp(data);
    return Value(out, <Value>[this], <double>[out]);
  }

  Value relu() {
    return Value(
      math.max(0.0, data),
      <Value>[this],
      <double>[data > 0.0 ? 1.0 : 0.0],
    );
  }

  // 反向传播：拓扑排序后按链式法则累加梯度。
  void backward() {
    final topo = <Value>[];
    final visited = HashSet<Value>.identity();

    void buildTopo(Value v) {
      if (visited.add(v)) {
        for (final child in v._children) {
          buildTopo(child);
        }
        topo.add(v);
      }
    }

    buildTopo(this);
    grad = 1.0;

    for (final v in topo.reversed) {
      for (var i = 0; i < v._children.length; i++) {
        v._children[i].grad += v._localGrads[i] * v.grad;
      }
    }
  }
}

Value _asValue(Object other) {
  if (other is Value) return other;
  if (other is num) return Value(other);
  throw ArgumentError.value(other, 'other', 'Expected a Value or num.');
}

List<String> loadDocs(String path) {
  final file = File(path);
  if (!file.existsSync()) {
    throw StateError(
      'Missing $path. Create it in the project root, one sample per line.',
    );
  }

  final docs = file
      .readAsLinesSync()
      .map((line) => line.trim())
      .where((line) => line.isNotEmpty)
      .toList();
  if (docs.isEmpty) {
    throw StateError('$path is empty. Add one training sample per line.');
  }
  return docs;
}

int intFromEnvironment(String name, int defaultValue) {
  final raw = Platform.environment[name];
  if (raw == null) return defaultValue;
  final parsed = int.tryParse(raw);
  return parsed == null || parsed < 1 ? defaultValue : parsed;
}

double doubleFromEnvironment(String name, double defaultValue) {
  final raw = Platform.environment[name];
  if (raw == null) return defaultValue;
  final parsed = double.tryParse(raw);
  return parsed == null || parsed <= 0 ? defaultValue : parsed;
}

List<String> charsOf(String s) {
  return s.runes.map(String.fromCharCode).toList();
}

void prepareTokenizer(List<String> docs) {
  uChars = docs.expand(charsOf).toSet().toList()..sort();
  bos = uChars.length;
  vocabSize = uChars.length + 1;
}

Map<String, int> buildCharToId() {
  return {for (var i = 0; i < uChars.length; i++) uChars[i]: i};
}

double randomGaussian(double mean, double std) {
  var u1 = 0.0;
  while (u1 == 0.0) {
    u1 = rng.nextDouble();
  }
  final u2 = rng.nextDouble();
  final z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2);
  return mean + std * z0;
}

// 参数矩阵用小的高斯噪声初始化。
List<List<Value>> matrix(int nout, int nin, [double std = 0.08]) {
  return List.generate(
    nout,
    (_) => List.generate(nin, (_) => Value(randomGaussian(0.0, std))),
  );
}

List<String> stateKeys() {
  final keys = <String>['wte', 'wpe', 'lm_head'];
  for (var i = 0; i < nLayer; i++) {
    keys.addAll([
      'layer$i.attn_wq',
      'layer$i.attn_wk',
      'layer$i.attn_wv',
      'layer$i.attn_wo',
      'layer$i.mlp_fc1',
      'layer$i.mlp_fc2',
    ]);
  }
  return keys;
}

void initNewModel() {
  stateDict.clear();
  stateDict['wte'] = matrix(vocabSize, nEmbd);
  stateDict['wpe'] = matrix(blockSize, nEmbd);
  stateDict['lm_head'] = matrix(vocabSize, nEmbd);

  for (var i = 0; i < nLayer; i++) {
    stateDict['layer$i.attn_wq'] = matrix(nEmbd, nEmbd);
    stateDict['layer$i.attn_wk'] = matrix(nEmbd, nEmbd);
    stateDict['layer$i.attn_wv'] = matrix(nEmbd, nEmbd);
    stateDict['layer$i.attn_wo'] = matrix(nEmbd, nEmbd);
    stateDict['layer$i.mlp_fc1'] = matrix(4 * nEmbd, nEmbd);
    stateDict['layer$i.mlp_fc2'] = matrix(nEmbd, 4 * nEmbd);
  }

  params = collectParams();
}

List<Value> collectParams() {
  return [
    for (final key in stateKeys())
      for (final row in stateDict[key]!)
        for (final p in row) p,
  ];
}

List<Value> linear(List<Value> x, List<List<Value>> w) {
  return [for (final row in w) dot(row, x)];
}

Value dot(List<Value> a, List<Value> b) {
  if (a.isEmpty) return Value(0.0);
  var out = a[0] * b[0];
  for (var i = 1; i < a.length; i++) {
    out = out + (a[i] * b[i]);
  }
  return out;
}

Value sumValues(Iterable<Value> values) {
  final iterator = values.iterator;
  if (!iterator.moveNext()) return Value(0.0);

  var total = iterator.current;
  while (iterator.moveNext()) {
    total = total + iterator.current;
  }
  return total;
}

List<Value> softmax(List<Value> logits) {
  final maxVal = logits.map((val) => val.data).reduce(math.max);
  final exps = [for (final val in logits) (val - maxVal).exp()];
  final total = sumValues(exps);
  return [for (final e in exps) e / total];
}

List<Value> rmsnorm(List<Value> x) {
  final ms = sumValues([for (final xi in x) xi * xi]) / x.length;
  final scale = (ms + 1e-5).pow(-0.5);
  return [for (final xi in x) xi * scale];
}

// 单步 GPT 前向：输入当前 token，输出下一个 token 的 logits。
List<Value> gpt(
  int tokenId,
  int posId,
  List<List<List<Value>>> keys,
  List<List<List<Value>>> values,
) {
  final tokEmb = stateDict['wte']![tokenId];
  final posEmb = stateDict['wpe']![posId];
  var x = [for (var i = 0; i < nEmbd; i++) tokEmb[i] + posEmb[i]];
  x = rmsnorm(x);

  // 每层包含注意力块和 MLP 块，各自带残差连接。
  for (var li = 0; li < nLayer; li++) {
    final xResidual = x;
    x = rmsnorm(x);

    final q = linear(x, stateDict['layer$li.attn_wq']!);
    final k = linear(x, stateDict['layer$li.attn_wk']!);
    final v = linear(x, stateDict['layer$li.attn_wv']!);
    keys[li].add(k);
    values[li].add(v);

    // 用历史 key/value 缓存实现因果注意力。
    final xAttn = <Value>[];
    for (var h = 0; h < nHead; h++) {
      final hs = h * headDim;
      final qH = q.sublist(hs, hs + headDim);
      final kH = [for (final ki in keys[li]) ki.sublist(hs, hs + headDim)];
      final vH = [for (final vi in values[li]) vi.sublist(hs, hs + headDim)];

      final attnLogits = [
        for (var t = 0; t < kH.length; t++) dot(qH, kH[t]) / math.sqrt(headDim),
      ];
      final attnWeights = softmax(attnLogits);

      final headOut = [
        for (var j = 0; j < headDim; j++)
          sumValues([
            for (var t = 0; t < vH.length; t++) attnWeights[t] * vH[t][j],
          ]),
      ];
      xAttn.addAll(headOut);
    }

    x = linear(xAttn, stateDict['layer$li.attn_wo']!);
    x = [for (var i = 0; i < x.length; i++) x[i] + xResidual[i]];

    // 前馈网络：RMSNorm -> Linear -> ReLU -> Linear -> Residual。
    final mlpResidual = x;
    x = rmsnorm(x);
    x = linear(x, stateDict['layer$li.mlp_fc1']!);
    x = [for (final xi in x) xi.relu()];
    x = linear(x, stateDict['layer$li.mlp_fc2']!);
    x = [for (var i = 0; i < x.length; i++) x[i] + mlpResidual[i]];
  }

  return linear(x, stateDict['lm_head']!);
}

// 训练循环：逐个名字构造序列，最小化下一个字符损失。
void train(List<String> docs, Map<String, int> charToId, int numSteps) {
  const learningRate = 0.01;
  const beta1 = 0.85;
  const beta2 = 0.99;
  const epsAdam = 1e-8;

  final m = List.filled(params.length, 0.0);
  final v = List.filled(params.length, 0.0);

  for (var step = 0; step < numSteps; step++) {
    final doc = docs[step % docs.length];
    final tokens = <int>[
      bos,
      for (final ch in charsOf(doc)) charToId[ch]!,
      bos,
    ];
    final n = math.min(blockSize, tokens.length - 1);

    final keys = List.generate(nLayer, (_) => <List<Value>>[]);
    final values = List.generate(nLayer, (_) => <List<Value>>[]);
    final losses = <Value>[];

    for (var posId = 0; posId < n; posId++) {
      final tokenId = tokens[posId];
      final targetId = tokens[posId + 1];
      final logits = gpt(tokenId, posId, keys, values);
      final probs = softmax(logits);
      losses.add(-probs[targetId].log());
    }

    final loss = sumValues(losses) * (1.0 / n);
    loss.backward();

    // Adam 更新参数后清零梯度，进入下一步。
    final lrT = learningRate * (1.0 - step / numSteps);
    for (var i = 0; i < params.length; i++) {
      final p = params[i];
      m[i] = beta1 * m[i] + (1.0 - beta1) * p.grad;
      v[i] = beta2 * v[i] + (1.0 - beta2) * p.grad * p.grad;

      final mHat = m[i] / (1.0 - math.pow(beta1, step + 1));
      final vHat = v[i] / (1.0 - math.pow(beta2, step + 1));
      p.data -= lrT * mHat / (math.sqrt(vHat) + epsAdam);
      p.grad = 0.0;
    }

    stdout.write(
      'step ${(step + 1).toString().padLeft(4)} / '
      '${numSteps.toString().padLeft(4)} | '
      'loss ${loss.data.toStringAsFixed(4)}\r',
    );
  }
  stdout.writeln();
}

// 推理阶段从 BOS 开始，按概率采样直到再次生成 BOS。
void runInference({int sampleCount = 20, double temperature = 0.5}) {
  print('--- 推理结果（生成的中文名字）---');

  for (var sampleIdx = 0; sampleIdx < sampleCount; sampleIdx++) {
    final keys = List.generate(nLayer, (_) => <List<Value>>[]);
    final values = List.generate(nLayer, (_) => <List<Value>>[]);
    var tokenId = bos;
    final sample = <String>[];

    for (var posId = 0; posId < blockSize; posId++) {
      final logits = gpt(tokenId, posId, keys, values);
      final probs = softmax([for (final l in logits) l / temperature]);
      tokenId = sampleWeighted([for (final p in probs) p.data]);
      if (tokenId == bos) break;
      sample.add(uChars[tokenId]);
    }

    print('样本 ${(sampleIdx + 1).toString().padLeft(2)}: ${sample.join()}');
  }
}

// 简单的按权重采样，输入是 softmax 后的概率。
int sampleWeighted(List<double> weights) {
  final total = weights.fold(0.0, (sum, weight) => sum + weight);
  var draw = rng.nextDouble() * total;

  for (var i = 0; i < weights.length; i++) {
    draw -= weights[i];
    if (draw <= 0.0) return i;
  }
  return weights.length - 1;
}

void saveCheckpoint(String path, {required int trainedSteps}) {
  final file = File(path);
  final parent = file.parent;
  if (parent.path != '.') {
    parent.createSync(recursive: true);
  }

  final checkpoint = <String, Object?>{
    'version': checkpointVersion,
    'trainedSteps': trainedSteps,
    'config': {
      'nLayer': nLayer,
      'nEmbd': nEmbd,
      'blockSize': blockSize,
      'nHead': nHead,
    },
    'uChars': uChars,
    'stateDict': {
      for (final key in stateKeys())
        key: [
          for (final row in stateDict[key]!)
            [for (final value in row) value.data],
        ],
    },
  };

  file.writeAsStringSync(
    const JsonEncoder.withIndent('  ').convert(checkpoint),
  );
}

void loadCheckpoint(String path) {
  final file = File(path);
  if (!file.existsSync()) {
    throw StateError(
      'Missing checkpoint $path. Run split_runtime/train.dart first.',
    );
  }

  final decoded = jsonDecode(file.readAsStringSync());
  if (decoded is! Map<String, dynamic>) {
    throw StateError('Invalid checkpoint format: top-level JSON is not a map.');
  }
  if (decoded['version'] != checkpointVersion) {
    throw StateError(
      'Unsupported checkpoint version: ${decoded['version']}',
    );
  }

  final config = decoded['config'];
  if (config is! Map<String, dynamic>) {
    throw StateError('Invalid checkpoint format: missing config map.');
  }
  validateCheckpointConfig(config);

  final rawChars = decoded['uChars'];
  if (rawChars is! List) {
    throw StateError('Invalid checkpoint format: missing uChars list.');
  }
  uChars = [for (final ch in rawChars) ch as String];
  bos = uChars.length;
  vocabSize = uChars.length + 1;

  final rawState = decoded['stateDict'];
  if (rawState is! Map<String, dynamic>) {
    throw StateError('Invalid checkpoint format: missing stateDict map.');
  }

  stateDict.clear();
  for (final key in stateKeys()) {
    final rawMatrix = rawState[key];
    if (rawMatrix is! List) {
      throw StateError('Invalid checkpoint format: missing matrix $key.');
    }
    stateDict[key] = decodeMatrix(key, rawMatrix);
  }
  validateLoadedState();
  params = collectParams();
}

void validateCheckpointConfig(Map<String, dynamic> config) {
  final expected = {
    'nLayer': nLayer,
    'nEmbd': nEmbd,
    'blockSize': blockSize,
    'nHead': nHead,
  };

  for (final entry in expected.entries) {
    if (config[entry.key] != entry.value) {
      throw StateError(
        'Checkpoint ${entry.key}=${config[entry.key]} does not match '
        'this code (${entry.value}).',
      );
    }
  }
}

List<List<Value>> decodeMatrix(String key, List rawMatrix) {
  final result = <List<Value>>[];
  for (final rawRow in rawMatrix) {
    if (rawRow is! List) {
      throw StateError('Invalid checkpoint format: matrix $key has a bad row.');
    }
    result.add([
      for (final rawValue in rawRow)
        if (rawValue is num)
          Value(rawValue)
        else
          throw StateError(
            'Invalid checkpoint format: matrix $key has a non-number value.',
          ),
    ]);
  }
  return result;
}

void validateLoadedState() {
  final shapes = expectedShapes();
  for (final entry in shapes.entries) {
    final mat = stateDict[entry.key];
    if (mat == null) {
      throw StateError('Invalid checkpoint format: missing ${entry.key}.');
    }

    final expectedRows = entry.value[0];
    final expectedCols = entry.value[1];
    final rowsOk = mat.length == expectedRows;
    final colsOk = mat.every((row) => row.length == expectedCols);
    if (!rowsOk || !colsOk) {
      throw StateError(
        'Invalid checkpoint shape for ${entry.key}: expected '
        '$expectedRows x $expectedCols.',
      );
    }
  }
}

Map<String, List<int>> expectedShapes() {
  final shapes = <String, List<int>>{
    'wte': [vocabSize, nEmbd],
    'wpe': [blockSize, nEmbd],
    'lm_head': [vocabSize, nEmbd],
  };

  for (var i = 0; i < nLayer; i++) {
    shapes['layer$i.attn_wq'] = [nEmbd, nEmbd];
    shapes['layer$i.attn_wk'] = [nEmbd, nEmbd];
    shapes['layer$i.attn_wv'] = [nEmbd, nEmbd];
    shapes['layer$i.attn_wo'] = [nEmbd, nEmbd];
    shapes['layer$i.mlp_fc1'] = [4 * nEmbd, nEmbd];
    shapes['layer$i.mlp_fc2'] = [nEmbd, 4 * nEmbd];
  }
  return shapes;
}
