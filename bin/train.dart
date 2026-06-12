import 'dart:io';

import 'gpt_core.dart';

void main() {
  final inputPath = Platform.environment['Z1_DART_GPT_INPUT'] ?? 'input.txt';
  final modelPath =
      Platform.environment['Z1_DART_GPT_MODEL'] ?? 'split_runtime/model.json';
  final numSteps = intFromEnvironment('Z1_DART_GPT_STEPS', 1000);

  final docs = loadDocs(inputPath);
  docs.shuffle(rng);
  print('input: $inputPath');
  print('num docs: ${docs.length}');

  prepareTokenizer(docs);
  final charToId = buildCharToId();
  print('vocab size: $vocabSize');

  initNewModel();
  print('num params: ${params.length}');

  train(docs, charToId, numSteps);
  saveCheckpoint(modelPath, trainedSteps: numSteps);
  print('model saved: $modelPath');
}
