import 'dart:io';

import 'gpt_core.dart';

void main() {
  final modelPath =
      Platform.environment['Z1_DART_GPT_MODEL'] ?? 'split_runtime/model.json';
  final sampleCount = intFromEnvironment('Z1_DART_GPT_SAMPLES', 20);
  final temperature = doubleFromEnvironment('Z1_DART_GPT_TEMPERATURE', 0.5);

  loadCheckpoint(modelPath);

  print('model loaded: $modelPath');
  print('vocab size: $vocabSize');
  print('num params: ${params.length}');
  runInference(sampleCount: sampleCount, temperature: temperature);
}
