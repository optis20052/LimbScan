import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import 'replayer.dart';
import 'trace_file.dart';

/// Replays one recording from a phone through the current app:
///   flutter test test/replay/replay_test.dart --dart-define=TRACE=/path/trace_....jsonl.gz
/// (or tool/replay.sh). Prints what the app did then and what it does now, side by side, and writes it next to the
/// recording (.replay.txt).
const _path = String.fromEnvironment('TRACE');

void main() {
  testWidgets('replay $_path', (tester) async {
    final r = await replay(tester, TraceFile.load(_path));
    final text = '${r.summary()}\n\n${r.timeline()}';
    File('$_path.replay.txt').writeAsStringSync(text);
    // ignore: avoid_print
    print(text);
  }, skip: _path.isEmpty);
}
