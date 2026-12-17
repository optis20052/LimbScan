import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:limb_capture/limb_capture.dart';
import 'package:limbscan/trace/trace_codec.dart';
import 'package:limbscan/trace/trace_recorder.dart';
import 'package:limbscan/trace/trace_store.dart';

import 'replay/trace_file.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('a session is recorded, saved, sent and read back', () async {
    final tmp = await Directory.systemTemp.createTemp('trace_test');
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger.setMockMethodCallHandler(
        const MethodChannel('plugins.flutter.io/path_provider'), (c) async => tmp.path);
    final sent = <String>[];
    final store = TraceStore(send: (f) async => sent.add(f.uri.pathSegments.last));
    final rec = TraceRecorder.start(store, {'hand': 'right'});
    expect(LimbCapture.tap, same(rec), reason: 'it taps the native boundary while open');
    rec.onEvent({'type': 'pose', 'pos': [1.0, 2.0, double.nan], 'mask': Uint8List.fromList([1, 2, 3])});
    rec.onCall('depth', {'uv': [0.5, 0.5]}, [0.4], null, 12);
    rec.onCall('capture', {'dir': '/x'}, null, PlatformException(code: 'not_tracking'), 3);
    rec.onCall('readLog', {'lines': 10}, 'a long log', null, 1);
    rec.mark('hint', {'text': 'Walk slowly to the left'});
    await rec.close(outcome: 'finished', scanId: 'abc');
    expect(LimbCapture.tap, isNull);
    await store.sendPending();
    expect(sent, hasLength(1));
    final f = File('${tmp.path}/traces/sent/${sent.single}');
    expect(f.existsSync(), isTrue);
    final t = TraceFile.load(f.path);
    expect(t.meta['hand'], 'right');
    final ev = traceDecode(t.of('ev').single['e']) as Map;
    expect((ev['pos'] as List)[2], isNaN);
    expect(ev['mask'], [1, 2, 3]);
    final calls = t.of('call').toList();
    expect(calls[0]['r'], [0.4]);
    expect(calls[1]['err'], 'not_tracking');
    expect(calls[2].containsKey('r'), isFalse, reason: 'the log is not kept');
    expect(t.of('mark').single['d'], {'text': 'Walk slowly to the left'});
    expect(t.end!['outcome'], 'finished');
    expect(t.end!['scan'], 'abc');
    await tmp.delete(recursive: true);
  });
}
