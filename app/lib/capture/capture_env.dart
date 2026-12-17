import 'dart:io';

import 'package:path_provider/path_provider.dart';

import '../api/limbscan_api.dart';
import '../config.dart';
import '../trace/trace.dart';
import '../trace/trace_recorder.dart';
import '../trace/trace_store.dart';

/// What the scan screen needs from outside it: the server, a folder for the photos and the recorder. The app uses
/// [CaptureEnv.live]; a test or a replay passes its own (a fake server, no files, no recording).
class CaptureEnv {
  CaptureEnv({required this.api, required this.trace, required this.tempDir, required this.makeDir});

  final LimbScanApi api;
  final Trace trace;
  final Future<String> Function() tempDir;
  final Future<void> Function(String path) makeDir;

  factory CaptureEnv.live(AppConfig config, {Map<String, Object?> meta = const {}}) {
    final api = LimbScanApi(config.serverUrl);
    return CaptureEnv(
      api: api,
      trace: openTrace(config, api, meta),
      tempDir: () async => (await getTemporaryDirectory()).path,
      makeDir: (p) => Directory(p).create(recursive: true),
    );
  }

  /// A recorder for one session, or none (left out of the build, or switched off in Settings).
  static Trace openTrace(AppConfig config, LimbScanApi api, Map<String, Object?> meta) {
    if (!traceBuild || !config.trace) return const NoTrace();
    final store = TraceStore(send: (f) => api.uploadTrace(f.path, f.uri.pathSegments.last));
    return TraceRecorder.start(store, {
      'hand': config.hand,
      'pose': config.pose,
      'voice': config.voice,
      ...meta,
    });
  }
}
