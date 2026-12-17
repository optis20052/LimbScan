import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show PlatformException;
import 'package:limb_capture/limb_capture.dart';

import '../util/app_clock.dart';
import 'trace.dart';
import 'trace_codec.dart';
import 'trace_store.dart';

/// Records one session to a file (one JSON object a line, gzipped when done), see [Trace]. It taps the native
/// boundary ([LimbCapture.tap]) while open. Lines:
///   {k: head, w, v, meta}                         the session: app build, hand, pose, ...
///   {k: ev, w, e}                                 a native event (pose, hand, limb, error), as it arrived
///   {k: call, w, ms, m, a, r?, err?}              a native call made at w, answered ms later
///   {k: mark, w, t, d}                            something the app did (see Trace.mark)
///   {k: end, w, outcome, scan}
/// w: the app's clock (ms).
class TraceRecorder implements Trace, CaptureTap {
  TraceRecorder._(this._name, this._store);

  static const version = 1;
  // calls whose answers are not needed to replay (and are big)
  static const _noResult = {'readLog', 'lastCrash'};

  final String _name;
  final TraceStore _store;
  final List<String> _pending = [];
  IOSink? _sink;
  File? _file;
  Timer? _flush;
  Future<void>? _opening;
  bool _closed = false;

  /// Starts recording now (the file is opened in the background; nothing is lost meanwhile).
  static TraceRecorder start(TraceStore store, Map<String, Object?> meta) {
    final w = nowMs();
    final stamp = DateTime.fromMillisecondsSinceEpoch(w).toIso8601String().substring(0, 19).replaceAll(':', '-');
    final r = TraceRecorder._('trace_$stamp', store);
    r._add({'k': 'head', 'w': w, 'v': version, 'meta': meta});
    LimbCapture.tap = r;
    r._opening = r._open();
    return r;
  }

  Future<void> _open() async {
    try {
      final dir = await _store.dir();
      final f = File('${dir.path}/$_name.jsonl');
      _file = f;
      _sink = f.openWrite();
      _flush = Timer.periodic(const Duration(seconds: 2), (_) => _write());
      _write();
    } catch (e) {
      debugPrint('LimbScan trace: cannot record ($e)');
    }
  }

  void _add(Map<String, Object?> line) {
    if (_closed) return;
    _pending.add(jsonEncode(line));
  }

  void _write() {
    final s = _sink;
    if (s == null || _pending.isEmpty) return;
    s.writeAll(_pending, '\n');
    s.write('\n');
    _pending.clear();
  }

  @override
  void onEvent(Map<Object?, Object?> event) => _add({'k': 'ev', 'w': nowMs(), 'e': traceEncode(event)});

  @override
  void onCall(String method, Object? args, Object? result, Object? error, int ms) => _add({
        'k': 'call',
        'w': nowMs() - ms,
        'ms': ms,
        'm': method,
        'a': traceEncode(args),
        if (!_noResult.contains(method)) 'r': traceEncode(result),
        if (error != null) 'err': error is PlatformException ? error.code : '$error',
      });

  /// Copied next to the recording, in <name>_files/ (kept on the phone, not sent: for `adb pull`).
  @override
  Future<void> attach(String path, String name) async {
    if (_closed) return;
    try {
      final dir = await Directory('${(await _store.dir()).path}/${_name}_files').create(recursive: true);
      await File(path).copy('${dir.path}/$name');
      mark('file', {'name': name});
    } catch (e) {
      debugPrint('LimbScan trace: file not kept ($e)');
    }
  }

  @override
  void mark(String kind, [Map<String, Object?> data = const {}]) =>
      _add({'k': 'mark', 'w': nowMs(), 't': kind, 'd': traceEncode(data)});

  @override
  Future<void> close({required String outcome, String? scanId}) async {
    if (_closed) return;
    _add({'k': 'end', 'w': nowMs(), 'outcome': outcome, 'scan': scanId});
    _closed = true;
    if (identical(LimbCapture.tap, this)) LimbCapture.tap = null;
    try {
      await _opening; // a session closed at once: the file may still be opening
      _flush?.cancel();
      _write();
      await _sink?.close();
      final f = _file;
      if (f == null) return;
      final gz = File('${f.path}.gz');
      await gz.writeAsBytes(gzip.encode(await f.readAsBytes()));
      await f.delete();
      debugPrint('LimbScan trace: saved ${gz.path} ($outcome)');
      unawaited(_store.sendPending());
    } catch (e) {
      debugPrint('LimbScan trace: not saved ($e)');
    }
  }
}
