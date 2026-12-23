import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/capture/capture_env.dart';
import 'package:limbscan/config.dart';
import 'package:limbscan/screens/capture_screen.dart';
import 'package:limbscan/theme.dart';
import 'package:limbscan/trace/trace.dart';
import 'package:limbscan/trace/trace_codec.dart';
import 'package:limbscan/util/app_clock.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'fake_api.dart';
import 'trace_file.dart';

/// Replays a recording through the real scan screen: the native events go in at the times they came, the native calls
/// are answered from the recording (or made up from the tracking when the app now asks for something it did not then:
/// a photo at another moment), and what the app does is collected. The app's own logic runs unchanged, on the test's
/// fake clock, so a change to the app can be tried on a real walk without walking it again.

/// One thing the app did (a Trace mark), at [ms] from the start of the session.
class Mark {
  Mark(this.ms, this.kind, this.data);
  final int ms;
  final String kind;
  final Map<String, dynamic> data;

  String get text => switch (kind) {
        'hint' => '${data['text']}${data['tone'] == 'warn' ? ' [!]' : ''}',
        'say' => '"${data['text']}"',
        'stage' => '${data['stage']}',
        'shot' => '#${data['n']} at ${_n(data['pos'])} deg (dot ${data['dot']})',
        'plan' => 'start ${_n(data['origin'])}, way ${data['walkDir']}, palm ${_n(data['palm'])}, '
            'thumb ${_n(data['thumb'])}, phone ${_n(data['startAz'])}, seen from ${_n(data['phiAt'])} now ${_n(data['phiNow'])}',
        _ => '$data',
      };

  static String _n(Object? v) => v is num ? v.toStringAsFixed(0) : '-';
}

class _MemoryTrace implements Trace {
  _MemoryTrace(this.start);
  final int start;
  final List<Mark> marks = [];
  String? outcome;

  @override
  void mark(String kind, [Map<String, Object?> data = const {}]) =>
      marks.add(Mark(nowMs() - start, kind, Map<String, dynamic>.from(traceEncode(data) as Map)));

  @override
  Future<void> attach(String path, String name) async {}

  @override
  Future<void> close({required String outcome, String? scanId}) async => this.outcome = outcome;
}

/// The native calls of a recording, to answer the replayed app's.
class _Calls {
  _Calls(TraceFile t) {
    for (final c in t.of('call')) {
      (_by[c['m'] as String] ??= []).add(c);
    }
  }

  final Map<String, List<Map<String, dynamic>>> _by = {};
  final Set<Map<String, dynamic>> _used = {};
  final Map<String, int> made = {}, invented = {};
  Map<Object?, Object?>? pose; // the latest tracking event delivered

  /// The recorded call of [m] nearest in time (trace ms [w]) within 2.5 s, unused ones first; [like] filters.
  Map<String, dynamic>? _nearest(String m, int w, {bool Function(Map<String, dynamic>)? like, bool once = false}) {
    Map<String, dynamic>? best;
    var bd = 2500;
    for (final c in _by[m] ?? const <Map<String, dynamic>>[]) {
      if (once && _used.contains(c)) continue;
      if (like != null && !like(c)) continue;
      final d = ((c['w'] as int) - w).abs();
      if (d < bd) {
        bd = d;
        best = c;
      }
    }
    if (best != null && once) _used.add(best);
    return best;
  }

  Future<Object?> answer(MethodCall call, int w) async {
    final m = call.method;
    made[m] = (made[m] ?? 0) + 1;
    final rec = switch (m) {
      'capture' => _nearest(m, w, once: true),
      'depth' => _nearest(m, w,
          like: (c) => ((c['a'] as Map?)?['uv'] as List?)?.length == ((call.arguments as Map)['uv'] as List).length),
      'readLog' || 'lastCrash' => null,
      _ => _nearest(m, w),
    };
    if (rec != null) {
      await Future<void>.delayed(Duration(milliseconds: (rec['ms'] as int? ?? 0).clamp(0, 20000)));
      final err = rec['err'];
      if (err != null) throw PlatformException(code: '$err');
      return traceDecode(rec['r']);
    }
    invented[m] = (invented[m] ?? 0) + 1;
    switch (m) {
      case 'capture':
        await Future<void>.delayed(const Duration(milliseconds: 120));
        return _photo();
      case 'depth':
        await Future<void>.delayed(const Duration(milliseconds: 30));
        return List<double>.filled(((call.arguments as Map)['uv'] as List).length ~/ 2, 0);
      case 'previewFrame':
        throw PlatformException(code: 'replay');
      default:
        return null;
    }
  }

  /// A photo where the phone is now (the recording has none then): its pose from the tracking.
  Map<String, Object?> _photo() {
    final p = pose;
    if (p == null) throw PlatformException(code: 'not_tracking');
    List<double> v(Object? o) => [for (final x in o as List) (x as num).toDouble()];
    final pos = v(p['pos']), f = v(p['fwd']), r = v(p['right']);
    // camera axes: x right, y up, z back (= -forward); up = back x right
    final b = [-f[0], -f[1], -f[2]];
    final u = [b[1] * r[2] - b[2] * r[1], b[2] * r[0] - b[0] * r[2], b[0] * r[1] - b[1] * r[0]];
    return {
      'path': '/replay/photo.jpg',
      'width': 1080,
      'height': 1920,
      'pose': [r[0], r[1], r[2], 0.0, u[0], u[1], u[2], 0.0, b[0], b[1], b[2], 0.0, pos[0], pos[1], pos[2], 1.0],
      'K': [1300.0, 1300.0, 540.0, 960.0],
      'sharpness': 100.0,
      't': p['t'],
      'src': 'replay',
    };
  }
}

/// What a replay gave, next to what the recording says happened.
class ReplayReport {
  ReplayReport(this.name, this.recorded, this.replayed, this.api, this.calls, this.recordedEnd);
  final String name;
  final List<Mark> recorded, replayed;
  final FakeApi api;
  final _Calls calls;
  final Map<String, dynamic>? recordedEnd;

  List<Mark> of(String kind, {bool replay = true}) => [for (final m in replay ? replayed : recorded) if (m.kind == kind) m];
  int get photos => of('shot').length;
  bool get finished => api.started;
  String? get lastStage => of('stage').lastOrNull?.data['stage'] as String?;
  bool saidHint(String part) => of('hint').any((m) => (m.data['text'] as String).contains(part));

  String summary() {
    final rs = of('shot', replay: false).length;
    return [
      'replay of $name',
      '  recorded: ${recorded.isEmpty ? 'no app marks (older recording)' : '$rs photos, '
          'last stage ${of('stage', replay: false).lastOrNull?.data['stage']}'}, ended ${recordedEnd?['outcome'] ?? '?'}',
      '  replay:   $photos photos, last stage $lastStage, ${finished ? 'FINISHED (sent for processing)' : 'not finished'}',
      '  native calls made: ${calls.made}; answered without a recording: ${calls.invented}',
    ].join('\n');
  }

  /// Both runs, side by side in time ([kinds] only; consecutive repeats folded).
  String timeline({Set<String> kinds = const {'stage', 'hint', 'say', 'plan', 'shot'}}) {
    final all = [
      for (final m in recorded) if (kinds.contains(m.kind)) ('rec', m),
      for (final m in replayed) if (kinds.contains(m.kind)) ('new', m),
    ]..sort((a, b) => a.$2.ms.compareTo(b.$2.ms));
    final out = StringBuffer();
    String? last;
    for (final (who, m) in all) {
      final line = '${m.kind.padRight(5)} ${m.text}';
      if ('$who $line' == last) continue;
      last = '$who $line';
      out.writeln('${(m.ms / 1000).toStringAsFixed(1).padLeft(6)}s  ${who == 'rec' ? 'REC' : 'NEW'}  $line');
    }
    return out.toString();
  }
}


/// Replays [t] in [tester]. [settings] override the recorded hand/pose/voice; [look] is called after every event with
/// the time (ms), to look at the screen.
Future<ReplayReport> replay(WidgetTester tester, TraceFile t,
    {Map<String, Object> settings = const {}, Future<void> Function(int ms)? look}) async {
  final meta = t.meta;
  SharedPreferences.setMockInitialValues({
    'server': 'http://replay.invalid',
    'pose': (meta['pose'] as String?) ?? 'upright',
    'hand': ?meta['hand'] as String?,
    'voice': true,
    'trace': false,
    ...settings,
  });
  final config = await AppConfig.load();
  final messenger = tester.binding.defaultBinaryMessenger;
  final calls = _Calls(t);
  final start = nowMs();
  int traceNow() => t.t0 + nowMs() - start;
  messenger.setMockMethodCallHandler(const MethodChannel('limb_capture'), (c) => calls.answer(c, traceNow()));
  messenger.setMockMethodCallHandler(const MethodChannel('flutter_tts'), (c) async => 1);
  // the native event stream: its listen/cancel calls answered, its events sent in as the engine sends them
  messenger.setMockMethodCallHandler(const MethodChannel('limb_capture/pose'), (c) async => null);
  tester.view.physicalSize = const Size(1080, 2400);
  tester.view.devicePixelRatio = 2.625;
  debugDefaultTargetPlatformOverride = TargetPlatform.fuchsia; // no native camera view in a test
  final api = FakeApi();
  final trace = _MemoryTrace(start);
  try {
    await tester.pumpWidget(MaterialApp(
      debugShowCheckedModeBanner: false,
      theme: buildTheme(),
      home: CaptureScreen(
        config: config,
        env: CaptureEnv(api: api, trace: trace, tempDir: () async => '/replay', makeDir: (_) async {}),
      ),
    ));
    var at = 0;
    for (final l in t.lines) {
      if (l['k'] != 'ev') continue;
      final due = (l['w'] as int) - t.t0;
      if (due > at) {
        await tester.pump(Duration(milliseconds: due - at));
        at = due;
      }
      final e = traceDecode(l['e']) as Map<Object?, Object?>;
      if (e['type'] == 'pose') calls.pose = e;
      await messenger.handlePlatformMessage(
          'limb_capture/pose', const StandardMethodCodec().encodeSuccessEnvelope(e), (_) {});
      await look?.call(at);
    }
    // the rest of the session (and a little after: the size shot, the upload)
    final tail = t.lastW - t.t0 - at;
    await tester.pump(Duration(milliseconds: tail > 0 ? tail : 0));
    for (var i = 0; i < 20; i++) {
      await tester.pump(const Duration(seconds: 1));
    }
    await tester.pumpWidget(const SizedBox());
    await tester.pump(const Duration(seconds: 30));
  } finally {
    debugDefaultTargetPlatformOverride = null;
    tester.view.reset();
  }
  final recorded = [
    for (final l in t.of('mark'))
      Mark((l['w'] as int) - t.t0, l['t'] as String, Map<String, dynamic>.from(l['d'] as Map? ?? const {})),
  ];
  return ReplayReport(t.name, recorded, trace.marks, api, calls, t.end);
}
