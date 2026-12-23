import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/api/limbscan_api.dart';
import 'package:limbscan/brand/facet_mesh.dart';
import 'package:limbscan/config.dart';
import 'package:limbscan/screens/capture_screen.dart';
import 'package:limbscan/screens/home_screen.dart';
import 'package:limbscan/screens/result_screen.dart';
import 'package:limbscan/screens/settings_screen.dart';
import 'package:limbscan/screens/setup_screen.dart';
import 'package:limbscan/screens/walk_screen.dart';
import 'package:limbscan/theme.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'replay/replayer.dart';
import 'replay/synthetic.dart';

/// Every screen laid out on a normal phone and on a small one with large text: nothing may overflow.
/// SHOTS=<folder> also writes a picture of each; SCANS=<folder> takes real server answers (scans.json, status.json,
/// limb.glb) instead of the made-up ones.
final _shots = Platform.environment['SHOTS'], _real = Platform.environment['SCANS'];

class _Api extends LimbScanApi {
  _Api({this.stage = 'done', this.progress = 1, this.warning, this.agreed, this.glb, this.elbow, this.elbowSeen}) : super('http://test.invalid');
  final String stage;
  final double progress;
  final Map<String, dynamic>? warning, agreed;
  final Uint8List? glb;
  final bool? elbow;
  final int? elbowSeen;

  @override
  Future<List<ScanSummary>> listScans() async {
    if (_real != null) {
      return [for (final j in jsonDecode(File('$_real/scans.json').readAsStringSync()) as List) ScanSummary.fromJson(j as Map<String, dynamic>)];
    }
    final now = DateTime.now();
    return [
      ScanSummary('a', 'Left hand', 'processing', now, null),
      ScanSummary('b', 'A scan with a very long name that does not fit on one line', 'done', now.subtract(const Duration(hours: 1)),
          {'wrist_girth_mm': 153.6}),
      ScanSummary('c', 'Right hand', 'failed', now.subtract(const Duration(days: 1)), null),
      ScanSummary('d', 'Right hand', 'done', now.subtract(const Duration(days: 40)), {'wrist_girth_mm': 203.1},
          warning: {'kind': 'tracking'}),
    ];
  }

  @override
  Future<ScanStatus> status(String scanId) async {
    if (_real != null && stage == 'done') {
      final j = jsonDecode(File('$_real/status.json').readAsStringSync()) as Map<String, dynamic>;
      final s = j['status'] as Map<String, dynamic>;
      return ScanStatus('done', 1, null, 23, summary: s['summary'] as Map<String, dynamic>?,
          measurements: j['measurements'] as Map<String, dynamic>?, agreed: agreed, warning: warning);
    }
    final m = await FacetMesh.hand();
    final at = {'hand_max': 90.0, 'wrist': 163.0, 'wrist_plus_50': 213.0};
    return ScanStatus(stage, progress, stage == 'failed' ? 'The wrist could not be found.' : null, 52,
        warning: warning,
        agreed: agreed,
        summary: {
          for (final e in at.entries) '${e.key}_girth_mm': m.girth(m.top - e.value),
          'volume_ml': 412.0, 'length_mm': 225.0, 'scale_check_pct': 0.3, 'data_coverage_pct': 97.0, 'elbow': ?elbow, 'elbow_seen_pct': ?elbowSeen,
        },
        measurements: {
          'landmarks': {for (final e in at.entries) e.key: {'s_mm': e.value}},
          'profile': [for (var s = 4.0; s < 224; s += 5) {'s_mm': s, 'girth_mm': m.girth(m.top - s)}],
        });
  }

  @override
  Future<Uint8List> model(String scanId) async => glb ?? (throw 'no model');
}

/// [m] as the server would send it: in some other position, as a GLB file.
Uint8List _glb(FacetMesh m, {bool flipped = false}) {
  final k = flipped ? -1.0 : 1.0;
  final v = Float32List(m.v.length);
  for (var i = 0; i < v.length; i += 3) {
    // turned (a proper rotation: the hand stays the same hand) and moved away
    v[i] = k * m.v[i + 1] + 300;
    v[i + 1] = m.v[i + 2] - 80;
    v[i + 2] = k * m.v[i] + 40;
  }
  final j = jsonEncode({
    'asset': {'version': '2.0'},
    'meshes': [{'primitives': [{'attributes': {'POSITION': 1}, 'indices': 0}]}],
    'accessors': [
      {'bufferView': 0, 'componentType': 5125, 'count': m.f.length, 'type': 'SCALAR'},
      {'bufferView': 1, 'componentType': 5126, 'count': v.length ~/ 3, 'type': 'VEC3'},
    ],
    'bufferViews': [{'buffer': 0, 'byteLength': m.f.lengthInBytes}, {'buffer': 0, 'byteOffset': m.f.lengthInBytes, 'byteLength': v.lengthInBytes}],
  });
  final js = utf8.encode(j.padRight((j.length + 3) ~/ 4 * 4));
  final bin = [...m.f.buffer.asUint8List(), ...v.buffer.asUint8List()];
  final out = BytesBuilder()
    ..add(ascii.encode('glTF'))
    ..add(Uint32List.fromList([2, 28 + js.length + bin.length, js.length]).buffer.asUint8List())
    ..add(ascii.encode('JSON'))
    ..add(js)
    ..add(Uint32List.fromList([bin.length]).buffer.asUint8List())
    ..add([0x42, 0x49, 0x4E, 0])
    ..add(bin);
  return out.toBytes();
}

void main() {
  setUpAll(() async {
    TestWidgetsFlutterBinding.ensureInitialized();
    Future<void> font(String family, String path) =>
        (FontLoader(family)..addFont(Future.value(ByteData.sublistView(File(path).readAsBytesSync())))).load();
    await font(kDisplay, 'assets/fonts/ClashGrotesk-Variable.ttf');
    await font(kText, 'assets/fonts/GeneralSans-Variable.ttf');
    final sdk = Platform.environment['FLUTTER_ROOT'];
    final icons = '$sdk/bin/cache/artifacts/material_fonts/MaterialIcons-Regular.otf';
    if (File(icons).existsSync()) await font('MaterialIcons', icons);
    await FacetMesh.hand();
  });

  Future<void> show(WidgetTester tester, String name, Widget Function(AppConfig) screen,
      {Map<String, Object> prefs = const {}, Future<void> Function(String)? then, double tall = 915}) async {
    final messenger = tester.binding.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(const MethodChannel('limb_capture'), (c) async => switch (c.method) {
          'streamStop' => 120,
          'capture' => {
              'path': '/photo.jpg', 'width': 1080, 'height': 1920, 'pose': List.filled(16, 0.0), 'K': List.filled(4, 0.0),
              'sharpness': 1.0, 't': 0, 'src': 'arcore',
            },
          _ => null,
        });
    messenger.setMockMethodCallHandler(const MethodChannel('limb_capture/pose'), (c) async => null);
    debugDefaultTargetPlatformOverride = TargetPlatform.fuchsia; // no native camera view in a test
    try {
      for (final (size, text, tag) in [(Size(412, tall), 1.0, ''), (const Size(340, 600), 1.3, '_small')]) {
        SharedPreferences.setMockInitialValues({'trace': false, ...prefs});
        final config = await AppConfig.load();
        tester.view.physicalSize = size * 2.0;
        tester.view.devicePixelRatio = 2;
        final key = GlobalKey();
        await tester.pumpWidget(RepaintBoundary(
          key: key,
          child: MaterialApp(
            key: UniqueKey(),
            debugShowCheckedModeBanner: false,
            theme: buildTheme(),
            builder: (c, w) => MediaQuery(
                data: MediaQuery.of(c).copyWith(textScaler: TextScaler.linear(text), padding: const EdgeInsets.only(top: 28)), child: w!),
            home: screen(config),
          ),
        ));
        Future<void> shot(String part) async {
          for (var i = 0; i < 8; i++) {
            await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 60)));
            await tester.pump(const Duration(milliseconds: 250));
          }
          if (_shots == null) return;
          await tester.runAsync(() async {
            final im = await (key.currentContext!.findRenderObject()! as RenderRepaintBoundary).toImage(pixelRatio: 2);
            final png = await im.toByteData(format: ui.ImageByteFormat.png);
            File('$_shots/$name$part$tag.png').writeAsBytesSync(png!.buffer.asUint8List());
          });
        }

        await tester.runAsync(() => precacheImage(const AssetImage('assets/brand/wordmark.png'), key.currentContext!));
        await shot('');
        await then?.call(tag);
        if (then != null) await shot('_2');
        await tester.pumpWidget(const SizedBox());
        await tester.pump(const Duration(seconds: 10));
      }
    } finally {
      debugDefaultTargetPlatformOverride = null;
      tester.view.reset();
    }
  }

  testWidgets('home', (t) async {
    await show(t, 'home', (c) => HomeScreen(config: c, api: _Api()),
        then: (_) => t.drag(find.byType(CustomScrollView), const Offset(0, -620)));
  });
  testWidgets('home, walk-around chosen', (t) => show(t, 'home_walk', (c) => HomeScreen(config: c, api: _Api()), prefs: {'scanMode': 'walk'}));
  testWidgets('settings', (t) => show(t, 'settings', (c) => SettingsScreen(config: c), tall: 1150));

  testWidgets('setup', (t) async {
    Future<void> next(String tag, String name, {Map<String, Object> prefs = const {}, int times = 0}) =>
        show(t, name, (c) => SetupScreen(config: c), prefs: {'hand': 'left', ...prefs}, tall: 1150, then: (_) async {
          for (var i = 0; i < times; i++) {
            await t.tap(find.text('Next'));
            await t.pump(const Duration(milliseconds: 20));
            await t.pump(const Duration(milliseconds: 600));
          }
        });
    await next('', 'setup_pose', times: 1);
    await next('', 'setup_rest', prefs: {'pose': 'resting'}, times: 1);
    await next('', 'setup_light', prefs: {'hand': 'right'}, times: 2);
    await next('', 'setup_walk', times: 3);
  });

  testWidgets('results', (t) async {
    final glb = _real == null ? _glb(await FacetMesh.hand()) : File('$_real/limb.glb').readAsBytesSync();
    ResultScreen of(_Api a) => ResultScreen(api: a, scanId: 'x', name: 'Left hand, 14:58');
    await show(t, 'result', (_) => of(_Api(glb: glb)), tall: 1500, then: (_) async => t.tap(find.text('Hand')));
    await show(t, 'result_warn', (_) => of(_Api(warning: {'kind': 'tracking'}, agreed: {
          'state': 'agreed', 'scans': 3, 'agreeing': 2, 'agrees': true, 'factor': 1.004,
          'girths': {'wrist': {'agreed_mm': 153.2}, 'hand_max': {'agreed_mm': 235.1}},
        })), tall: 1700);
    await show(t, 'result_noelbow', (_) => of(_Api(elbow: false)), tall: 1700,
        then: (_) async => expect(find.text('The model ends below the elbow'), findsOneWidget));
    await show(t, 'result_elbow', (_) => of(_Api(elbow: true, elbowSeen: 66)), tall: 1700,
        then: (_) async => expect(find.textContaining('About 34 % of its skin'), findsOneWidget));
    await show(t, 'processing', (_) => of(_Api(stage: 'matching', progress: 0.56)));
    await show(t, 'failed', (_) => of(_Api(stage: 'failed')));
    await show(t, 'notsent', (_) => of(_Api(stage: 'capturing')));
  });

  testWidgets('walk-around: the wave fills the bar, then the ring follows the walk', (t) async {
    // the phone as the app hears it, 30 times a second: waved ([shake]), or walking round ([turn] degrees a second)
    var ms = 0, at = 0.0;
    Future<void> move(int forMs, {double shake = 0, double turn = 0, bool last = false}) async {
      for (final end = ms + forMs; ms < end; ms += 33) {
        at += turn * 0.033 * math.pi / 180;
        await t.binding.defaultBinaryMessenger.handlePlatformMessage(
            'limb_capture/pose',
            const StandardMethodCodec().encodeSuccessEnvelope(<Object?, Object?>{
              'type': 'orient', 't': ms * 1000000, 'shake': shake, 'rate': turn * math.pi / 180,
              'fwd': [math.cos(at), math.sin(at), -0.2], 'up': [0.2 * math.cos(at), 0.2 * math.sin(at), 1.0],
            }),
            (_) {});
        await t.pump(const Duration(milliseconds: 33));
      }
      if (last) return;
      // the screen is redrawn at most ten times a second of real time: once more after that, for what is checked next
      await t.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 120)));
      await move(33, shake: shake, turn: turn, last: true);
    }

    final dir = Directory.systemTemp.createTempSync('walk');
    addTearDown(() => dir.deleteSync(recursive: true));
    t.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        const MethodChannel('plugins.flutter.io/path_provider'), (_) async => dir.path);
    await show(t, 'walk_wave', (c) => WalkScreen(config: c), then: (_) async {
      await t.tap(find.text('Start'));
      for (var i = 0; i < 10 && find.text('Start').evaluate().isNotEmpty; i++) {
        await t.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 40)));
        await t.pump(const Duration(milliseconds: 40));
      }
      await move(1200, shake: 1.2);
      expect(find.text('A bit wider'), findsOneWidget);
      expect(find.text('0 of 8 s'), findsOneWidget);
      await move(3300, shake: 2.4);
      expect(find.text('Good, keep going'), findsOneWidget);
      expect(find.text('3 of 8 s'), findsOneWidget);
      await move(300, shake: 7);
      expect(find.text('Slower'), findsOneWidget);
    });
    await show(t, 'walk_round', (c) => WalkScreen(config: c), then: (_) async {
      await t.tap(find.text('Start'));
      for (var i = 0; i < 10 && find.text('Start').evaluate().isNotEmpty; i++) {
        await t.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 40)));
        await t.pump(const Duration(milliseconds: 40));
      }
      await move(8600, shake: 2.4);
      await move(6500, turn: 25);
      expect(find.text('Keep going'), findsOneWidget);
      expect(find.text('Keep going around'), findsOneWidget);
    });
    await show(t, 'walk_elbow', (c) => WalkScreen(config: c), then: (_) async {
      await t.tap(find.text('With elbow'));
      await t.pump(const Duration(milliseconds: 300));
      expect(find.textContaining('Sleeve up to the shoulder'), findsOneWidget);
      await t.tap(find.text('Start'));
      for (var i = 0; i < 10 && find.text('Start').evaluate().isNotEmpty; i++) {
        await t.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 40)));
        await t.pump(const Duration(milliseconds: 40));
      }
      await move(8600, shake: 2.4);
      await move(11000, turn: 25);
      expect(find.text('Next round'), findsOneWidget); // (from 240 degrees on)
      await move(3700, turn: 25);
      expect(find.text('Once more around: phone low, looking up at the elbow'), findsOneWidget); // all around: by itself
      expect(find.text('Keep going'), findsOneWidget);
    });
  });
  testWidgets('pictures of the guided camera screen', (t) async {
    final at = [1500, 6000, 12000, 24000, 40000, 55000];
    await replay(t, SyntheticWalk(right: true).build(name: 'pictures'), look: (ms) async {
      if (at.isEmpty || ms < at.first) return;
      at.removeAt(0);
      await t.pump();
      await t.runAsync(() async {
        final box = t.renderObject(find.byType(CaptureScreen)).parent;
        var o = box;
        while (o != null && !o.isRepaintBoundary) {
          o = o.parent;
        }
        final im = await (o! as RenderRepaintBoundary).toImage(pixelRatio: 2);
        final png = await im.toByteData(format: ui.ImageByteFormat.png);
        File('$_shots/camera_${(ms / 1000).round()}.png').writeAsBytesSync(png!.buffer.asUint8List());
      });
    });
  }, skip: _shots == null);

  test('a scan model is read fingers up, whichever way it lies, and stays the same hand', () async {
    TestWidgetsFlutterBinding.ensureInitialized();
    final hand = await FacetMesh.hand();
    final stations = [for (final s in [90.0, 163.0, 213.0]) (s, hand.girth(hand.top - s))];
    for (final flipped in [false, true]) {
      final m = await FacetMesh.fromGlb(_glb(hand, flipped: flipped), stations);
      expect(m.height, closeTo(hand.height, 12));
      for (final (s, g) in stations) {
        expect(m.girth(m.top - s), closeTo(g, 12), reason: 'girth $s mm from the fingertips, flipped $flipped');
      }
    }
  });
}
