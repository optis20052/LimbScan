import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:limb_capture/limb_capture.dart';
import 'package:path_provider/path_provider.dart';

import '../api/limbscan_api.dart';
import '../brand/facets.dart';
import '../brand/spentys.dart';
import '../capture/orbit.dart';
import '../capture/walk_common.dart';
import '../capture/walk_upload.dart';
import '../config.dart';
import '../theme.dart';
import '../util/app_clock.dart';
import '../widgets/ui.dart';
import 'result_screen.dart';

/// Walk-around scan: point at the limb, press Start, slide the phone left and right, walk once around it (with the elbow in
/// the model once more, the phone low: one round never sees the underside of the upper arm). Photos are
/// taken by themselves when the phone looks at a new side and is steady; meanwhile the phone records its motion
/// sensors and a small grey video of the walk. The server takes the camera path from the pictures and the size from
/// the motion sensors (gravity is the ruler), so nothing here depends on the phone's AR tracking. Everything is kept in
/// the app's folder (`Android/data/<app>/files/walk/<time>`), sent to the server during the walk (WalkUpload) and
/// processed there by itself.
class WalkScreen extends StatefulWidget {
  const WalkScreen({super.key, required this.config, this.group});
  final AppConfig config;

  /// An earlier scan of the same arm ("Scan the same arm again").
  final String? group;

  @override
  State<WalkScreen> createState() => _WalkScreenState();
}

enum _Phase { ready, wave, scanning, saving, saved }

class _WalkScreenState extends State<WalkScreen> {
  static const _doneDegrees = 240.0; // Done allowed from here
  static const _fullDegrees = 350.0; // ends by itself
  static const _minPhotos = 15;
  static const _maxPhotos = 80;
  // the wave: the phone moved side to side (~10 cm, about once a second) gives the motion sensors the size. A slow walk
  // round the limb barely accelerates the phone and gave sizes 2.6 times too big (printed hand, 17 Dec); a 10 cm wave
  // brings the simulated error to ~1-2 %
  static const _waveNeedMs = 8000;
  // m/s2 (rms, gravity removed), from where it counts: ~7 cm side to side once a second (simulated size error +2 %;
  // 10 cm +1 %). Slow sweeps (15 cm every ~3 s, what people do unguided: 17 Dec) give 0.4-0.6 and no size.
  static const _waveGood = 1.8;
  // and where it is too quick (2 Hz and more): it still counts, but the pictures smear and the size gets less sure (19 Dec)
  static const _waveFast = 5.0;

  _Phase _phase = _Phase.ready;
  String _part = 'forearm'; // what the model is to hold: 'forearm' (cut below the elbow) or 'elbow'
  bool _low = false; // the second round, looking up
  Orbit _orbit = Orbit();
  final List<CapturedFrame> _photos = [];
  final List<List<double>> _photoDirs = [];
  Directory? _dir;
  WalkUpload? _sender;
  Orient? _last;
  int _lastOrbitT = 0;
  int _lastUi = 0;
  int _lastShot = 0;
  int _lastHand = 0;
  int _started = 0;
  bool _handsSeen = false;
  bool _capturing = false;
  int _failed = 0;
  bool _torch = false;
  String? _error;
  String? _saved;
  String? _upload;
  bool _uploading = false;
  int _frames = 0;
  double _waveMs = 0;
  int _lastShakeT = 0;
  Timer? _tick;
  final List<StreamSubscription<Object?>> _subs = [];

  int get _now => nowMs();

  @override
  void initState() {
    super.initState();
    // the phone turns every way while walking round: keep the screen upright (no rotate button from the system)
    SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
    _subs.add(LimbCapture.orientations.listen(_onOrient));
    _subs.add(LimbCapture.hands.listen((h) {
      _handsSeen = true;
      if (h.hands.isNotEmpty) _lastHand = _now;
    }));
    _subs.add(LimbCapture.errors.listen((m) {
      if (mounted) setState(() => _error = m);
    }));
    LimbCapture.orientation(true).ignore();
    LimbCapture.findHands(true).ignore();
  }

  @override
  void dispose() {
    _tick?.cancel();
    for (final s in _subs) {
      s.cancel();
    }
    if (_phase == _Phase.scanning || _phase == _Phase.wave) {
      // left in the middle: stop the recorders (what was recorded stays in the folder)
      LimbCapture.walkMode(false).ignore();
      LimbCapture.motionStop().ignore();
      LimbCapture.streamStop().ignore();
      _sender?.cancel();
    }
    LimbCapture.orientation(false).ignore();
    LimbCapture.findHands(false).ignore();
    if (_torch) LimbCapture.setTorch(false).ignore();
    SystemChrome.setPreferredOrientations([]);
    super.dispose();
  }

  void _onOrient(Orient o) {
    _last = o;
    if (_phase == _Phase.wave) {
      if (_lastShakeT > 0 && o.shake >= _waveGood) _waveMs += ((o.t - _lastShakeT) / 1e6).clamp(0, 200);
      _lastShakeT = o.t;
      if (_waveMs >= _waveNeedMs) _walk();
    }
    if (_phase == _Phase.scanning && o.t - _lastOrbitT > 90000000) {
      _lastOrbitT = o.t;
      _orbit.add(o.fwd);
    }
    final now = _now;
    if (now - _lastUi > 100 && mounted) {
      _lastUi = now;
      setState(() {});
    }
  }

  Future<void> _start() async {
    try {
      final base = (Platform.isAndroid ? await getExternalStorageDirectory() : null) ??
          await getApplicationDocumentsDirectory();
      final dir = Directory('${base.path}/walk/${stampNow()}');
      await Directory('${dir.path}/input').create(recursive: true);
      _dir = dir;
      await LimbCapture.walkMode(true);
      await LimbCapture.motionStart('${dir.path}/motion.csv.gz');
      // every camera frame (~15 a second on the Oppo), 960 px: the sharper and denser the camera path, the less
      // the size is biased (simulated: 6 mm jitter at 7.5 frames/s +4.6 %, 4 mm at 15/s +1 %)
      await LimbCapture.streamStart('${dir.path}/frames', fps: 30, width: 960);
    } catch (e) {
      setState(() => _error = 'Could not start: $e');
      return;
    }
    _sender = WalkUpload(_dir!, LimbScanApi(widget.config.serverUrl), group: widget.group)..begin();
    HapticFeedback.mediumImpact();
    setState(() {
      _orbit = Orbit();
      _photos.clear();
      _photoDirs.clear();
      _failed = 0;
      _started = _now;
      _lastShot = 0;
      _waveMs = 0;
      _lastShakeT = 0;
      _phase = _Phase.wave;
    });
    // one photo where the wave happens, before it: the stream's frames of the wave are placed against it
    final o = _last;
    if (o != null) _shoot(o.fwd);
    _tick = Timer.periodic(const Duration(milliseconds: 100), (_) => _maybeShoot());
  }

  void _walk() {
    if (_phase != _Phase.wave) return;
    HapticFeedback.heavyImpact();
    LimbCapture.streamRate(5).ignore(); // the walk is not used for the size: fewer frames, a smaller scan
    setState(() {
      _orbit = Orbit();
      _lastShot = 0;
      _low = false;
      _phase = _Phase.scanning;
    });
  }

  /// Once around the limb: done, or on to the low round.
  void _around() {
    if (_part != 'elbow' || _low) {
      _finish();
      return;
    }
    HapticFeedback.heavyImpact();
    setState(() {
      _orbit = Orbit();
      _low = true;
    });
  }

  /// A photo when the phone looks at a side not photographed yet and is steady; one every few seconds anyway (moving
  /// along the limb changes the view without turning).
  void _maybeShoot() {
    final o = _last;
    if (_phase != _Phase.scanning || _capturing || o == null || _photos.length >= _maxPhotos) return;
    // (hand-held walking turns the phone ~25 degrees/s on average, 75 at times (17 Dec, Oppo): steadier than ~50
    // degrees/s is good enough; the server drops only grossly blurred photos)
    final since = _now - _lastShot;
    if (since < 500) return;
    final fresh = _photoDirs.isEmpty || Orbit.nearest(o.fwd, _photoDirs) >= 7;
    if ((fresh && o.rate < 0.9) || (since > 2000 && o.rate < 1.2)) _shoot(o.fwd);
  }

  Future<void> _shoot(List<double> fwd) async {
    final dir = _dir;
    if (dir == null) return;
    _capturing = true;
    try {
      final f = await LimbCapture.capture('${dir.path}/input');
      _photos.add(f);
      _photoDirs.add(fwd);
      // its metadata (capture time on the motion clock, lens) next to it at once: kept if the scan is left early
      File(_metaPath(f)).writeAsString(jsonEncode(f.toMeta())).ignore();
      HapticFeedback.selectionClick();
    } catch (e) {
      _failed++;
    } finally {
      _capturing = false;
      _lastShot = _now;
    }
    if (_phase == _Phase.scanning && _orbit.degrees >= _fullDegrees && _photos.length >= 24) _around();
  }

  Future<void> _finish() async {
    if (_phase != _Phase.scanning) return;
    _tick?.cancel();
    setState(() => _phase = _Phase.saving);
    HapticFeedback.mediumImpact();
    for (var i = 0; i < 50 && _capturing; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 100));
    }
    final dir = _dir!;
    try {
      await LimbCapture.walkMode(false);
      await LimbCapture.motionStop();
      _frames = await LimbCapture.streamStop();
      for (final f in _photos) {
        await File(_metaPath(f)).writeAsString(jsonEncode(f.toMeta()));
      }
      final model = await LimbCapture.deviceModel();
      await File('${dir.path}/meta.json').writeAsString(jsonEncode({
        'mode': 'walk',
        'part': _part,
        'device': model,
        'created': DateTime.now().toIso8601String(),
        'photos': _photos.length,
        'frames': _frames,
        'degrees': _orbit.degrees,
        'seconds': (_now - _started) / 1000,
        'failedPhotos': _failed,
        'waveSeconds': _waveMs / 1000,
        'trackedPhotos': _photos.where((p) => p.tracking).length,
      }));
      var bytes = 0;
      await for (final e in dir.list(recursive: true)) {
        if (e is File) bytes += await e.length();
      }
      _saved = '${_photos.length} photos, $_frames video frames, ${(bytes / 1e6).toStringAsFixed(1)} MB';
    } catch (e) {
      _saved = 'Saving failed: $e';
      if (mounted) setState(() => _phase = _Phase.saved);
      return;
    }
    if (mounted) setState(() => _phase = _Phase.saved);
    _send(); // straight on to the server: it is processed like any other scan
  }

  static String _metaPath(CapturedFrame f) => f.path.replaceAll(RegExp(r'\.jpe?g$'), '.json');

  Future<void> _send() async {
    final sender = _sender;
    if (sender == null || _uploading) return;
    setState(() => _uploading = true);
    try {
      final id = await sender.finish((m) {
        if (mounted) setState(() => _upload = m);
      });
      if (!mounted) return;
      Navigator.of(context)
          .pushReplacement(MaterialPageRoute(builder: (_) => ResultScreen(api: sender.api, scanId: id)));
    } catch (e) {
      if (mounted) setState(() => _upload = 'Sending failed: $e');
    } finally {
      if (mounted) setState(() => _uploading = false);
    }
  }

  String get _hint {
    final o = _last;
    if (_phase == _Phase.wave) {
      final s = o?.shake ?? 0;
      if (s < 0.8) return 'Slide the phone left and right';
      if (s < _waveGood) return 'A bit wider';
      if (s > _waveFast) return 'Slower';
      return 'Good, keep going';
    }
    if (o != null && o.rate > 1.4) return 'Slower';
    if (_handsSeen && _now - _lastHand > 2500 && _now - _started > 2500) return 'Keep the limb in the middle of the screen';
    final d = _orbit.degrees;
    if (_low && d < _doneDegrees) return 'Once more around: phone low, looking up at the elbow';
    if (d < 90) return 'Walk slowly around the limb';
    if (d < 180) return 'Keep going around';
    if (d < _doneDegrees) return 'More than halfway';
    return 'Nearly all around. Close the circle, or press ${_low || _part != 'elbow' ? 'Done' : 'Next round'}';
  }

  @override
  Widget build(BuildContext context) => AnnotatedRegion<SystemUiOverlayStyle>(
        value: kDarkBars,
        child: Scaffold(
          backgroundColor: C.deep,
          body: Stack(fit: StackFit.expand, children: [
            const ArCameraView(),
            SafeArea(
              child: Column(children: [
                Padding(
                  padding: const EdgeInsets.fromLTRB(10, 6, 10, 0),
                  child: Row(children: [
                    CamButton(Icons.close_rounded, label: 'Close', onTap: () => Navigator.of(context).maybePop()),
                    const Spacer(),
                    CamButton(_torch ? Icons.flashlight_on_rounded : Icons.flashlight_off_rounded,
                        label: 'Torch', colour: _torch ? C.amber : Colors.white, onTap: () {
                      setState(() => _torch = !_torch);
                      LimbCapture.setTorch(_torch).ignore();
                    }),
                  ]),
                ),
                if (_error != null)
                  Padding(padding: const EdgeInsets.all(10), child: Pill(_error!, mood: Mood.bad, icon: Icons.error_outline_rounded)),
                const Spacer(),
                if (_phase == _Phase.ready || _phase == _Phase.scanning || _phase == _Phase.wave) const AimFrame(),
                const Spacer(),
                _panel(),
              ]),
            ),
          ]),
        ),
      );

  Widget _panel() {
    final t = Theme.of(context).textTheme;
    return CameraSheet(children: switch (_phase) {
      _Phase.ready => [
          Choice(
            value: _part,
            options: const [('forearm', 'Forearm'), ('elbow', 'With elbow')],
            onChanged: (v) => setState(() => _part = v),
          ),
          const SizedBox(height: 16),
          Instruction(
            icon: Icons.center_focus_strong_rounded,
            title: 'Point the camera at the limb',
            text: _part == 'elbow'
                ? 'Sleeve up to the shoulder, elbow bent and in the air. Slide the phone left and right for a few seconds while '
                    'the patient keeps still. Then walk slowly around twice, the second time with the phone low.'
                : 'Elbow resting if possible. Slide the phone left and right for a few seconds while the patient keeps still: '
                    'that measures the size. Then walk slowly once around.',
          ),
          const SizedBox(height: 16),
          FilledButton(onPressed: _start, child: const Text('Start')),
        ],
      _Phase.wave => () {
          final good = (_last?.shake ?? 0) >= _waveGood;
          return [
            WaveGuide(strong: good),
            const SizedBox(height: 14),
            Text(_hint, style: t.headlineSmall, textAlign: TextAlign.center),
            const SizedBox(height: 4),
            Text('A hand wide, once a second. The patient keeps still until the bar is full.',
                style: t.bodyMedium, textAlign: TextAlign.center),
            const SizedBox(height: 16),
            FillBar(_waveMs / _waveNeedMs,
                colour: good ? C.good : C.sky,
                label: 'Measuring the size',
                end: '${(_waveMs / 1000).floor()} of ${_waveNeedMs ~/ 1000} s'),
            const SizedBox(height: 2),
            TextButton(onPressed: _walk, child: const Text('Skip, without a size')),
          ];
        }(),
      _Phase.scanning => () {
          final d = _orbit.degrees;
          final canFinish = d >= _doneDegrees && _photos.length >= _minPhotos;
          return [
            Row(children: [
              FacetRing(
                lit: _orbit.slices,
                size: 112,
                child: Column(mainAxisSize: MainAxisSize.min, children: [
                  Text('${_photos.length}', style: display(30, height: 1)),
                  Text('photos', style: t.bodySmall),
                ]),
              ),
              const SizedBox(width: 18),
              Expanded(child: Semantics(liveRegion: true, child: Text(_hint, style: t.headlineSmall))),
            ]),
            if (!_low) ...[
              const SizedBox(height: 12),
              Text('If the arm moves a little, just go on. Fingers and wrist stay as they are.', style: t.bodyMedium),
            ],
            const SizedBox(height: 14),
            FilledButton(
                onPressed: canFinish ? _around : null,
                child: Text(!canFinish
                    ? 'Keep going'
                    : _part == 'elbow' && !_low
                        ? 'Next round'
                        : 'Done')),
          ];
        }(),
      _Phase.saving => [
          const SizedBox(height: 10),
          const Center(child: SpentysLoader()),
          const SizedBox(height: 14),
          Text('Saving', style: t.titleLarge, textAlign: TextAlign.center),
          const SizedBox(height: 8),
        ],
      _Phase.saved => [
          Instruction(icon: Icons.check_rounded, mood: Mood.good, title: 'Scan saved', text: _saved),
          if (_upload != null) ...[
            const SizedBox(height: 10),
            Text(_upload!, style: t.titleMedium),
          ],
          const SizedBox(height: 16),
          FilledButton(
            onPressed: _uploading ? null : _send,
            child: Text(_uploading ? 'Sending' : 'Send to the server'),
          ),
          const SizedBox(height: 10),
          OutlinedButton(onPressed: () => Navigator.of(context).maybePop(), child: const Text('Close')),
        ],
    });
  }
}
