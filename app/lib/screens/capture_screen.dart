import 'dart:async';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:limb_capture/limb_capture.dart';

import '../api/limbscan_api.dart';
import '../capture/ar_math.dart';
import '../capture/capture_env.dart';
import '../capture/arm_model.dart';
import '../capture/coverage.dart';
import '../capture/guidance.dart';
import '../capture/upload_queue.dart';
import '../config.dart';
import '../theme.dart';
import '../trace/trace.dart';
import '../util/app_clock.dart';
import '../widgets/arm_guide.dart';
import '../widgets/start_dial.dart';
import '../widgets/start_outline.dart';
import '../widgets/limb_overlay.dart';
import 'result_screen.dart';

enum Tone { good, info, warn }

class Hint {
  const Hint(this.text, this.tone, this.icon);
  final String text;
  final Tone tone;
  final IconData icon;
}

/// place: waiting for the tap on the arm; fitting: cutting it out and fitting the cylinder; confirm: cylinder
/// shown, starts by itself; scan: circling; done: all sides captured.
enum Stage { place, fitting, confirm, calibrate, scan, done }

/// Guided AR capture in two moves (person seated, elbow resting on a table, hand up).
///
/// 1. Place: the user taps the arm once. The app cuts the tapped object out of that frame, hit-tests the tap in 3D
///    and fits a cylinder to the arm. The cylinder is then FIXED in the AR world: nothing afterwards depends on
///    finding the arm in the camera image again (that was the jittery, lost-arm part).
/// 2. Walk: the user walks once around the hand, from one side of the person round the front to the other, keeping
///    the hand on screen. Photos are taken automatically every few degrees when the whole hand is on screen, close
///    and steady. A ring around the hand on the camera image shows the walk (green: done, amber: still to go), and an
///    arrow and one instruction beside the hand say which way. Done at 200 degrees: the body and the head block the
///    rest, so nothing more is asked.
///
/// Scale comes from the phone's AR tracking (no card). Each photo carries a point on the arm (the cylinder's middle
/// projected into it) so the server cuts out the right object: a real arm or a printed model, same flow.
class CaptureScreen extends StatefulWidget {
  const CaptureScreen({super.key, required this.config, this.env, this.group});
  final AppConfig config;

  /// Another scan of an arm scanned before: that scan's group (the server agrees one size from them).
  final String? group;

  /// The server, folders and recorder (see CaptureEnv); the live ones when not given (tests and replays give theirs).
  final CaptureEnv? env;

  @override
  State<CaptureScreen> createState() => _CaptureScreenState();
}

class _CaptureScreenState extends State<CaptureScreen> with TickerProviderStateMixin {
  late final CaptureEnv _env = widget.env ?? CaptureEnv.live(widget.config);
  late final LimbScanApi _api = _env.api;
  Trace get _trace => _env.trace;
  String _outcome = 'left'; // how the session ended, for the recording
  Stage? _tracedStage;
  final Map<String, int> _markedAt = {};

  /// A mark at most every [ms] (for the per-frame ones).
  void _markEvery(String kind, int ms, Map<String, Object?> Function() data) {
    final now = _now;
    if (now - (_markedAt[kind] ?? 0) < ms) return;
    _markedAt[kind] = now;
    _trace.mark(kind, data());
  }
  /// Upright (forearm standing, hand up) or lying (on a table), from the placed arm itself: within 45 degrees of
  /// vertical is upright. Before placement, the posture chosen in setup.
  bool get _upright {
    final a = _arm;
    if (a == null) return widget.config.pose != 'resting';
    final d = [a.b[0] - a.a[0], a.b[1] - a.a[1], a.b[2] - a.a[2]];
    final l = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    return l > 1e-6 && d[1].abs() / l > math.cos(math.pi / 4);
  }

  final _arc = ScanArc();
  late final AnimationController _pulse = AnimationController(vsync: this, duration: const Duration(milliseconds: 900))
    ..repeat(reverse: true);
  late final AnimationController _sweep = AnimationController(vsync: this, duration: const Duration(milliseconds: 2400))
    ..repeat();
  // high-rate state for the AR overlays: they repaint on their own, without rebuilding the whole screen
  final _poseN = ValueNotifier<ArPose?>(null);
  final _limbN = ValueNotifier<LimbInfo?>(null);
  final _lockedN = ValueNotifier<bool>(true);
  final _tts = FlutterTts();
  StreamSubscription<ArPose>? _poseSub;
  StreamSubscription<LimbInfo>? _limbSub;
  StreamSubscription<HandsInfo>? _handSub;
  final _handN = ValueNotifier<HandInfo?>(null); // the hand being found, drawn while placing
  final _phiN = ValueNotifier<double?>(null); // the angle the phone sees the hand from, while placing (the dial)
  final List<(int, double, double)> _handSeen = []; // (time, wrist u, v) of recent sightings: placed once steady
  bool _handPlacing = false;
  HandTrack _track = HandTrack(); // the hand from every view while scanning: corrects the cylinder as the phone moves
  int _refined = 0;
  Timer? _logTimer;
  late final String _session = DateTime.now().toIso8601String().substring(0, 19).replaceAll(':', '-');
  int _lastHandAt = 0;
  StreamSubscription<String>? _errSub;
  UploadQueue? _uploads;
  String? _scanId;
  String? _dir;

  Stage _stage = Stage.place;
  ArmCylinder? _arm;
  final List<ArmCylinder> _fits = [];
  int _fitStart = 0;
  List<double>? _hit; // the tapped point on the arm, once its distance is known
  List<double>? _tapHit; // ARCore's own hit test at the tap (depth map only), a candidate
  double _tapU = 0.5, _tapV = 0.5;
  bool _measuring = false;
  Uint8List? _gate; // the tapped outline cells at the arm's distance (a cut-out spilling onto a body behind is cut off)
  Timer? _confirmTimer;
  String? _go; // which way to keep walking: left / right
  String? _banner; // short message at the top
  int _bannerAt = 0;

  bool _capturing = false;

  // ---- coverage: which parts of the arm the photos have seen (capture/coverage.dart) ----
  ArmCoverage? _cov;
  final List<(Vec3, List<double>)> _covShots = []; // each photo's camera and view, to rebuild when the arm moves
  bool _gapMode = false; // after the walk: a few photos of what the walk missed
  GapTarget? _gap;
  int _gapShots = 0;
  int _gapSince = 0;
  static const coverageGoal = 0.92; // done when this much of the arm is covered
  // the gap photos stop here, covered or not: a short extra, never a trap (9 Nov: 55 s of prompts and no way out)
  static const gapMaxShots = 10, gapMaxMs = 25000, gapStallMs = 12000;
  double _gapBest = 0; // coverage at the last gain in the gap step
  int _gapGainAt = 0;
  double get _coverage => _cov?.share ?? 0;

  void _rebuildCoverage() {
    final a = _arm;
    if (a == null) return;
    final c = ArmCoverage(a);
    for (final s in _covShots) {
      c.addPhoto(s.$1, s.$2);
    }
    _cov = c;
  }
  bool _finishing = false;
  bool _torch = false;
  bool _torchSet = false; // the torch goes on by default once the AR camera runs (even, moving-with-the-phone light)
  int _lastShotMs = 0;
  int? _trackingSince;
  double _pathSinceTracking = 0; // metres moved since tracking (re)started: AR scale settles with motion
  ArPose? _pose;
  double _rotSpeed = 0;
  double _linSpeed = 0; // m/s, smoothed
  Hint _hint = const Hint('Move the phone slowly so it can start tracking', Tone.info, Icons.screen_rotation_alt_rounded);
  int _hintAt = 0;
  int _spokeAt = 0;
  int _builtAt = 0;
  final List<double> _sharpHist = [];

  @override
  void initState() {
    super.initState();
    _env; // the recorder starts before the first event
    SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
    _tts.setSpeechRate(0.5);
    _start();
  }

  Future<void> _start() async {
    _dir = '${await _env.tempDir()}/limbscan_${nowMs()}';
    try {
      _scanId = await _api.createScan('AR scan ${DateTime.now().toString().substring(0, 16)}', group: widget.group);
      _uploads = UploadQueue(_api, _scanId!, onChange: () => mounted ? setState(() {}) : null);
      _trace.mark('scan', {'id': _scanId});
    } catch (e) {
      _setHint(
        const Hint('Server not reachable: check the address in Settings', Tone.warn, Icons.cloud_off_rounded),
        force: true,
      );
    }
    LimbCapture.clearColour().ignore();
    await _env.makeDir(_dir!);
    await LimbCapture.motionStart('$_dir/motion.csv.gz');
    _poseSub = LimbCapture.poses.listen(_onPose);
    _limbSub = LimbCapture.limbs.listen(_onLimb);
    _handSub = LimbCapture.hands.listen(_onHands);
    LimbCapture.findHands(true).ignore();
    _errSub = LimbCapture.errors.listen(
      (m) => _setHint(Hint('AR error: $m', Tone.warn, Icons.error_outline_rounded), force: true),
    );
    _speak(
        _upright
            ? 'Patient: hand up, palm facing forward, and keep it still.'
            : 'Point the phone at the hand.',
        urgent: true);
    _logTimer = Timer.periodic(const Duration(seconds: 20), (_) => _sendLog());
  }

  /// The phone's log goes to the server (under the scan id once there is one): tests need no USB cable.
  Future<void> _sendLog() async {
    try {
      final text = await LimbCapture.readLog();
      if (text != null && text.isNotEmpty) await _api.sendLog(_scanId ?? _session, text);
    } catch (_) {}
  }

  @override
  void dispose() {
    _logTimer?.cancel();
    _sendLog();
    _trace.close(outcome: _outcome, scanId: _outcome == 'cancelled' ? null : _scanId);
    LimbCapture.motionStop().ignore();
    _poseSub?.cancel();
    _limbSub?.cancel();
    _errSub?.cancel();
    _confirmTimer?.cancel();
    _pulse.dispose();
    _sweep.dispose();
    _poseN.dispose();
    _limbN.dispose();
    _handN.dispose();
    _phiN.dispose();
    _handSub?.cancel();
    _lockedN.dispose();
    _tts.stop();
    if (_torch) LimbCapture.setTorch(false).ignore();
    LimbCapture.clearColour().ignore();
    SystemChrome.setPreferredOrientations([]);
    super.dispose();
  }

  int get _now => nowMs();

  /// Rebuild the HUD at most ~8 times a second (the AR overlays repaint by themselves at camera rate).
  void _refresh({bool now = false}) {
    if (!mounted) return;
    if (now || _now - _builtAt > 120) {
      _builtAt = _now;
      setState(() {});
    }
  }

  void _speak(String s, {bool urgent = false}) {
    if (!urgent && _now - _spokeAt < 3500) return;
    _spokeAt = _now;
    _trace.mark('say', {'text': s});
    if (!widget.config.voice) return;
    _tts.speak(s);
  }

  void _setHint(Hint h, {bool force = false}) {
    if (h.text == _hint.text || (!force && _now - _hintAt < 900)) return;
    debugPrint('LimbScan hint: ${h.text}');
    _hint = h;
    _hintAt = _now;
    _trace.mark('hint', {'text': h.text, 'tone': h.tone.name});
    if (h.tone == Tone.warn) _speak(h.text.replaceAll(':', ','));
  }

  bool get _warm =>
      _pose != null &&
      _pose!.isTracking &&
      _trackingSince != null &&
      _pose!.t - _trackingSince! > 1000 &&
      _pathSinceTracking > 0.05;

  // ---- 1. place the arm --------------------------------------------------------------------------------------
  Future<void> _onTap(Offset at, Size box) async {
    if (_stage == Stage.scan || _stage == Stage.done || _finishing) return;
    if (!_warm) {
      _setHint(
        const Hint('Move the phone slowly for a second first', Tone.warn, Icons.screen_rotation_alt_rounded),
        force: true,
      );
      _refresh(now: true);
      return;
    }
    final u = at.dx / box.width, v = at.dy / box.height;
    HapticFeedback.selectionClick();
    _confirmTimer?.cancel();
    final started = _now;
    setState(() {
      _stage = Stage.fitting;
      _arm = null;
      _fits.clear();
      _fitStart = started;
      _hit = null;
      _tapHit = null;
      _measuring = false;
      _gate = null;
      _tapU = u;
      _tapV = v;
    });
    await LimbCapture.pickColour(u, v);
    final h = await LimbCapture.hitTest(u, v);
    if (_fitStart == started) _tapHit = h;
    Future<void>.delayed(const Duration(milliseconds: 2500), () {
      if (!mounted || _stage != Stage.fitting || _fitStart != started) return;
      if (_fits.isNotEmpty) return _placed();
      LimbCapture.clearColour().ignore();
      _startPhiAt = null;
      setState(() => _stage = Stage.place);
      _setHint(
        const Hint('Could not find the arm there: tap the middle of the arm', Tone.warn, Icons.touch_app_rounded),
        force: true,
      );
    });
  }

  void _onLimb(LimbInfo l) {
    _limbN.value = l;
    if (_stage != Stage.fitting || !l.visible || l.vp == null) return;
    final p = _pose;
    if (p == null) return;
    final hit = _hit;
    if (hit == null) {
      if (!_measuring) _measure(l, p);
      return;
    }
    final g = _gate;
    final mask = g == null || g.length != l.mask.length
        ? l.mask
        : Uint8List.fromList([for (var k = 0; k < g.length; k++) _near(g, k, l.gridW, l.gridH) ? l.mask[k] : 0]);
    final f = ArmCylinder.fit(
      mask: mask,
      gw: l.gridW,
      gh: l.gridH,
      vp: l.vp!,
      fwd: p.fwd,
      hit: hit,
      upright: _upright,
    );
    if (f != null) _fits.add(f);
    if (_fits.length >= 5 || (_fits.length >= 2 && _now - _fitStart > 1200)) _placed();
  }

  /// The hand is found by MediaPipe's hand landmarker (any background, no tap): once it has stayed put for a moment
  /// the cylinder is placed from its landmarks. Tapping is the fallback (an object that is not a hand).
  void _onHands(HandsInfo h) {
    if ((_stage == Stage.confirm || _stage == Stage.calibrate || _stage == Stage.scan || _stage == Stage.done) &&
        h.vp.length == 16) {
      return _refine(h);
    }
    if (_stage != Stage.place || !_warm || _handPlacing || h.vp.length != 16) return;
    final p = _pose;
    if (p == null) return;
    // the hand being scanned: big on screen and near the middle (a second hand, or a person behind, is not)
    HandInfo? best;
    var bestScore = 0.0;
    for (final x in h.hands) {
      final span = math.sqrt(math.pow(x.lm[0] - x.lm[18], 2) + math.pow(x.lm[1] - x.lm[19], 2));
      final cu = (x.lm[0] + x.lm[18]) / 2 - 0.5, cv = (x.lm[1] + x.lm[19]) / 2 - 0.5;
      final sc = span * (1 - math.min(0.8, math.sqrt(cu * cu + cv * cv)));
      if (sc > bestScore) {
        bestScore = sc;
        best = x;
      }
    }
    _handN.value = best;
    if (best != null) _palmSample(best, p);
    final now = _now;
    if (best == null) {
      _handSeen.clear();
      _spreadSince = null;
      _startPhi.clear();
      _placeSince = null;
      _phiN.value = null;
      return;
    }
    // MyFit's start: the thumb nearest the phone (the walk then goes across the palm, round the little finger and the
    // back to just before the head; the part over the head is the only one left out). Asked for up to 8 s
    final phi = handViewAngle(best.world); // the hand finder's angle: only a check now (blind toward the thumb)
    final ang = _viewAngle(best, h.vp, p, phi);
    if (ang != null) {
      _startPhi.add(ang);
      if (_startPhi.length > 8) _startPhi.removeAt(0);
    }
    _phiN.value = _phi;
    // which side of the screen the thumb is on facing the palm: from the palm view itself (StartView)
    if (_view.sign != 0) _thumbRight = _view.thumbOnRight;
    _placeSince ??= now;
    // MyFit's start, on the thumb side (the outline): the distance is then measured by the toward-and-back move, not
    // from the hand's size on screen (edge-on that read 22 cm for 36, 10 Nov 17:05). Asked for up to 15 s
    // without the start after 20 s (an unusual hand that never reads as the thumb side), the walk starts where the
    // phone is (never "first walk right", 10 Nov 21:47); not while the hand follows the phone (that is fixed by the
    // patient, see _following), and not on a timer when the angle is read fine but not there yet (the fallback at
    // 15 s started from the palm and sent the user right again)
    _startHere = !_atStart && now - _placeSince! > 20000;
    final startOk = widget.config.pose == 'resting' || _atStart || _startHere;
    // every gap between the fingers open (a gap the photos never see through stays joined in the model); asked for
    // up to 6 s, then the scan starts anyway
    // asked only once at the start (first the place, then the fingers), for 3 s, never a block
    final gap = narrowGap(best.world);
    _gap0 = gap;
    _markEvery('place', 200, () => {'finder': phi, 'angle': ang, 'angleMed': _phi, 'gap': gap, 'atStart': _atStart});
    _logView(best, h.vp, phi, now);
    if (gap != null && _atStart) _spreadSince ??= now;
    final gapOk = gap == null || !_atStart || now - _spreadSince! > 3000;
    _lastHandAt = now;
    _handSeen
      ..add((now, best.lm[0], best.lm[1]))
      ..removeWhere((e) => now - e.$1 > 700);
    final steady = _handSeen.length >= 4 &&
        _handSeen.every((e) => (e.$2 - best!.lm[0]).abs() < 0.04 && (e.$3 - best.lm[1]).abs() < 0.04);
    // and the phone stopped there: aimed at the hand while walking round it, the hand stays put on screen, so the
    // start was taken on the way in, at the green's edge (seen from 52 degrees in a replayed walk, 10 Nov)
    // and the hand's angle settled (a hand still turning back to the front was taken half way, 61 degrees, and the
    // start put from it 35 degrees off: a replayed walk)
    final ps = _startPhi.length >= 6 ? _startPhi.sublist(_startPhi.length - 6) : null;
    final settled = _startHere || (ps != null && ps.reduce(math.max) - ps.reduce(math.min) < 12);
    final still = !_upright || widget.config.pose == 'resting' || (_linSpeed < 0.05 && _rotSpeed < 12 && settled);
    if (steady && gapOk && startOk && still) _placeFromHand(best, h.vp, p);
  }

  int _viewLogAt = 0;
  final _view = StartView();
  int _toThumbAz = 1; // +1 when the azimuth round the hand grows going toward the thumb side

  /// Degrees from facing the palm (+ toward the thumb) by StartView, or null before the palm was seen.
  double? _viewAngle(HandInfo best, List<double> vp, ArPose p, double? finder) {
    final span = knuckleSpan(best.lm, vp), ray = _palmRay(vp, best.lm);
    if (span == null || ray == null) return null;
    // the screen's right is the azimuth's + or - (from where the phone is); the thumb's side on screen from the palm
    // view (before it: the hand chosen in setup)
    final right = ScanRings.rightSign([for (var k = 0; k < 3; k++) p.pos[k] + 0.4 * p.fwd[k]], p.pos, p.right);
    final thumbRight = _view.sign != 0 ? _view.thumbOnRight : widget.config.hand != 'left';
    _toThumbAz = (thumbRight ? 1 : -1) * (right > 0 ? 1 : -1);
    return _view.add(span: span, az: _azOfLook(ray), finderAngle: finder, toThumbAz: _toThumbAz);
  }

  /// Live check of the readings (log + recording): the hand finder's 3D angle, the knuckle span on screen, and the
  /// phone's place round the hand from the tracking.
  void _logView(HandInfo best, List<double> vp, double? phi, int now) {
    if (now - _viewLogAt < 500) return;
    _viewLogAt = now;
    final span = knuckleSpan(best.lm, vp), ray = _palmRay(vp, best.lm);
    final az = ray == null ? null : _azOfLook(ray);
    debugPrint('LimbScan view: phone at ${az?.toStringAsFixed(0) ?? '?'} deg, knuckle span ${span?.toStringAsFixed(2) ?? '?'}, '
        'hand finder angle ${phi?.toStringAsFixed(0) ?? '?'}');
    _trace.mark('view', {'az': az, 'span': span, 'phi': phi});
  }

  String? _gap0; // fingers held too close (see narrowGap), while placing
  int? _spreadSince;

  // ---- the start view (MyFit's: thumb nearest the phone) ----
  final List<double> _startPhi = [];
  int? _placeSince;
  bool? _thumbRight; // the thumb is on the right of the screen when facing the palm, as seen

  /// The thumb's side on screen facing the palm: as seen, else from the hand chosen (a right hand's on the right).
  bool get _thumbOnRight => _thumbRight ?? widget.config.hand != 'left';

  double? get _phi {
    if (_startPhi.length < 4) return null;
    final s = [..._startPhi]..sort();
    return s[s.length ~/ 2];
  }

  /// The phone is at the start: turned from the palm toward the thumb (0 facing the palm, 90 facing the thumb side).
  double? _startAz, _startPalm, _startThumb, _startPhiAt, _walkPalm;
  final List<double> _livePhi = []; // the angle the phone sees the hand from, after placing (median of the last few)

  static List<Vec3> _tail(List<Vec3> l, int n) => l.length <= n ? l : l.sublist(l.length - n);
  static double _azOfLook(Vec3 look) => (math.atan2(-look[0], -look[2]) * 180 / math.pi + 360) % 360;

  double? get _phiLive {
    if (_livePhi.length < 4) return null;
    final s = [..._livePhi]..sort();
    return s[s.length ~/ 2];
  }

  /// The patient turned the hand after it was found on the thumb side (toward the phone, typically: 10 Nov 20:40).
  /// The phone has not gone round (that is checked by the caller): the hand did. Its photos cannot make one model,
  /// and walking after it never ends; the patient turns it back instead.
  bool get _handTurned {
    if (!_upright || widget.config.pose == 'resting') return false;
    final f0 = _startPhiAt, f = _phiLive;
    if (f0 == null || f0 < StartDial.lo || f0 > StartDial.hi || f == null) return false;
    return f < StartDial.lo - 20 || f > StartDial.hi + 20;
  }

  static const _turnedHint =
      Hint('Hand turned: patient, turn the thumb back toward the phone', Tone.warn, Icons.back_hand_rounded);

  bool _startHere = false; // the walk starts where the phone is, not on the thumb side (see the start fallback)
  bool get _atStart {
    final f = _phi;
    return f != null && f >= StartDial.lo && f <= StartDial.hi;
  }


  Hint _startHint() {
    if (_upright && widget.config.pose != 'resting' && !_view.palmSeen) {
      // the reference for the start check (the hand at its widest)
      return const Hint('Face the palm first', Tone.info, Icons.back_hand_rounded);
    }
    // (a "the hand follows the phone" prompt was here, from the hand finder's angle: that angle is wrong on the thumb
    // side (scan b9ed against its reconstruction: 30-56 degrees read as 3-9, 59-78 as -5 to -103), so it was the
    // reading that did not move, not the hand. Only recorded now: _watchFollowing)
    final f = _phi;
    if (widget.config.pose == 'resting' || f == null || _atStart) {
      return const Hint('Hand found: hold still', Tone.good, Icons.back_hand_rounded);
    }
    final toThumb = _thumbOnRight ? 'right' : 'left', back = _thumbOnRight ? 'left' : 'right';
    if (f > 115) {
      return Hint('A little back toward the palm, to your $back', Tone.warn,
          back == 'left' ? Icons.west_rounded : Icons.east_rounded);
    }
    return Hint('Step to your $toThumb: the dot into the green (thumb nearest you)', Tone.warn,
        toThumb == 'left' ? Icons.west_rounded : Icons.east_rounded);
  }

  Future<void> _placeFromHand(HandInfo h, List<double> vp, ArPose p) async {
    _handPlacing = true;
    try {
      final size = handDistance(h.lm, h.world, vp);
      if (size == null) return;
      // ARCore depth at the palm (wrist, knuckles, between them) confirms or corrects the size estimate
      final palm = [0, 1, 5, 9, 13, 17];
      final uv = <double>[for (final i in palm) ...[h.lm[2 * i], h.lm[2 * i + 1]]];
      for (final (i, j) in const [(0, 9), (5, 13), (9, 17), (0, 13)]) {
        uv
          ..add((h.lm[2 * i] + h.lm[2 * j]) / 2)
          ..add((h.lm[2 * i + 1] + h.lm[2 * j + 1]) / 2);
      }
      final raw = await LimbCapture.depth(uv);
      if (!mounted || _stage != Stage.place) return;
      final ds = (raw ?? const <double>[]).where((d) => d > 0.08 && d < 2).toList()..sort();
      final measured = ds.length >= 4 ? ds[ds.length ~/ 2] : null;
      // the depth map sees the skin, the landmarks are the joints ~1 cm inside it
      final agree = measured != null && measured + 0.01 > 0.75 * size && measured + 0.01 < 1.33 * size;
      final dist = agree ? measured + 0.01 : size;
      debugPrint('LimbScan place: hand at ${size.toStringAsFixed(3)} m by its size, depth '
          '${measured?.toStringAsFixed(3) ?? 'n/a'} (${ds.length}/${uv.length ~/ 2}) -> ${dist.toStringAsFixed(3)} m');
      // without a depth reading the size alone can be half off (10 Nov: 14 cm for a hand at 30): too near is refused
      if (dist < (agree ? 0.12 : 0.2) || dist > 0.9) {
        _setHint(const Hint('Hold the phone 30–40 cm from the hand', Tone.warn, Icons.straighten_rounded), force: true);
        return;
      }
      final pts = handPoints(h.lm, h.world, vp, p.pos, dist);
      final arm = pts == null ? null : armFromHand(pts, h.world);
      if (arm == null) return;
      HapticFeedback.selectionClick();
      // the start, as it was when the hand was found there: where the phone stood and how the hand faced. The walk's
      // first dot is put there (10 Nov 20:40: the patient turned the palm to the phone during the toward-and-back
      // move, the start was then taken from the turned hand and the app sent the user 80 degrees to the right)
      final ray = _palmRay(vp, h.lm);
      _startAz = ray == null ? null : _azOfLook(ray);
      _startPhiAt = _phi;
      // the palm's direction from where the phone is and the angle it sees the hand from (both of this moment); the
      // palm's own readings (averaged over seconds, a hand turning in them) only say which side the thumb is on
      final pn = _azFrom(_tail(_palmN, 10)) ?? _palmAz, tn = _azFrom(_tail(_thumbN, 10)) ?? _azFrom(_thumbN);
      final f = _phi, a = _startAz;
      if (f != null && a != null && !_startHere) {
        final side = _toThumbAz; // from the screen and the palm view (the hand finder's 3D is wrong on this side)
        _startPalm = (a - side * f + 720) % 360;
        _startThumb = (_startPalm! + 90 * side + 360) % 360;
      } else {
        _startPalm = pn;
        _startThumb = tn;
      }
      _track = HandTrack()..add(h.lm, vp);
      _refined = 0;
      setState(() {
        _stage = Stage.fitting;
        _fits
          ..clear()
          ..add(arm);
        _fitStart = _now;
      });
      _handN.value = null;
      _placed();
    } finally {
      _handPlacing = false;
      _handSeen.clear();
    }
  }

  /// While scanning: the scanned hand (the one where the cylinder is) seen from this new position joins the track; once
  /// it is triangulated from enough directions the cylinder follows the triangulated hand.
  /// The hand as the camera sees it right now (scan stage): framing and distance for the photo rules come from it,
  /// not from the placed cylinder (a cylinder off the hand, or a hand held free that moves, blocked every photo).
  ({int t, List<double> lm, double? d, Vec3? dir})? _live;

  /// Unit direction from the camera to the palm's centre as seen at view-normalized landmarks [lm].
  static Vec3? _palmRay(List<double> vp, List<double> lm) {
    var u = 0.0, v = 0.0;
    for (final i in const [0, 5, 9, 13, 17]) {
      u += lm[2 * i] / 5;
      v += lm[2 * i + 1] / 5;
    }
    final a = unproject(vp, u, v, 0), b = unproject(vp, u, v, 1);
    if (a == null || b == null) return null;
    final d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    final n = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    return n < 1e-9 ? null : [d[0] / n, d[1] / n, d[2] / n];
  }

  void _refine(HandsInfo h) {
    HandInfo? big;
    var bigScore = 0.0;
    for (final x in h.hands) {
      final span = math.sqrt(math.pow(x.lm[0] - x.lm[18], 2) + math.pow(x.lm[1] - x.lm[19], 2));
      final cu = (x.lm[0] + x.lm[18]) / 2 - 0.5, cv = (x.lm[1] + x.lm[19]) / 2 - 0.5;
      final sc = span * (1 - math.min(0.8, math.sqrt(cu * cu + cv * cv)));
      if (sc > bigScore) {
        bigScore = sc;
        big = x;
      }
    }
    if (big != null && _pose != null) _palmSample(big, _pose!);
    if (big != null) {
      _live = (t: _now, lm: big.lm, d: handDistance(big.lm, big.world, h.vp), dir: _palmRay(h.vp, big.lm));
      _liveWorld = big.world;
      _lastVp = h.vp;
      final finder = handViewAngle(big.world);
      _logView(big, h.vp, finder, _now); // the readings in every stage, for the live checks
      // how far round from the palm now (the knuckle span against the palm's): a hand turned back to the phone reads
      // near 0 (the hand finder's 3D angle cannot tell the thumb side from the palm)
      final span = knuckleSpan(big.lm, h.vp);
      final f = span == null ? null : _view.turned(span);
      if (f != null) {
        _livePhi.add(f);
        if (_livePhi.length > 8) _livePhi.removeAt(0);
      }
      // the toward-and-back move: how big the hand looks against how far the phone has gone toward it
      final pz = _pose, p0 = _calP0, dir = _calDir;
      if (_stage == Stage.calibrate && pz != null && p0 != null && dir != null) {
        final rays = handRays(big.lm, h.vp);
        if (rays != null) _calViews.add(rays);
        final ang = handAngle(big.lm, h.vp);
        if (ang != null) {
          final moved = (pz.pos[0] - p0[0]) * dir[0] + (pz.pos[1] - p0[1]) * dir[1] + (pz.pos[2] - p0[2]) * dir[2];
          _calSamples.add((moved, ang));
        }
      }
      final pose = handPose(big.world);
      if (pose != null) {
        _poses.add(pose);
        if (_poses.length > 5) _poses.removeAt(0);
      }
    }
    final arm = _arm;
    if (arm == null) return;
    final c = project(h.vp, palmPoint(arm), const Size(1, 1));
    if (c == null) return;
    HandInfo? best;
    var bd = 0.25;
    for (final x in h.hands) {
      final mu = (x.lm[0] + x.lm[18]) / 2, mv = (x.lm[1] + x.lm[19]) / 2;
      final d = math.sqrt(math.pow(mu - c.dx, 2) + math.pow(mv - c.dy, 2));
      if (d < bd) {
        bd = d;
        best = x;
      }
    }
    if (best == null || !_track.add(best.lm, h.vp)) return;
    final next = _track.arm();
    if (next == null) return;
    final moved = math.sqrt(math.pow(next.mid[0] - arm.mid[0], 2) + math.pow(next.mid[1] - arm.mid[1], 2) + math.pow(next.mid[2] - arm.mid[2], 2));
    if (moved > 0.2) return; // not the same hand
    if (++_refined % 5 == 1) {
      debugPrint('LimbScan refine: ${_track.views} views, cylinder moved ${(moved * 1000).round()} mm, '
          'r ${(next.r * 1000).round()} mm, length ${(next.length * 1000).round()} mm');
    }
    setState(() => _arm = next);
    if (_cov != null) _rebuildCoverage();
  }

  /// How far the tapped arm is, along the tapped ray: the first measurement (ARCore depth over the outline, its hit
  /// test, tracked points on the outline) that agrees with the outline's size for a real arm's width, else that size.
  /// A wrong distance (e.g. the wall behind) puts the cylinder off the arm and makes it slide as the phone moves.
  Future<void> _measure(LimbInfo l, ArPose p) async {
    _measuring = true;
    final started = _fitStart, vp = l.vp!;
    final cells = [
      for (var k = 0; k < l.mask.length; k++)
        if (l.mask[k] >= 128) k,
    ];
    final step = math.max(1, cells.length ~/ 3000);
    final sampled = [for (var n = 0; n < cells.length; n += step) cells[n]];
    final uv = <double>[
      for (final c in sampled) ...[(c % l.gridW + 0.5) / l.gridW, (c ~/ l.gridW + 0.5) / l.gridH],
    ];
    final raw = await LimbCapture.depth(uv);
    if (!mounted || _fitStart != started || _stage != Stage.fitting) return;
    // cut the outline down to the arm's distance before measuring its width (see depthGate)
    final tap = (_tapV * l.gridH).floor().clamp(0, l.gridH - 1) * l.gridW + (_tapU * l.gridW).floor().clamp(0, l.gridW - 1);
    final gate = raw == null ? null : depthGate(l.mask, l.gridW, l.gridH, sampled, raw, tap);
    if (gate != null && gate.near > 0.9) {
      // nobody scans an arm from 90 cm: the tap landed on what is behind the arm (bed, wall, a body)
      debugPrint('LimbScan place: tapped ${gate.near.toStringAsFixed(2)} m away: not the arm');
      LimbCapture.clearColour().ignore();
      _startPhiAt = null;
      setState(() => _stage = Stage.place);
      _setHint(const Hint('That was behind the arm: tap on the arm itself', Tone.warn, Icons.touch_app_rounded), force: true);
      return;
    }
    var mask = l.mask;
    if (gate != null) {
      final before = cells.length, after = gate.mask.where((v) => v > 0).length;
      debugPrint('LimbScan place: depth gate keeps $after of $before outline cells (arm at ${gate.near.toStringAsFixed(2)} m)');
      mask = gate.mask;
      _gate = gate.mask;
      _limbN.value = l.withMask(mask);
    }
    final hw = apparentHalfWidth(mask, l.gridW, l.gridH, vp);
    final ds = gate == null
        ? raw?.where((d) => d > 0.08 && d < 2).toList()
        : [
            for (var k = 0; k < sampled.length; k++)
              if (gate.mask[sampled[k]] > 0 && raw![k] > 0.08) raw[k],
          ];
    double dist(List<double>? q) => q == null
        ? -1
        : math.sqrt(math.pow(q[0] - p.pos[0], 2) + math.pow(q[1] - p.pos[1], 2) + math.pow(q[2] - p.pos[2], 2)).toDouble();
    final candidates = <(String, double)>[
      if (ds != null && ds.length >= 10) ('depth', (ds..sort())[(ds.length * 0.3).floor()]),
      if (_tapHit != null) ('hit', dist(_tapHit)),
      if (l.surface != null) ('points', dist(l.surface)),
    ];
    bool fits(double d) => hw == null || (d * hw >= armHalfWidthMin && d * hw <= armHalfWidthMax);
    final pick = candidates.where((c) => c.$2 > 0.1 && fits(c.$2)).firstOrNull ??
        (hw != null && hw > 0 ? ('size', (armHalfWidth / hw - armHalfWidth).clamp(0.15, 0.9)) : ('default', 0.35));
    debugPrint('LimbScan place: halfWidth ${hw?.toStringAsFixed(3)} '
        '${candidates.map((c) => '${c.$1}=${c.$2.toStringAsFixed(3)}${fits(c.$2) ? '' : '(rejected)'}').join(' ')} '
        '(${ds?.length ?? 'no'} depth samples) -> ${pick.$1} ${pick.$2.toStringAsFixed(3)} m');
    final p0 = unproject(vp, _tapU, _tapV, 0.0), p1 = unproject(vp, _tapU, _tapV, 1.0);
    if (p0 == null || p1 == null) return;
    final d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    final n = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    _hit = [for (var k = 0; k < 3; k++) p.pos[k] + d[k] / n * pick.$2];
  }

  static bool _near(Uint8List g, int k, int gw, int gh) {
    final x = k % gw, y = k ~/ gw;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        final nx = x + dx, ny = y + dy;
        if (nx >= 0 && ny >= 0 && nx < gw && ny < gh && g[ny * gw + nx] > 0) return true;
      }
    }
    return false;
  }

  /// The cylinder is fixed now: show it and start scanning after a short look ("tap again if it is not right").
  void _placed() {
    if (_fits.isEmpty || _stage != Stage.fitting) return;
    LimbCapture.clearColour().ignore();
    HapticFeedback.mediumImpact();
    setState(() {
      _arm = ArmCylinder.median(_fits);
      _stage = Stage.confirm;
      _limbN.value = null;
    });
    // no countdown or check to confirm (the server finds the limb in every photo itself): first the calibration
    // move, then the walk starts by itself
    _beginCalibration();
  }

  // ---- calibration: the phone toward the hand and back ----------------------------------------------------------
  // The phone's motion tracking settles its sense of scale with movement; the size of the model comes from it.
  Vec3? _calP0, _calDir;
  final List<(double, double)> _calSamples = []; // (moved toward the hand, m; how big it looks, rad)
  final List<List<(Vec3, Vec3)>> _calViews = []; // the hand's landmark rays in each sighting of the move
  List<double>? _liveWorld, _lastVp;
  double _calMin = 0, _calMax = 0, _calPath = 0;
  Vec3? _calLast;
  int? _calTurnSince; // the hand looked turned since (during the toward-and-back move)
  bool _calTurnSeen = false; // ... at some time in it: the move measured nothing then

  void _beginCalibration() {
    final p = _pose;
    if (p == null) return _beginScan();
    _calP0 = List<double>.from(p.pos);
    _calDir = List<double>.from(p.fwd);
    _calMin = _calMax = _calPath = 0;
    _calSamples.clear();
    _calViews.clear();
    _calTurnSeen = false;
    _calTurnSince = null;
    _livePhi.clear();
    _calLast = List<double>.from(p.pos);
    setState(() => _stage = Stage.calibrate);
    _speak('Move the phone slowly toward the hand and back.', urgent: true);
  }

  /// 0..1: the phone has moved 15 cm toward / away from the hand and travelled 30 cm in all.
  double get _calProgress => math.min(1, math.min((_calMax - _calMin) / 0.15, _calPath / 0.30));

  void _calibrate(ArPose p) {
    final d = [for (var k = 0; k < 3; k++) p.pos[k] - _calP0![k]];
    final along = d[0] * _calDir![0] + d[1] * _calDir![1] + d[2] * _calDir![2];
    _calMin = math.min(_calMin, along);
    _calMax = math.max(_calMax, along);
    _calPath += _dist(p.pos, _calLast!);
    _calLast = List<double>.from(p.pos);
    if (_handTurned) {
      _calTurnSince ??= _now;
    } else {
      _calTurnSince = null;
    }
    final turnedNow = _calTurnSince != null && _now - _calTurnSince! > 600;
    if (turnedNow) _calTurnSeen = true;
    _setHint(turnedNow
        ? _turnedHint
        : const Hint('Move the phone slowly toward the hand and back', Tone.info, Icons.swap_vert_rounded));
    if (_calProgress >= 1) {
      HapticFeedback.mediumImpact();
      _placeByApproach(p, along);
      setState(() => _stage = Stage.confirm);
      _beginScan();
    }
  }

  /// The hand placed again at the distance the toward-and-back move measured (the first placement took it from the
  /// hand's size on screen, wrong for a hand seen edge-on from the thumb side: 22 cm for 36, 10 Nov).
  void _placeByApproach(ArPose p, double along) {
    final l = _live, w = _liveWorld, vp = _lastVp;
    if (l == null || w == null || vp == null || _now - l.t > 600) {
      debugPrint('LimbScan approach: not measured (the hand not in view at the end)');
      return;
    }
    // the landmarks' rays from along the move meet at the hand (exact); its growth on screen as a check and fallback
    final byRays = distanceByRays(_calViews, l.lm, w, vp);
    final d0 = distanceFromApproach(_calSamples);
    final bySize = d0 == null ? null : d0 - along;
    // only the rays: the growth on screen is 6 % off on exact sightings and was 16 cm for 27 with the hand moving
    // (10 Nov 21:47); without the rays the first placement stays
    final d = byRays;
    final before = _arm == null ? null : _dist(p.pos, palmPoint(_arm!));
    String cm(double? v) => v == null ? '?' : (100 * v).toStringAsFixed(1);
    _trace.mark('approach', {'rays': byRays, 'size': bySize, 'first': before, 'views': _calViews.length});
    debugPrint('LimbScan approach: hand at ${cm(byRays)} cm by the rays, ${cm(bySize)} by its growth '
        '(first placement ${cm(before)} cm, ${_calViews.length} sightings)');
    if (_calTurnSeen) {
      debugPrint('LimbScan approach: the hand turned during the move, kept the first placement');
      return;
    }
    if (d == null || d < 0.12 || d > 0.9) {
      debugPrint('LimbScan approach: ${cm(d)} cm is not plausible, kept the first placement');
      return;
    }
    final pts = handPoints(l.lm, w, vp, cameraCentre(vp) ?? p.pos, d);
    final arm = pts == null ? null : armFromHand(pts, w);
    if (arm == null) return;
    _arm = arm;
    _track = HandTrack()..add(l.lm, vp);
    _refined = 0;
  }

  // ---- where the palm faces ------------------------------------------------------------------------------------
  final List<Vec3> _palmN = []; // unit normals out of the palm (AR world), one per hand sighting
  final List<Vec3> _thumbN = []; // the little finger -> index finger direction (AR world): toward the thumb side

  /// The palm's direction from one sighting: the hand's metric shape (MediaPipe camera axes: x right, y down, z away),
  /// the normal of the wrist-knuckle plane turned to the side the thumb lies on (the palm side, as on the server).
  void _palmSample(HandInfo h, ArPose p) {
    final w = h.world;
    if (w.length < 63) return;
    Vec3 v(int i) => [w[3 * i], w[3 * i + 1], w[3 * i + 2]];
    Vec3 sub(Vec3 a, Vec3 b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    final a = sub(v(5), v(0)), b = sub(v(17), v(0));
    var n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    final len = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (len < 1e-6) return;
    n = [n[0] / len, n[1] / len, n[2] / len];
    final c = [for (var k = 0; k < 3; k++) (v(0)[k] + v(5)[k] + v(17)[k]) / 3];
    final th = [for (var k = 0; k < 3; k++) (v(2)[k] + v(3)[k] + v(4)[k]) / 3 - c[k]];
    final side = th[0] * n[0] + th[1] * n[1] + th[2] * n[2];
    if (side.abs() < 0.004) return; // thumb in the plane: cannot tell palm from back
    if (side < 0) n = [-n[0], -n[1], -n[2]];
    final f = p.fwd, r = p.right;
    final down = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]];
    Vec3 world(Vec3 q) => [for (var k = 0; k < 3; k++) q[0] * r[k] + q[1] * down[k] + q[2] * f[k]];
    _palmN.add(world(n));
    _thumbN.add(world(sub(v(5), v(17))));
    if (_palmN.length > 90) _palmN.removeAt(0);
    if (_thumbN.length > 90) _thumbN.removeAt(0);
  }

  /// Azimuth the camera has when it looks at the hand from direction [ns] (horizontal mean), or null.
  static double? _azFrom(List<Vec3> ns) {
    if (ns.length < 8) return null;
    var x = 0.0, z = 0.0, used = 0;
    for (final n in ns) {
      final h = math.sqrt(n[0] * n[0] + n[2] * n[2]);
      if (h < 1e-6 || h < 0.3 * math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])) continue;
      x += n[0] / h;
      z += n[2] / h;
      used++;
    }
    if (used < 6 || math.sqrt(x * x + z * z) / used < 0.6) return null;
    return (math.atan2(x, z) * 180 / math.pi + 360) % 360;
  }

  /// Azimuth (degrees, as the walk measures it) from which the camera faces the palm straight on, or null while the
  /// sightings are too few or disagree.
  double? get _palmAz => _azFrom(_palmN);

  // ---- after the walk: the views it did not reach ------------------------------------------------------------------
  /// One walk cannot go all round (the patient's body is in the way): the thumb side was never photographed in 0ced and
  /// most walks, the palm by the thumb in many, and that skin showed up smooth, without its creases (8 Nov).
  final List<double> _shotAz = [];
  final List<double> _shotPos = []; // where each of those was on the walk (degrees from its start, unwrapped)
  List<(String, double)> _extras = [];
  int _extraShots = 0;
  bool get _extraOn => _extras.isNotEmpty;

  void _afterWalk() {
    final palm = _arc.origin, thumb = _azFrom(_thumbN);
    final want = <(String, double)>[
      if (palm != null && thumb != null)
        ('the palm from the thumb side', (palm + ScanArc.diff(thumb, palm) / 2 + 360) % 360),
      if (thumb != null) ('the thumb side', thumb),
    ];
    _extras = [
      for (final w in want)
        if (!_shotAz.any((a) => ScanArc.diff(a, w.$2).abs() <= 15)) w,
    ];
    debugPrint('LimbScan views still missing: ${_extras.map((e) => '${e.$1} ${e.$2.toStringAsFixed(0)}').join(', ')}');
    // asked for nothing more: the thumb side is next to the patient's head when the hand is up, and a prompt to go
    // there sent the user into it (8 Nov). The walk starts on the thumb side of the palm instead (_beginScan).
    _extras = [];
    // straight on to the end, like before: the extra "gap" photos after the walk confused more than they
    // helped (9 Nov: prompts the user could not follow); the coverage is only logged
    debugPrint('LimbScan coverage after the walk ${(100 * _coverage).toStringAsFixed(0)} %');
    _done();
  }

  // ---- 3. the gaps: what the walk did not see ------------------------------------------------------------------
  /// After the walk: if part of the arm has no photos yet and a place the user already walked through (never round
  /// to the patient's head) at another height would see it, ask for a few photos there; else done.
  void _startGaps() {
    final c = _cov, p = _pose;
    if (c == null || p == null || c.share >= coverageGoal) return _done();
    final (az, el) = _azEl(p);
    final t = c.nextTarget(_nearAz(), az, el);
    debugPrint('LimbScan coverage after the walk ${(100 * c.share).toStringAsFixed(0)} %, gap target '
        '${t == null ? 'none reachable' : '${t.az.toStringAsFixed(0)}/${t.el.toStringAsFixed(0)} deg, ${t.gain} patches'}');
    if (t == null) return _done();
    setState(() {
      _gapMode = true;
      _gap = t;
      _gapShots = 0;
      _gapSince = _now;
      _gapBest = c.share;
      _gapGainAt = _now;
    });
    HapticFeedback.mediumImpact();
    _speak('Almost done. A few more photos of ${c.partOf(t.cells)}.', urgent: true);
  }

  /// After each gap photo: done when covered or out of photos/time, else the next place.
  void _nextGap() {
    final c = _cov, p = _pose;
    if (c == null || p == null) return _done();
    if (c.share >= coverageGoal || _gapShots >= gapMaxShots || _now - _gapSince > gapMaxMs) {
      HapticFeedback.heavyImpact();
      return _done();
    }
    final (az, el) = _azEl(p);
    final t = c.nextTarget(_nearAz(), az, el);
    if (t == null) {
      HapticFeedback.heavyImpact();
      return _done();
    }
    _gap = t;
  }

  /// The walk's directions within 120 degrees (along the walk) of where the phone is: the gap step is a short
  /// extra near the walk's end, not a second walk back round the hand.
  List<double> _nearAz() => [
        for (var k = 0; k < _shotAz.length && k < _shotPos.length; k++)
          if ((_shotPos[k] - _arc.position).abs() <= 120) _shotAz[k],
      ];

  /// Where on the walk (degrees from its start) the walk photo nearest to azimuth [az] was taken.
  double _walkPosOf(double az) {
    var best = 0, d = 1e9;
    for (var k = 0; k < _shotAz.length && k < _shotPos.length; k++) {
      final e = ScanArc.diff(_shotAz[k], az).abs();
      if (e < d) {
        d = e;
        best = k;
      }
    }
    return _shotPos.isEmpty ? 0 : _shotPos[best];
  }

  /// The walk's direction and height of the phone now (as in _onPose, from the camera's forward).
  (double, double) _azEl(ArPose p) {
    final live = _live != null && _now - _live!.t < 600 ? _live : null;
    final look = live?.dir ?? p.fwd;
    return ((math.atan2(-look[0], -look[2]) * 180 / math.pi + 360) % 360, math.asin((-look[1]).clamp(-1.0, 1.0)) * 180 / math.pi);
  }

  /// Guidance and photos while filling the gaps: to the target place (walk direction, then height), then a photo
  /// whenever the phone's view would cover patches still missing.
  void _gapPose(ArPose p, double az, double el, {required bool inView, required bool moved, required bool steady}) {
    final c = _cov, t = _gap, vp = p.vp;
    if (c == null || t == null || vp == null) return;
    if (c.share > _gapBest + 0.005) {
      _gapBest = c.share;
      _gapGainAt = _now;
    }
    if (c.share >= coverageGoal || _now - _gapSince > gapMaxMs || _now - _gapGainAt > gapStallMs) {
      debugPrint('LimbScan gap step over: ${(100 * c.share).toStringAsFixed(0)} % covered, $_gapShots photos');
      HapticFeedback.heavyImpact();
      return _done();
    }
    final part = c.partOf(t.cells);
    final dAz = ScanArc.diff(az, t.az);
    final dEl = t.el - el; // >0: go higher
    final gain = c.gain(p.pos, vp);
    final close = dAz.abs() <= 15 && dEl.abs() <= 12;
    if (!inView) {
      _setHint(const Hint('Point the phone at the arm', Tone.warn, Icons.center_focus_strong_rounded));
    } else if (moved) {
      _setHint(const Hint('Keep the fingers still, as they were', Tone.warn, Icons.back_hand_rounded));
    } else if (!steady) {
      _setHint(const Hint('Slow down a little', Tone.warn, Icons.slow_motion_video_rounded));
    } else if (gain >= 3 || close) {
      _setHint(Hint(gain >= 2 ? 'Hold still: photographing $part' : 'Hold there, aim at $part', Tone.good,
          Icons.camera_alt_rounded));
    } else if (dAz.abs() > 15) {
      // along the walk's own path, never the short way round: that crosses the patient's head (9 Nov: the target was
      // the walk's start, 180 degrees away, and the short way sent the user behind the patient)
      final back = _walkPosOf(t.az) < _arc.position;
      final fwd = _go ?? 'left';
      final way = back ? (fwd == 'left' ? 'right' : 'left') : fwd;
      final far = (_walkPosOf(t.az) - _arc.position).abs() > 60;
      _setHint(Hint(far ? 'Walk back to the $way, toward where you started' : 'Walk back to the $way a little', Tone.good,
          way == 'left' ? Icons.west_rounded : Icons.east_rounded));
    } else if (dEl < 0) {
      _setHint(Hint('Lower the phone and look up at $part', Tone.good, Icons.south_rounded));
    } else {
      _setHint(Hint('Raise the phone and look down at $part', Tone.good, Icons.north_rounded));
    }
    if (_warm && inView && !moved && steady && gain >= 2 && !_arc.duplicate(p.pos, p.fwd) && !_capturing &&
        p.t - _lastShotMs > 400 && _scanId != null) {
      _capture(p, az, el);
    }
  }

  void _extraShot() {
    if (!_extraOn || ++_extraShots < 3) return;
    _extras.removeAt(0);
    _extraShots = 0;
    if (_extras.isEmpty) return _done();
    HapticFeedback.mediumImpact();
    _speak('One more: ${_extras.first.$1}.', urgent: true);
  }


  void _beginScan() {
    _confirmTimer?.cancel();
    if (_arm == null || _stage != Stage.confirm) return;
    // the walk's left/right sense is fixed for the whole walk (the dial must not jump)
    final p = _pose;
    // (a point 40 cm ahead stands in for the hand: only the sense of the walk is needed)
    // the walk starts at the palm (its first dot faces it straight on), when the palm's direction is known
    // (not beside it on the thumb side: with the hand up that is the patient's face, and the app sent the user
    // there, 8 Nov; from the palm the walk goes whichever way is free)
    // the hand's sides as they were when it was found at the start (it may have turned since)
    final palm = _startPalm ?? _palmAz, thumb = _startThumb ?? _azFrom(_thumbN);
    // MyFit's walk: from where the phone is (the thumb side, the start view) toward the palm, round the little finger
    // and the back, 300 degrees; over the head is the only part left out. The way is set from the hand (toward the
    // palm), so the first steps cannot go over the head. Without the hand's sides: either way, from where it is
    //
    // The dots are fixed on the hand, not on where the phone happens to be: the first 65 degrees from the palm toward
    // the thumb, the last just before the head (10 Nov 16:25: the start was taken where the phone stood, facing the
    // palm, so the 300 degrees ended past the head). Started elsewhere, the app first sends the user to the first dot.
    _arc.origin = null;
    _arc.walkDir = null;
    _arc.startFirst = false;
    // the first dot where the phone stood when the hand was found on the thumb side (the toward-and-back move does
    // not go round it), see walkStart
    final plan = palm == null || thumb == null || widget.config.pose == 'resting'
        ? null
        : walkStart(palm, thumb, _startAz, here: _startHere);
    if (plan != null) {
      _arc.origin = plan.origin;
      _arc.walkDir = plan.walkDir;
      _arc.startFirst = true;
    }
    _turnedSince = null;
    _walkTurnSince = null;
    debugPrint('LimbScan palm: ${palm?.toStringAsFixed(0) ?? 'unknown'} deg, thumb ${thumb?.toStringAsFixed(0) ?? 'unknown'}, '
        'walk starts at ${_arc.origin?.toStringAsFixed(0) ?? 'the first photo'} from ${_palmN.length} sightings; '
        'phone at the start ${_startAz?.toStringAsFixed(0) ?? '?'}, seen from ${_startPhiAt?.toStringAsFixed(0) ?? '?'} deg, '
        'now ${_phiLive?.toStringAsFixed(0) ?? '?'} deg; palm now ${_palmAz?.toStringAsFixed(0) ?? '?'}');
    _trace.mark('plan', {
      'palm': palm,
      'thumb': thumb,
      'origin': _arc.origin,
      'walkDir': _arc.walkDir,
      'startAz': _startAz,
      'here': _startHere,
      'phiAt': _startPhiAt,
      'phiNow': _phiLive,
    });
    _walkPalm = palm;
    _startAz = _startPalm = _startThumb = null;
    _walkSign = p == null ? 1 : ScanRings.rightSign([for (var k = 0; k < 3; k++) p.pos[k] + 0.4 * p.fwd[k]], p.pos, p.right);
    _covShots.clear();
    _gapMode = false;
    _rebuildCoverage();
    setState(() => _stage = Stage.scan);
    _speak(_arc.walkDir == null
        ? 'Now walk slowly round the hand, either way, keeping it on the screen.'
        : 'Now walk slowly to the ${walkWord(_arc.walkDir!, _walkSign)}, keeping the hand on the screen.', urgent: true);
  }

  // ---- 2. walk around the hand --------------------------------------------------------------------------------
  /// The phone's height above the hand, degrees, within which photos are taken: from the hand's own height scans came
  /// out 5-14 % small on 4 of 5 (7 Nov), from 8-20 degrees above within about 3 %.
  // MyFit's frames: 5-8 degrees above the hand; behind the head, looking up at the raised hand, the phone is below it
  // (10 Nov: 'hold the phone higher' there blocked the last dots)
  // up to 60: the last part of the walk lifts the phone over the patient's head (10 Nov)
  static const minElevation = -20.0, maxElevation = 60.0;
  double _walkSign = 1; // +1: walking to the screen's right increases the azimuth
  int _blurry = 0; // photos rejected as blurry in a row
  final List<List<double>> _poses = []; // the hand's shape in the last few frames
  final List<(double, List<double>)> _posesAt = []; // the hand's shape at each photo, with where it was on the walk
  int? _movedSince; // when the fingers first looked moved (it must last before it counts)
  /// The hand's shape now: the per-angle median of the last few frames (one noisy frame does not count).
  List<double>? get _poseNow {
    if (_poses.length < 3) return null;
    return [
      for (var i = 0; i < _poses.first.length; i++) (_poses.map((p) => p[i]).toList()..sort())[_poses.length ~/ 2],
    ];
  }

  void _onPose(ArPose p) {
    if (!_torchSet) {
      _torchSet = true;
      setState(() => _torch = true);
      LimbCapture.setTorch(true).ignore();
    }
    final prev = _pose;
    _pose = p;
    _poseN.value = p;
    if (prev != null && p.isTracking && prev.isTracking) _pathSinceTracking += _dist(p.pos, prev.pos);
    if (prev != null && p.t > prev.t) {
      final dt = (p.t - prev.t) / 1000.0;
      _rotSpeed = 0.7 * _rotSpeed + 0.3 * angleDeg(p.fwd, prev.fwd) / dt;
      _linSpeed = 0.7 * _linSpeed + 0.3 * _dist(p.pos, prev.pos) / dt;
    }
    if (!p.isTracking) {
      _trackingSince = null;
      _pathSinceTracking = 0;
      _setHint(_trackingHint(p.reason));
      _refresh();
      return;
    }
    _trackingSince ??= p.t;
    if (_stage == Stage.place) {
      _setHint(
        _warm
            ? (_now - _lastHandAt < 600
                ? (_gap0 != null && _upright && _atStart && _spreadSince != null && _now - _spreadSince! < 3000
                    // no finger named: a patient may have fewer fingers (and the landmarker may imagine one)
                    ? const Hint('Fingers a little apart, if possible', Tone.info, Icons.back_hand_rounded)
                    : _startHint())
                : const Hint('Point the phone at the hand', Tone.good, Icons.back_hand_rounded))
            : const Hint('Move the phone slowly so it can start tracking', Tone.info, Icons.screen_rotation_alt_rounded),
      );
    }
    if (_stage == Stage.calibrate) {
      _calibrate(p);
      _refresh();
      return;
    }
    final arm = _arm;
    if (_stage != Stage.scan || arm == null || _finishing) {
      _refresh();
      return;
    }
    final mid = arm.mid;
    final live = _live != null && _now - _live!.t < 600 ? _live : null;
    _checkPlace(p, arm, live?.dir);
    // where the phone is on the walk: the direction from the phone to the palm the camera sees (the landmarks' ray),
    // which has no distance in it. The hand's estimated 3D place was used for a while: when it was off (placed from
    // the thumb side at 22 cm for 36, 10 Nov 17:05; or 14 cm for 30, 11:28), every step counted for two and the dots
    // ran ahead. Without the hand in view the walk does not move.
    final look = live?.dir ?? p.fwd;
    final az = (math.atan2(-look[0], -look[2]) * 180 / math.pi + 360) % 360;
    final el = math.asin((-look[1]).clamp(-1.0, 1.0)) * 180 / math.pi;
    final vp = p.vp;
    final q = vp == null ? null : project(vp, mid, const Size(1, 1));
    final centred = q != null && q.dx > 0.1 && q.dx < 0.9 && q.dy > 0.08 && q.dy < 0.85;
    final inView = live != null || (centred && arm.visibleShare(vp!) >= 0.5);
    // photos only when they are good: the whole hand on screen and big enough on it (the fingers get enough pixels),
    // judged from the picture itself, and the phone nearly still (sharp photos)
    final handIn = live != null ? _allInFrame(live.lm) : (vp != null && arm.handInView(vp));
    final big = live == null || _handSize(live.lm) >= 0.15;
    // walking pace is fine: the blur check on each photo rejects the shaky ones
    final steady = _rotSpeed < 90 && _linSpeed < 0.6; // only a real swing: the blur check judges each photo
    // the fingers must stay as they were at the first photo: photos of a hand that changed shape cannot make one model
    // compared with the photos taken from nearby (within 25 degrees on the walk): the shape the landmarker sees
    // changes a little with the viewing angle (fingers hiding each other from the side), a real movement much more
    final pn = _poseNow;
    final refs = [for (final r in _posesAt) if ((r.$1 - _arc.position).abs() <= 25) r.$2];
    var change = 0.0;
    if (pn != null && live != null && refs.isNotEmpty) {
      final d = [for (final r in refs) poseChange(pn, r)]..sort();
      change = d[d.length ~/ 2];
    }
    if (change > 25) {
      _movedSince ??= _now;
    } else {
      _movedSince = null;
    }
    final moved = _movedSince != null && _now - _movedSince! > 700;
    if (moved && _now - _hintAt > 900) {
      debugPrint('LimbScan fingers: shape change ${change.toStringAsFixed(1)} deg vs ${refs.length} nearby photos');
    }
    if (live != null) _arc.track(az, _now);
    _markEvery('walk', 200, () => {
          'pos': _arc.position,
          'az': az,
          'el': el,
          'seen': live != null,
          'done': _arc.dotsDone,
          'next': _arc.nextDot,
          'phi': _phiLive,
        });
    final wants = _arc.wants(el);
    final dup = _arc.duplicate(p.pos, p.fwd);
    final high = el >= minElevation && el <= maxElevation;
    // the way the walk goes; the other way only when a dot was really missed (10 Nov: a step past an unfinished dot
    // flipped the arrow mid-walk)
    final w = _arc.walkDir;
    // before the first dot (the thumb side) is done and the phone is past it: toward it (the other way)
    final toFirst = _arc.startFirst && !_arc.dotDone(0) && _arc.position > ScanArc.dotStep / 2;
    // still at the start, and the hand no longer shows its thumb side: it turned, the phone did not go round
    final o = _arc.origin;
    final turnedNow = _arc.startFirst && !_arc.dotDone(0) && live != null && o != null &&
        ScanArc.diff(az, o).abs() < 30 && _handTurned;
    if (turnedNow) {
      _turnedSince ??= _now;
    } else if (live != null) {
      _turnedSince = null;
    }
    // a moment's misreading is not a turn; a turn that lasts 8 s is the hand's new place: the walk is planned again
    // from the hand as it is now (never stuck on it)
    final turned = _turnedSince != null && _now - _turnedSince! > 600;
    if (turned && _now - _turnedSince! > 8000 && _arc.photos == 0) _replan(az);
    final walkTurned = _walkTurned(live != null);
    // a hole in the photos (ticks on the ring, the hole amber): back to it, or on to it if gone past the other way
    final gw = _arc.gapWay;
    final inGap = _arc.gap != null && gw == null;
    _go = w == null ? null : walkWord((_arc.mustGoBack || toFirst) ? -w : (gw != null ? gw * w : w), _walkSign);
    final go = _go == null ? '' : ' to the $_go';
    if (_gapMode) {
      _gapPose(p, az, el, inView: inView, moved: moved, steady: steady);
      _refresh();
      return;
    }
    // the end of the walk is checked on every frame, not only after a photo (no photo: it never ended, 10 Nov)
    if (_arc.complete && _stage == Stage.scan && !_finishing) {
      HapticFeedback.heavyImpact();
      _afterWalk();
      _refresh();
      return;
    }
    // one instruction at a time, most important first
    if (!inView) {
      _setHint(const Hint('Point the phone at the hand', Tone.warn, Icons.center_focus_strong_rounded));
    } else if (!handIn) {
      _setHint(const Hint('Keep the whole hand on screen', Tone.warn, Icons.fit_screen_rounded));
    } else if (!big) {
      _setHint(const Hint('A bit closer to the hand', Tone.warn, Icons.zoom_in_rounded));
    } else if (turned) {
      _setHint(_turnedHint);
    } else if (walkTurned) {
      _setHint(const Hint('Patient: keep the hand still, do not turn it', Tone.warn, Icons.back_hand_rounded));
    } else if (moved) {
      _setHint(const Hint('Keep the fingers still, as they were', Tone.warn, Icons.back_hand_rounded));
    } else if (!steady) {
      _setHint(const Hint('Slow down a little', Tone.warn, Icons.slow_motion_video_rounded));
    } else if (_arc.outside) {
      // behind the hand: the patient is there
      final way = (_arc.fromCentre > 0 ? -1 : 1) * _walkSign > 0 ? 'right' : 'left';
      _setHint(Hint('Too far round: back toward the palm, to the $way', Tone.warn,
          way == 'left' ? Icons.west_rounded : Icons.east_rounded));
    } else if (!high) {
      // photos from the hand's own height came out 5-14 % small (7 Nov); from above, within 2-3 %
      _setHint(el < minElevation
          ? const Hint('Hold the phone a little higher, looking down at the hand', Tone.warn, Icons.north_rounded)
          : const Hint('Hold the phone a little lower', Tone.warn, Icons.south_rounded));
    } else if (_arc.walkDir == null) {
      _setHint(const Hint('Walk slowly round the hand, either way', Tone.good, Icons.swap_horiz_rounded));
    } else if (toFirst) {
      // started past the first dot (facing the palm): the thumb side first; no other dot takes photos till then
      _setHint(Hint('First: walk$go until the thumb is nearest you', Tone.warn,
          _go == 'left' ? Icons.west_rounded : Icons.east_rounded));
    } else if (_arc.mustGoBack) {
      _setHint(Hint('Go back$go: a dot was missed', Tone.warn, _go == 'left' ? Icons.west_rounded : Icons.east_rounded));
    } else if (gw != null) {
      _setHint(Hint(gw < 0 ? 'Go back a little$go: a gap in the photos' : 'A little$go: a gap in the photos',
          Tone.warn, _go == 'left' ? Icons.west_rounded : Icons.east_rounded));
    } else if (inGap) {
      _setHint(const Hint('Slowly here: filling the gap', Tone.good, Icons.slow_motion_video_rounded));
    } else {
      _setHint(Hint('Walk slowly$go', Tone.good, _go == 'left' ? Icons.west_rounded : Icons.east_rounded));
    }
    if (_warm &&
        inView &&
        handIn &&
        big &&
        high &&
        !moved &&
        !turned &&
        steady &&
        (_extraOn ? ScanArc.diff(az, _extras.first.$2).abs() <= 10 : wants) &&
        !dup &&
        !_capturing &&
        p.t - _lastShotMs > 300 &&
        _scanId != null) {
      _capture(p, az, el);
    }
    _refresh();
  }

  int _turnLogAt = 0;
  int? _turnedSince;

  /// The hand stayed turned: the walk from the hand as it is now (its first dot on its thumb side now).
  void _replan(double az) {
    _turnedSince = null;
    final palm = _azFrom(_tail(_palmN, 30)), thumb = _azFrom(_tail(_thumbN, 30));
    final plan = palm == null || thumb == null ? null : walkStart(palm, thumb, null);
    debugPrint('LimbScan hand stayed turned: walk planned again, palm ${palm?.toStringAsFixed(0)}, '
        'start ${plan?.origin.toStringAsFixed(0)} (phone at ${az.toStringAsFixed(0)})');
    if (plan == null) return;
    _arc.restartAt(plan.origin, plan.walkDir);
    _walkPalm = palm;
    _startPhiAt = null; // no more turn checks: this is the hand's place now
  }

  int? _walkTurnSince;

  /// Whether the hand turned during the walk (the patient following the phone with the palm): where its palm faces
  /// against where it faced at the start, while the palm side is in view (the first 140 degrees of the walk), for
  /// 1.5 s. A hint only, never a block: a misreading must not stop the walk.
  bool _walkTurned(bool seen) {
    final p0 = _walkPalm, pn = _azFrom(_tail(_palmN, 15));
    // only where the hand finder reads the palm's direction right: from facing the palm round the little finger's
    // side (from the thumb side it is wrong: the walk's first stretch)
    final now = (_startPhiAt ?? 75) - _arc.position; // degrees from the palm toward the thumb, here
    if (!seen || p0 == null || pn == null || now > 20 || now < -150 || !_arc.dotDone(0)) {
      if (seen) _walkTurnSince = null;
      return false;
    }
    final d = ScanArc.diff(pn, p0);
    if (d.abs() > 45) {
      _walkTurnSince ??= _now;
      if (_now - _turnLogAt > 1500) {
        _turnLogAt = _now;
        debugPrint('LimbScan hand turned? palm faces ${pn.toStringAsFixed(0)} vs ${p0.toStringAsFixed(0)} at the start '
            '(${d.toStringAsFixed(0)} deg) at ${_arc.position.toStringAsFixed(0)} deg of the walk');
      }
    } else {
      _walkTurnSince = null;
    }
    return _walkTurnSince != null && _now - _walkTurnSince! > 1500;
  }

  /// The hand's size on screen: the larger side of its landmarks' box, as a share of the frame's height (portrait
  /// 9:16, so a width counts 9/16).
  static double _handSize(List<double> lm) {
    var x0 = 1.0, x1 = 0.0, y0 = 1.0, y1 = 0.0;
    for (var i = 0; i + 1 < lm.length; i += 2) {
      x0 = math.min(x0, lm[i]);
      x1 = math.max(x1, lm[i]);
      y0 = math.min(y0, lm[i + 1]);
      y1 = math.max(y1, lm[i + 1]);
    }
    return math.max((x1 - x0) * 9 / 16, y1 - y0);
  }

  /// Every hand landmark (fingertips included) inside the camera frame, with a small margin.
  static bool _allInFrame(List<double> lm, {double m = 0.01}) {
    for (var i = 0; i + 1 < lm.length; i += 2) {
      if (lm[i] < m || lm[i] > 1 - m || lm[i + 1] < m || lm[i + 1] > 1 - m) return false;
    }
    return true;
  }

  double _dist(Vec3 a, Vec3 b) =>
      math.sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));

  Hint _trackingHint(String? reason) => switch (reason) {
    'INSUFFICIENT_LIGHT' => Hint(
      _arc.photos == 0 ? 'Too dark: add light or turn on the torch' : 'Too dark: turn on a room light',
      Tone.warn,
      Icons.flashlight_on_rounded,
    ),
    'EXCESSIVE_MOTION' => const Hint('Moving too fast: slow down', Tone.warn, Icons.slow_motion_video_rounded),
    'INSUFFICIENT_FEATURES' => const Hint(
      'Point at the arm and the table around it',
      Tone.warn,
      Icons.center_focus_strong_rounded,
    ),
    'CAMERA_UNAVAILABLE' => const Hint('Camera unavailable', Tone.warn, Icons.no_photography_rounded),
    _ => const Hint('Move the phone slowly so it can start tracking', Tone.info, Icons.screen_rotation_alt_rounded),
  };

  Future<void> _capture(ArPose p, double az, double el) async {
    _capturing = true;
    _lastShotMs = p.t;
    try {
      final f = await LimbCapture.capture(_dir!);
      // blur check against the TYPICAL recent frame (not the best one ever seen)
      _sharpHist.add(f.sharpness);
      if (_sharpHist.length > 25) _sharpHist.removeAt(0);
      final sorted = [..._sharpHist]..sort();
      final median = sorted[sorted.length ~/ 2];
      // only clearly blurred photos (0.8 of the typical rejected one walking photo in three, 10 Nov)
      if (_sharpHist.length >= 5 && f.sharpness < 0.7 * median) {
        _trace.mark('blurry', {'sharp': f.sharpness, 'median': median});
        // the refused photo kept with the recording (to see why it scored low), then deleted
        final path = f.path;
        _trace.attach(path, 'refused_${_arc.photos}_${f.sharpness.round()}.jpg').whenComplete(() => File(path).delete().ignore());
        // one blurry photo is just retried; say something only when it keeps happening
        if (++_blurry >= 3) _setHint(const Hint('Slow down a little: photos are blurry', Tone.info, Icons.blur_on_rounded), force: true);
        return;
      }
      _blurry = 0;
      // where the arm is in this photo, for the server's cut-out
      final seed = imagePoint(f.pose, f.k, f.width, f.height, palmPoint(_arm!)) ??
          imagePoint(f.pose, f.k, f.width, f.height, _arm!.mid);
      if (seed != null) f.seg = {'mode': 'auto', 'seed': seed, 'roi': imageOutline(f.pose, f.k, f.width, f.height, _arm!)};
      _arc.add(el, p.pos, p.fwd);
      _trace.mark('shot', {
        'n': _arc.photos,
        'pos': _arc.position,
        'az': az,
        'el': el,
        'dot': ScanArc.dotAt(_arc.position),
        'sharp': f.sharpness,
      });
      if (!_gapMode) {
        _shotAz.add(az); // the walk's directions: the only ones the gap guide may send the user to
        _shotPos.add(_arc.position);
      }
      if (p.vp != null) {
        _covShots.add((List<double>.from(p.pos), List<double>.from(p.vp!)));
        _cov?.addPhoto(p.pos, p.vp!);
      }
      final pz = _poseNow;
      if (pz != null) _posesAt.add((_arc.position, pz));
      HapticFeedback.selectionClick();
      _uploads?.add(f);
      if (_gapMode) {
        _gapShots++;
        _nextGap();
      } else if (_extraOn) {
        _extraShot();
      } else if (_arc.complete && _stage == Stage.scan) {
        HapticFeedback.heavyImpact();
        _afterWalk();
      }
    } on PlatformException catch (_) {
      // not tracking / busy: just try again on a later pose
    } finally {
      _capturing = false;
    }
  }

  /// Complete (or Finish without the last views): like a walk that ends by itself.
  Future<void> _complete() async {
    if (_gapMode) {
      _gapMode = false;
      return _done();
    }
    if (!_arc.canFinish) {
      final ok = await showDialog<bool>(
        context: context,
        builder: (c) => AlertDialog(
          title: const Text('Dots still open'),
          content: Text('${_arc.dotsDone} of ${ScanArc.dots} dots done (${_arc.photos} photos): parts of the hand were '
              'not photographed and the scan may fail. Go to the amber dots, or process anyway?'),
          actions: [
            TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Keep scanning')),
            FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Process')),
          ],
        ),
      );
      if (ok != true) return;
    }
    _extras = [];
    _done();
  }

  /// All dots done: the photos are sent and the server starts. (A two-lens "size photo" came here until 12 Nov: its
  /// size was 4-8 % off against the tape and the phone's tracking alone was closer, so it is gone.)
  void _done() {
    _gapMode = false;
    if (_stage == Stage.done || _finishing) return;
    setState(() => _stage = Stage.done);
    HapticFeedback.heavyImpact();
    _speak('All dots done.', urgent: true);
    _finish(auto: true);
  }

  Future<void> _finish({bool auto = false}) async {
    if (_scanId == null || _uploads == null) return;
    final n = _arc.photos;
    if (!auto && !_arc.canFinish) {
      final ok = await showDialog<bool>(
        context: context,
        builder: (c) => AlertDialog(
          title: const Text('Dots still open'),
          content: Text('${_arc.dotsDone} of ${ScanArc.dots} dots done ($n photos): parts of the hand were not '
              'photographed and the scan may fail. Go to the amber dots, or process anyway?'),
          actions: [
            TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Keep scanning')),
            FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Process')),
          ],
        ),
      );
      if (ok != true) return;
    }
    setState(() => _finishing = true);
    _outcome = 'finished';
    final up = _uploads!;
    String? problem;
    try {
      await up.drain();
      if (up.failed > 0) {
        up.retryFailed(); // one more round for photos that failed (Wi-Fi drop, tunnel hiccup)
        await up.drain();
      }
      await _sendLog();
      await _sendMotion();
      await _startWithRetry();
    } catch (e) {
      problem = '$e';
    }
    if (!mounted) return;
    if (problem != null) {
      setState(() => _finishing = false);
      await showDialog<void>(
        context: context,
        builder: (c) => AlertDialog(
          title: const Text('Could not reach the server'),
          content: const Text(
            'The photos are on the server: it starts processing the scan by itself within a few minutes. '
            'It then shows in the list on the home screen.',
          ),
          actions: [FilledButton(onPressed: () => Navigator.pop(c), child: const Text('OK'))],
        ),
      );
      return;
    }
    Navigator.of(context).pushReplacement(
      MaterialPageRoute(
        builder: (_) => ResultScreen(api: _api, scanId: _scanId!),
      ),
    );
  }

  /// Never holds a scan up: without it the model just keeps the size from the phone's tracking.
  Future<void> _sendMotion() async {
    try {
      final path = await LimbCapture.motionStop();
      if (path != null) await _api.uploadMotion(_scanId!, path);
    } catch (e) {
      debugPrint('LimbScan motion upload failed: $e');
    }
  }

  // ---- the tracking lost its place ---------------------------------------------------------------------------------
  int? _offSince; // since when the hand seen is not where the arm was placed
  bool _lostPlace = false; // said once per scan

  /// The hand the camera sees must be where the arm was placed in the tracking's frame: the placed palm lies on the
  /// ray to the palm in the picture, to a few cm (the cylinder follows the hand as it is triangulated, see _refine).
  /// When the tracking starts again or re-finds its place, its frame moves and the placed arm with it: the hand is then
  /// seen somewhere else and _refine refuses it ("not the same hand"). The photos' positions before and after no longer
  /// fit together and the size comes out 4-11 % wrong (12 Nov: 4 of the 6 scans where the server found the arm over
  /// 10 cm from where the app had it; none of the 18 others). The same holds when the patient moves the arm that far.
  /// Over 15 cm off the ray for 2 s: the user is told and can start again on the spot. (Against each scan's final
  /// placement, 10-12 Nov: the 19 scans without the fault sit 1-5.5 cm off in the median photo, one of them up to 16 cm
  /// for a moment; the 6 with it 19 cm to over a metre.)
  void _checkPlace(ArPose p, ArmCylinder arm, Vec3? ray) {
    if (_lostPlace || ray == null) return;
    final h = palmPoint(arm);
    final v = [h[0] - p.pos[0], h[1] - p.pos[1], h[2] - p.pos[2]];
    final along = v[0] * ray[0] + v[1] * ray[1] + v[2] * ray[2];
    final off = math.sqrt(math.max(0.0, v[0] * v[0] + v[1] * v[1] + v[2] * v[2] - along * along));
    if (along > 0 && off <= 0.15) {
      _offSince = null;
      return;
    }
    _offSince ??= _now;
    if (_now - _offSince! < 2000) return;
    _lostPlace = true;
    debugPrint('LimbScan place: the hand is ${(off * 100).round()} cm from where the arm was placed, '
        '${_arc.photos} photos so far');
    _trace.mark('lost_place', {'off': off, 'photos': _arc.photos});
    _askRestart();
  }

  Future<void> _askRestart() async {
    HapticFeedback.heavyImpact();
    _speak('The phone lost its place. Start again.', urgent: true);
    final again = await showDialog<bool>(
      context: context,
      barrierDismissible: false,
      builder: (c) => AlertDialog(
        title: const Text('The phone lost its place'),
        content: const Text(
          'Its tracking jumped, or the arm moved, so this scan would come out the wrong size. Start again: keep the '
          'camera on the hand and the room the whole time, do not cover the lens, and the arm stays where it is.',
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Keep going anyway')),
          FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Start again')),
        ],
      ),
    );
    if (again != true || !mounted || _finishing) return;
    _outcome = 'restarted';
    await _sendLog(); // kept in the server's logs folder even though the scan is deleted
    if (_scanId != null) _api.delete(_scanId!).ignore();
    if (!mounted) return;
    Navigator.of(context).pushReplacement(MaterialPageRoute(
        builder: (_) => CaptureScreen(config: widget.config, env: widget.env, group: widget.group)));
  }

  Future<void> _startWithRetry() async {
    for (var attempt = 0; ; attempt++) {
      try {
        final a = _arm;
        return await _api.start(_scanId!, arm: a == null ? null : {'a': a.a, 'b': a.b, 'r': a.r});
      } catch (_) {
        // about a minute: a network blip lasted longer than the 15 s this used to wait (10 Nov)
        if (attempt >= 9) rethrow;
        await Future<void>.delayed(Duration(seconds: math.min(2 + attempt, 8)));
      }
    }
  }

  Future<void> _cancel() async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (c) => AlertDialog(
        title: const Text('Discard this scan?'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('No')),
          FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Discard')),
        ],
      ),
    );
    if (ok != true) return;
    _outcome = 'cancelled';
    await _sendLog(); // kept in the server's logs folder even though the scan is deleted
    if (_scanId != null) _api.delete(_scanId!).ignore();
    if (mounted) Navigator.pop(context);
  }

  /// The light must not change once photos exist: photos before and after look different to the 3D
  /// reconstruction (it splits the scan in two) and switching the torch reconfigures the AR camera.
  bool get _torchLocked => _arc.photos > 0;

  Future<void> _toggleTorch() async {
    if (_torchLocked) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text(
            'The light must stay the same during a scan. Set the torch before the first photo, '
            'or start a new scan.',
          ),
        ),
      );
      return;
    }
    setState(() => _torch = !_torch);
    await LimbCapture.setTorch(_torch);
  }

  // ---- UI -----------------------------------------------------------------------------------------------------
  // The camera, a slim top bar, and one card at the bottom. Before the scan the card says what to do; while scanning
  // the guidance is on the camera image around the hand (WalkHud), so the eyes stay on the hand, and the card only
  // holds the counts and Complete.
  @override
  Widget build(BuildContext context) {
    if (_stage != _tracedStage) {
      _tracedStage = _stage;
      _trace.mark('stage', {'stage': _stage.name});
    }
    final pad = MediaQuery.paddingOf(context);
    final scanning = _stage == Stage.scan;
    final banner = _banner != null && _now - _bannerAt < 2800 ? _banner : null;
    // The camera in a FIXED frame with the camera image's own 9:16 proportions (nothing cropped), sized once from
    // the screen: the instruction bar above it and the guide card below never change
    // its size (a frame that followed the card's height reset ARCore's display geometry mid-scan and broke tracking).
    // No 3D guide drawn on the arm: the ring around the hand shows the progress.
    final size = MediaQuery.sizeOf(context);
    const topH = 60.0, bottomH = 72.0, aspect = 9 / 16; // the camera image's own proportions (portrait)
    final camH = size.height - pad.top - 8 - topH - 8 - bottomH - pad.bottom - 20;
    final camW = math.min(size.width - 16, camH * aspect);
    final camHf = camW / aspect;
    final camTop = pad.top + 8 + topH + 8;
    final camera = Stack(
      children: [
        const Positioned.fill(child: ArCameraView()),
        Positioned.fill(
          child: LayoutBuilder(
            builder: (context, box) => GestureDetector(
              behavior: HitTestBehavior.translucent,
              onTapUp: (d) => _onTap(d.localPosition, box.biggest),
            ),
          ),
        ),
        if (_stage == Stage.fitting)
          Positioned.fill(
            child: LimbOverlay(
              limb: _limbN,
              pose: _poseN,
              locked: _lockedN,
              armDistance: () => 0.35,
              sweep: _sweep,
            ),
          ),
        // the hand to copy at the start (line art of a scanned hand facing the palm): white while looking for the hand,
        // green when it is found
        if (_stage == Stage.place && _upright)
          Positioned.fill(
            child: IgnorePointer(
              child: ValueListenableBuilder<HandInfo?>(
                valueListenable: _handN,
                // a picture of the pose, not a template to fit (the dial says where to stand): faint
                builder: (_, h, _) => StartOutline(
                  left: !_thumbOnRight,
                  colour: (h == null ? Colors.white : kGreen).withValues(alpha: 0.55),
                ),
              ),
            ),
          ),
        // where the phone is round the hand, live (the start check's own angle): the dot into the green
        if (_stage == Stage.place && _upright && widget.config.pose != 'resting')
          Positioned(
            top: 10,
            right: 10,
            width: 112,
            height: 112,
            child: IgnorePointer(
              child: ValueListenableBuilder<double?>(
                valueListenable: _phiN,
                builder: (_, f, _) => StartDial(left: !_thumbOnRight, phi: f),
              ),
            ),
          ),
        if (_stage == Stage.place || _stage == Stage.confirm)
          Positioned.fill(child: IgnorePointer(child: CustomPaint(painter: _HandPainter(_handN)))),
        if (scanning) const Positioned.fill(child: IgnorePointer(child: Center(child: _Crosshair()))),
        if (scanning)
          Positioned.fill(
            child: IgnorePointer(
              child: WalkHud(
                arc: _arc,
                tick: _poseN,
                pulse: _pulse,
                text: _hint.text,
                icon: _hint.icon,
                colour: _toneColour,
                // the hints that name a way to go carry these icons
                arrow: switch (_hint.icon) {
                  Icons.west_rounded => -1,
                  Icons.east_rounded => 1,
                  Icons.swap_horiz_rounded => 2,
                  Icons.north_rounded when _gapMode => 3,
                  Icons.south_rounded when _gapMode => -3,
                  _ => 0,
                },
                ring: !_gapMode,
                mirror: ringMirror(_arc.walkDir, _walkSign), // the marker moves the way the user walks
              ),
            ),
          ),
        if (banner != null) Positioned(left: 12, right: 12, top: 12, child: _Banner(text: banner)),
      ],
    );
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        children: [
          Positioned(
            left: (size.width - camW) / 2,
            top: camTop,
            width: camW,
            height: camHf,
            child: ClipRRect(borderRadius: BorderRadius.circular(18), child: camera),
          ),
          Positioned(left: 12, right: 12, top: pad.top + 8, child: _topBar()),
          if (_stage != Stage.done && !_finishing)
            Positioned(
              left: 12,
              right: 12,
              bottom: pad.bottom + 12,
              child: scanning ? _scanCard() : _placeCard(),
            ),
          if (_stage == Stage.done && !_finishing) _doneOverlay(),
          if (_finishing) _uploadingOverlay(),
        ],
      ),
    );
  }

  Widget _topBar() {
    final scanning = _stage == Stage.scan || _stage == Stage.done;
    return Glass(
      radius: 22,
      padding: const EdgeInsets.fromLTRB(4, 4, 4, 10),
      child: Column(
        children: [
          Row(
            children: [
              IconButton(onPressed: _cancel, icon: const Icon(Icons.close_rounded, color: Colors.white)),
              Expanded(
                child: Text(
                  scanning ? 'Scanning' : 'Point at the hand',
                  style: const TextStyle(color: Colors.white, fontSize: 17, fontWeight: FontWeight.w700),
                ),
              ),
              if (scanning)
                Padding(
                  padding: const EdgeInsets.only(right: 4),
                  child: Text(
                    '${(100 * _arc.progress).round()}%',
                    style: const TextStyle(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800),
                  ),
                ),
              IconButton(
                onPressed: _toggleTorch,
                icon: Icon(
                  _torch ? Icons.flashlight_on_rounded : Icons.flashlight_off_rounded,
                  color: _torchLocked ? Colors.white38 : (_torch ? C.amber : Colors.white),
                ),
              ),
              IconButton(
                onPressed: () async {
                  await widget.config.setVoice(!widget.config.voice);
                  setState(() {});
                },
                icon: Icon(
                  widget.config.voice ? Icons.volume_up_rounded : Icons.volume_off_rounded,
                  color: Colors.white,
                ),
              ),
            ],
          ),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 14),
            child: LinearProgressIndicator(
              value: scanning ? _arc.progress : 0,
              minHeight: 6,
              borderRadius: BorderRadius.circular(4),
              color: kGreen,
              backgroundColor: Colors.white24,
            ),
          ),
        ],
      ),
    );
  }

  /// Before scanning: tap the arm, then a short look at the placed cylinder.
  Widget _placeCard() {
    final Widget lead;
    final String title, sub;
    var titleColour = Colors.white;
    switch (_stage) {
      case Stage.fitting:
        lead = const SizedBox(
          width: 30,
          height: 30,
          child: CircularProgressIndicator(strokeWidth: 3, color: Colors.white),
        );
        title = 'Hand found…';
        sub = 'Keep the phone still for a moment: the scan starts by itself.';
      case Stage.calibrate:
        lead = const Icon(Icons.swap_vert_rounded, color: Colors.white, size: 32);
        title = 'Move the phone slowly toward the hand and back';
        sub = 'About a hand\'s length, once or twice. This sets the size of the scan; the walk starts by itself.';
      default:
        final warn = _hint.tone == Tone.warn;
        lead = Icon(_hint.icon, color: warn ? C.amber : Colors.white, size: 32);
        title = _hint.text;
        if (warn) titleColour = C.amber;
        final how = _upright
            ? 'Patient: hand above the head, palm forward, kept still (not turned to the phone). You: the thumb side, '
                'the dot in the green.'
            : 'Arm resting on the table, no watch or band on it, hand still, fingers apart if possible, the whole '
                'hand on screen.';
        sub = '$how It starts by itself.';
    }
    return Glass(
      padding: const EdgeInsets.fromLTRB(18, 16, 14, 12),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              lead,
              const SizedBox(width: 14),
              Expanded(
                child: Text(
                  title,
                  style: TextStyle(color: titleColour, fontSize: 21, fontWeight: FontWeight.w800, height: 1.15),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(sub, style: TextStyle(color: Colors.white.withValues(alpha: 0.75), fontSize: 14, height: 1.3)),
          if (_stage == Stage.calibrate) ...[
            const SizedBox(height: 12),
            LinearProgressIndicator(
              value: _calProgress,
              minHeight: 8,
              borderRadius: BorderRadius.circular(4),
              color: kGreen,
              backgroundColor: Colors.white24,
            ),
          ],
        ],
      ),
    );
  }

  Color get _toneColour => switch (_hint.tone) {
    Tone.good => kGreen,
    Tone.info => Colors.white,
    Tone.warn => C.amber,
  };

  /// While scanning: only the counts and Complete, nothing that needs reading while walking.
  Widget _scanCard() {
    final up = _uploads;
    final failed = (up?.failed ?? 0) > 0;
    final n = _arc.photos;
    final muted = TextStyle(color: Colors.white.withValues(alpha: 0.7), fontSize: 14);
    return Glass(
      padding: const EdgeInsets.fromLTRB(16, 4, 10, 4),
      child: SizedBox(
        height: 44,
        child: Row(
          children: [
            Text('${_arc.dotsDone}/${ScanArc.dots} dots · $n photos', style: muted),
            const SizedBox(width: 6),
            if (failed)
              const Icon(Icons.cloud_off_rounded, size: 16, color: C.red)
            else if ((up?.uploaded ?? 0) < n)
              Icon(Icons.cloud_upload_rounded, size: 16, color: Colors.white.withValues(alpha: 0.6))
            else if (n > 0)
              const Icon(Icons.cloud_done_rounded, size: 16, color: kGreen),
          ],
        ),
      ),
    );
  }

  Widget _doneOverlay() {
    final t = Theme.of(context).textTheme;
    return Positioned.fill(
      child: Container(
        color: const Color(0xE60A0F1C),
        alignment: Alignment.center,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            TweenAnimationBuilder<double>(
              tween: Tween(begin: 0.4, end: 1),
              duration: const Duration(milliseconds: 450),
              curve: Curves.elasticOut,
              builder: (_, v, child) => Transform.scale(scale: v, child: child),
              child: Container(
                width: 92,
                height: 92,
                decoration: const BoxDecoration(color: kGreen, shape: BoxShape.circle),
                child: const Icon(Icons.check_rounded, color: Colors.white, size: 60),
              ),
            ),
            const SizedBox(height: 18),
            Text('All dots done', style: t.headlineSmall),
            const SizedBox(height: 8),
            Text('Hold still: measuring the size…',
                textAlign: TextAlign.center, style: TextStyle(color: Colors.white.withValues(alpha: 0.85), fontSize: 16)),
          ],
        ),
      ),
    );
  }

  Widget _uploadingOverlay() {
    final up = _uploads;
    final total = math.max(1, up?.queued ?? 1);
    return Positioned.fill(
      child: Container(
        color: const Color(0xE60A0F1C),
        alignment: Alignment.center,
        padding: const EdgeInsets.all(32),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            SizedBox(
              width: 120,
              height: 120,
              child: CircularProgressIndicator(
                value: (up?.uploaded ?? 0) / total,
                strokeWidth: 8,
                color: kGreen,
                backgroundColor: C.line,
              ),
            ),
            const SizedBox(height: 20),
            Text('Sending photos', style: Theme.of(context).textTheme.headlineSmall),
            const SizedBox(height: 6),
            Text('${up?.uploaded ?? 0} of $total', style: Theme.of(context).textTheme.bodyMedium),
          ],
        ),
      ),
    );
  }
}

/// "Tap here": a soft pulsing ring in the middle of the screen while waiting for the tap on the arm.
/// The hand the landmarker found, as a skeleton over the camera view while placing.
class _HandPainter extends CustomPainter {
  _HandPainter(this.hand) : super(repaint: hand);
  final ValueNotifier<HandInfo?> hand;
  static const _bones = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), //
    (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17),
  ];

  @override
  void paint(Canvas canvas, Size size) {
    final h = hand.value;
    if (h == null) return;
    Offset at(int i) => Offset(h.lm[2 * i] * size.width, h.lm[2 * i + 1] * size.height);
    final line = Paint()
      ..color = kGreen.withValues(alpha: 0.9)
      ..strokeWidth = 3
      ..strokeCap = StrokeCap.round;
    for (final (a, b) in _bones) {
      canvas.drawLine(at(a), at(b), line);
    }
    final dot = Paint()..color = Colors.white;
    for (var i = 0; i < 21; i++) {
      canvas.drawCircle(at(i), i == 0 ? 7 : 4, dot);
    }
  }

  @override
  bool shouldRepaint(_HandPainter old) => old.hand != hand;
}

class _TapTarget extends StatefulWidget {
  const _TapTarget();

  @override
  State<_TapTarget> createState() => _TapTargetState();
}

class _TapTargetState extends State<_TapTarget> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: const Duration(milliseconds: 1400))
    ..repeat();

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => IgnorePointer(
    child: AnimatedBuilder(
      animation: _c,
      builder: (_, _) => SizedBox(
        width: 120,
        height: 120,
        child: Stack(
          alignment: Alignment.center,
          children: [
            Container(
              width: 40 + 70 * _c.value,
              height: 40 + 70 * _c.value,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                border: Border.all(color: Colors.white.withValues(alpha: 0.8 * (1 - _c.value)), width: 3),
              ),
            ),
            const Icon(Icons.touch_app_rounded, color: Colors.white, size: 40),
          ],
        ),
      ),
    ),
  );
}

/// A ring finished: a short green message at the top.
class _Banner extends StatelessWidget {
  const _Banner({required this.text});
  final String text;

  @override
  Widget build(BuildContext context) => TweenAnimationBuilder<double>(
    tween: Tween(begin: 0, end: 1),
    duration: const Duration(milliseconds: 300),
    builder: (_, v, child) =>
        Opacity(opacity: v, child: Transform.translate(offset: Offset(0, -12 * (1 - v)), child: child)),
    child: Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      decoration: BoxDecoration(color: kGreen, borderRadius: BorderRadius.circular(16)),
      child: Row(
        children: [
          const Icon(Icons.check_circle_rounded, color: Colors.white),
          const SizedBox(width: 10),
          Expanded(
            child: Text(text, style: const TextStyle(color: Colors.white, fontSize: 17, fontWeight: FontWeight.w800)),
          ),
        ],
      ),
    ),
  );
}

/// The aim mark in the middle of the camera while walking: keep it on the hand.
class _Crosshair extends StatelessWidget {
  const _Crosshair();

  @override
  Widget build(BuildContext context) => CustomPaint(size: const Size(44, 44), painter: _CrossPainter());
}

class _CrossPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final p = Paint()
      ..color = Colors.white.withValues(alpha: 0.85)
      ..strokeWidth = 2.5
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;
    final w = size.width, h = size.height, k = w * 0.28;
    for (final (x, y, dx, dy) in [(0.0, 0.0, 1.0, 1.0), (w, 0.0, -1.0, 1.0), (0.0, h, 1.0, -1.0), (w, h, -1.0, -1.0)]) {
      canvas.drawLine(Offset(x, y), Offset(x + dx * k, y), p);
      canvas.drawLine(Offset(x, y), Offset(x, y + dy * k), p);
    }
    canvas.drawCircle(size.center(Offset.zero), 2.5, p..style = PaintingStyle.fill);
  }

  @override
  bool shouldRepaint(_CrossPainter old) => false;
}
