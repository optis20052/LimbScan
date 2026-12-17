import 'dart:math' as math;
import 'dart:ui' show Size;

import 'package:limbscan/capture/ar_math.dart';

import 'trace_file.dart';

/// Made-up recordings of a walk, in the format the app records (lib/trace), to test the replay and the app's whole
/// flow without a phone: a hand raised with its palm toward [palmAz], fingers apart, and a phone that a script moves
/// round it. The tracking and the hand finder's answers are what the phone would give for that scene, exactly (no
/// noise): a check of the logic, not of the sensors.
///
/// The script (seconds): 0-2 facing the palm, swaying a little (tracking starts); 2-5 walk to the thumb side;
/// 5-8 hold there (the start); 8-14 toward the hand and back, twice; 14-36 the walk toward the palm
/// and on round (330 degrees); 36-44 hold still (size shot).
class SyntheticWalk {
  SyntheticWalk({
    this.right = true,
    this.palmAz = 180,
    this.radius = 0.38,
    this.above = 0.08,
    this.walkSpeed = 15,
    this.turn,
    this.startOff = 75,
    this.hold = 8,
    this.finderBlind = true,
  });

  /// The hand finder's 3D shape as the real one gives it: right from the palm round the little finger, but blind
  /// toward the thumb (measured: scan b9ed against its reconstruction, and a left hand live, 10 Nov), see [finderAngle].
  final bool finderBlind;

  /// The angle the real hand finder reads (degrees, + toward the thumb) when the true one is [t].
  static double finderAngle(double t) {
    const pts = [(25.0, 25.0), (30.0, 8.0), (44.0, 8.0), (56.0, 3.0), (61.0, -5.0), (64.0, -26.0), (68.0, -32.0),
      (71.0, -47.0), (75.0, -103.0), (90.0, -110.0), (140.0, -110.0), (160.0, 160.0)];
    if (t <= 25 || t >= 160) return t;
    for (var k = 0; k + 1 < pts.length; k++) {
      final (a, fa) = pts[k];
      final (b, fb) = pts[k + 1];
      if (t <= b) {
        // across the wrap from -110 to 160: the short way
        final d = ((fb - fa + 540) % 360) - 180;
        return fa + d * (t - a) / (b - a);
      }
    }
    return t;
  }

  /// Until when the phone stays at the start before the toward-and-back move (s, from 5).
  final double hold;

  final bool right;
  final double palmAz, radius, above, walkSpeed, startOff;

  /// Extra turn of the hand (degrees about the vertical, + toward the thumb side) at time t (s), e.g. the patient
  /// turning the palm to the phone.
  final double Function(double t)? turn;

  static const up = [0.0, 1.0, 0.0];
  final List<double> wrist = [0.2, 1.6, -0.3];

  // the hand in its own frame (cm): x across toward the thumb, y up along the fingers, z out of the palm
  static const _local = <List<double>>[
    [0, 0, 0], // 0 wrist
    [2.5, 2, 1.5], [4.5, 4, 2.5], [6, 6, 3], [7.2, 7.8, 3.2], // thumb
    [3.5, 9, 0], [4.2, 12, 0], [4.8, 14.5, 0], [5.5, 17, 0], // index
    [1.2, 9.5, 0], [1.3, 13, 0], [1.4, 16.5, 0], [1.5, 19.5, 0], // middle
    [-1, 9, 0], [-1.5, 12, 0], [-2, 15, 0], [-2.5, 18, 0], // ring
    [-3, 8, 0], [-4, 10.5, 0], [-5, 12.5, 0], [-6, 14.5, 0], // little
  ];

  static List<double> _dir(double az) => [math.sin(az * math.pi / 180), 0, math.cos(az * math.pi / 180)];
  static List<double> _cross(List<double> a, List<double> b) =>
      [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  static double _dot(List<double> a, List<double> b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  static List<double> _unit(List<double> a) {
    final l = math.sqrt(_dot(a, a));
    return [a[0] / l, a[1] / l, a[2] / l];
  }

  /// The side the thumb is on, as an azimuth offset from the palm (+90 or -90).
  double get thumbSide {
    final n = _dir(palmAz);
    final a = _cross([-n[0], -n[1], -n[2]], up); // a right hand's thumb, seen facing the palm: on the viewer's right
    final t = right ? a : [-a[0], -a[1], -a[2]];
    final az = (math.atan2(t[0], t[2]) * 180 / math.pi + 360) % 360;
    return (((az - palmAz) % 360) + 540) % 360 - 180;
  }

  /// The 21 landmarks in the world at time t.
  List<List<double>> hand(double t) {
    final az = palmAz + (turn?.call(t) ?? 0) * thumbSide.sign;
    final n = _dir(az);
    final a0 = _cross([-n[0], -n[1], -n[2]], up);
    final a = right ? a0 : [-a0[0], -a0[1], -a0[2]];
    return [
      for (final p in _local)
        [for (var k = 0; k < 3; k++) wrist[k] + (p[0] * a[k] + p[1] * up[k] + p[2] * n[k]) / 100],
    ];
  }

  /// Where the phone is at time t: (azimuth round the hand, distance).
  (double, double) phone(double t) {
    final s = thumbSide.sign;
    final start = palmAz + startOff * s;
    if (t < 2) return (palmAz, radius + 0.03 * math.sin(2 * math.pi * t));
    if (t < 5) return (palmAz + (t - 2) / 3 * startOff * s, radius);
    final h = hold - 8; // everything after the hold, later by this
    if (t < 8 + h) return (start, radius);
    if (t < 14 + h) return (start, radius - 0.17 * math.sin(math.pi * (t - 8 - h) / 3).abs());
    if (t < 36 + h) return (start - s * walkSpeed * (t - 14 - h), radius);
    return (start - s * walkSpeed * 22, radius); // 330 degrees: on to the end, as a user does
  }

  TraceFile build({String name = 'synthetic'}) {
    const t0 = 1700000000000, aspect = 1080 / 2400, fovY = 62.0, near = 0.05, far = 20.0;
    final f = 1 / math.tan(fovY * math.pi / 360);
    final proj = List<double>.filled(16, 0)
      ..[0] = f / aspect
      ..[5] = f
      ..[10] = (far + near) / (near - far)
      ..[11] = -1
      ..[14] = 2 * far * near / (near - far);
    final lines = <Map<String, dynamic>>[
      {'k': 'head', 'w': t0, 'v': 1, 'meta': {'hand': right ? 'right' : 'left', 'pose': 'upright', 'synthetic': name}},
    ];
    for (var ms = 0; ms <= 44000 + 1000 * (hold - 8); ms += 33) {
      final t = ms / 1000;
      final lm3 = hand(t);
      final centre = [for (var k = 0; k < 3; k++) lm3.map((p) => p[k]).reduce((x, y) => x + y) / 21];
      final (az, r) = phone(t);
      final d = _dir(az);
      final pos = [centre[0] + r * d[0], centre[1] + above, centre[2] + r * d[2]];
      final fwd = _unit([centre[0] - pos[0], centre[1] - pos[1], centre[2] - pos[2]]);
      final rt = _unit(_cross(fwd, up));
      final upc = _cross(rt, fwd);
      final view = List<double>.filled(16, 0)
        ..[0] = rt[0]
        ..[4] = rt[1]
        ..[8] = rt[2]
        ..[12] = -_dot(rt, pos)
        ..[1] = upc[0]
        ..[5] = upc[1]
        ..[9] = upc[2]
        ..[13] = -_dot(upc, pos)
        ..[2] = -fwd[0]
        ..[6] = -fwd[1]
        ..[10] = -fwd[2]
        ..[14] = _dot(fwd, pos)
        ..[15] = 1;
      final vp = _mul(proj, view);
      final w = t0 + ms;
      if (ms % 66 < 33) {
        lines.add({
          'k': 'ev',
          'w': w,
          'e': {'type': 'pose', 'tracking': 'tracking', 'reason': null, 'pos': pos, 'fwd': fwd, 'right': rt, 't': 5000000 + ms, 'vp': vp},
        });
      }
      if (ms % 99 < 33) {
        final lm = <double>[];
        for (final p in lm3) {
          final q = project(vp, p, const Size(1, 1));
          if (q == null) break;
          lm.addAll([q.dx, q.dy]);
        }
        if (lm.length == 42) {
          // the true angle the phone sees the hand from, and what the real hand finder would make of it
          final n = _dir(palmAz + (turn?.call(t) ?? 0) * thumbSide.sign);
          final a0 = _cross([-n[0], -n[1], -n[2]], up);
          final across = right ? a0 : [-a0[0], -a0[1], -a0[2]];
          final toCam = _unit([pos[0] - centre[0], 0, pos[2] - centre[2]]);
          final tAng = math.atan2(_dot(across, toCam), _dot(n, toCam)) * 180 / math.pi;
          final fake = finderBlind ? finderAngle(tAng) : tAng;
          // turn the shape about the vertical by the difference, so it reads as seen from the fake angle
          final dr = (tAng - fake) * math.pi / 180 * (right ? 1 : -1) * thumbSide.sign;
          final world = <double>[];
          for (final p in lm3) {
            var v = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
            v = [v[0] * math.cos(dr) + v[2] * math.sin(dr), v[1], -v[0] * math.sin(dr) + v[2] * math.cos(dr)];
            world.addAll([_dot(v, rt), -_dot(v, upc), _dot(v, fwd)]); // camera axes: x right, y down, z away
          }
          lines.add({
            'k': 'ev',
            'w': w,
            'e': {
              'type': 'hand',
              'hands': [
                {'lm': lm, 'world': world, 'score': 0.97},
              ],
              'vp': vp,
            },
          });
        }
      }
    }
    lines.add({'k': 'end', 'w': t0 + 44000 + (1000 * (hold - 8)).round(), 'outcome': 'synthetic', 'scan': null});
    return TraceFile(name, lines);
  }

  static List<double> _mul(List<double> a, List<double> b) {
    final out = List<double>.filled(16, 0);
    for (var c = 0; c < 4; c++) {
      for (var r = 0; r < 4; r++) {
        var s = 0.0;
        for (var k = 0; k < 4; k++) {
          s += a[k * 4 + r] * b[c * 4 + k];
        }
        out[c * 4 + r] = s;
      }
    }
    return out;
  }
}
