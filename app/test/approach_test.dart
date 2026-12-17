import 'dart:math' as math;
import 'dart:ui' show Size;

import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/capture/ar_math.dart';
import 'package:limbscan/capture/arm_model.dart';

import 'replay/synthetic.dart';

// The hand's distance from the toward-and-back move, on exact sightings of a raised hand (replay/synthetic.dart),
// from facing the palm and from the thumb side (the start), the phone tilted down at it.
List<double> _cross(List<double> a, List<double> b) =>
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
double _dot(List<double> a, List<double> b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
List<double> _unit(List<double> a) {
  final l = math.sqrt(_dot(a, a));
  return [a[0] / l, a[1] / l, a[2] / l];
}

List<double> _mul(List<double> a, List<double> b) {
  final o = List<double>.filled(16, 0);
  for (var c = 0; c < 4; c++) {
    for (var r = 0; r < 4; r++) {
      var s = 0.0;
      for (var k = 0; k < 4; k++) {
        s += a[k * 4 + r] * b[c * 4 + k];
      }
      o[c * 4 + r] = s;
    }
  }
  return o;
}

void main() {
  for (final off in [0.0, 75.0]) {
    test('from ${off == 0 ? 'facing the palm' : 'the thumb side'}: by the rays within 2 mm, placed within 3 mm', () {
      final w = SyntheticWalk();
      final lm3 = w.hand(0);
      final c = [for (var k = 0; k < 3; k++) lm3.map((p) => p[k]).reduce((x, y) => x + y) / 21];
      final az = (w.palmAz + off * w.thumbSide.sign) * math.pi / 180;
      final p0 = [c[0] + 0.38 * math.sin(az), c[1] + 0.08, c[2] + 0.38 * math.cos(az)];
      final fwd = _unit([c[0] - p0[0], c[1] - p0[1], c[2] - p0[2]]);
      final rt = _unit(_cross(fwd, [0, 1, 0])), upc = _cross(rt, fwd);
      const aspect = 1080 / 2400, near = 0.05, far = 20.0;
      final f = 1 / math.tan(62 * math.pi / 360);
      final proj = List<double>.filled(16, 0)
        ..[0] = f / aspect
        ..[5] = f
        ..[10] = (far + near) / (near - far)
        ..[11] = -1
        ..[14] = 2 * far * near / (near - far);
      final views = <List<(List<double>, List<double>)>>[];
      final samples = <(double, double)>[];
      late List<double> lm, world, vp;
      late double truth;
      // toward the hand 17 cm and back to 5 cm short of the start
      for (final m in [for (var k = 0; k <= 17; k++) k / 100, for (var k = 16; k >= 5; k--) k / 100]) {
        final pos = [p0[0] + m * fwd[0], p0[1] + m * fwd[1], p0[2] + m * fwd[2]];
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
        vp = _mul(proj, view);
        lm = [
          for (final p in lm3) ...[project(vp, p, const Size(1, 1))!.dx, project(vp, p, const Size(1, 1))!.dy],
        ];
        world = [
          for (final p in lm3) ...[
            _dot([p[0] - c[0], p[1] - c[1], p[2] - c[2]], rt),
            -_dot([p[0] - c[0], p[1] - c[1], p[2] - c[2]], upc),
            _dot([p[0] - c[0], p[1] - c[1], p[2] - c[2]], fwd),
          ],
        ];
        views.add(handRays(lm, vp)!);
        samples.add((m, handAngle(lm, vp)!));
        truth = _dot([c[0] - pos[0], c[1] - pos[1], c[2] - pos[2]], fwd); // the centre's depth
      }
      final cam = cameraCentre(vp)!;
      final byRays = distanceByRays(views, lm, world, vp)!;
      expect(byRays, closeTo(truth, 0.002));
      // and placed there, the hand's centre lands on the real one
      final pts = handPoints(lm, world, vp, cam, byRays)!;
      final got = [for (var k = 0; k < 3; k++) pts.map((p) => p[k]).reduce((x, y) => x + y) / 21];
      expect(math.sqrt(_dot([got[0] - c[0], got[1] - c[1], got[2] - c[2]], [got[0] - c[0], got[1] - c[1], got[2] - c[2]])),
          lessThan(0.003));
      // the fallback, the hand's growth on screen: about 6 % off on exact data (why the rays come first)
      final bySize = distanceFromApproach(samples)! - 0.05;
      expect(bySize, closeTo(truth, 0.08 * truth));
    });
  }
}
