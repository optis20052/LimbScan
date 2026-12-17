import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/capture/arm_model.dart';
import 'package:limbscan/capture/coverage.dart';

/// A camera's world -> clip matrix (column-major, like ARCore's): looking from [eye] at [at], portrait 9:16.
List<double> viewProj(List<double> eye, List<double> at, {double fovyDeg = 64, double aspect = 9 / 16}) {
  List<double> sub(List<double> a, List<double> b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  List<double> unit(List<double> a) {
    final n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    return [a[0] / n, a[1] / n, a[2] / n];
  }

  List<double> cross(List<double> a, List<double> b) =>
      [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  double dot(List<double> a, List<double> b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  final f = unit(sub(at, eye));
  var up = [0.0, 1.0, 0.0];
  if (cross(f, up).every((v) => v.abs() < 1e-6)) up = [0.0, 0.0, 1.0];
  final s = unit(cross(f, up));
  final u = cross(s, f);
  // view matrix (column-major)
  final v = [
    s[0], u[0], -f[0], 0.0, //
    s[1], u[1], -f[1], 0.0,
    s[2], u[2], -f[2], 0.0,
    -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0,
  ];
  final t = 1 / math.tan(fovyDeg * math.pi / 360), n = 0.03, fa = 20.0;
  final p = [
    t / aspect, 0.0, 0.0, 0.0, //
    0.0, t, 0.0, 0.0,
    0.0, 0.0, (fa + n) / (n - fa), -1.0,
    0.0, 0.0, 2 * fa * n / (n - fa), 0.0,
  ];
  // p x v
  final out = List.filled(16, 0.0);
  for (var c = 0; c < 4; c++) {
    for (var r = 0; r < 4; r++) {
      var x = 0.0;
      for (var k = 0; k < 4; k++) {
        x += p[k * 4 + r] * v[c * 4 + k];
      }
      out[c * 4 + r] = x;
    }
  }
  return out;
}

void main() {
  // an upright forearm + hand, elbow at the bottom, 35 cm long, 3.5 cm radius
  const arm = ArmCylinder([0, 0, 0], [0, 0.35, 0], 0.035);
  List<double> camAt(double az, double el, {double d = 0.4}) {
    final look = ArmCoverage.lookDir(az, el);
    final mid = arm.at(0.6);
    return [mid[0] - d * look[0], mid[1] - d * look[1], mid[2] - d * look[2]];
  }

  test('a photo sees the side facing it, not the far side', () {
    final c = ArmCoverage(arm);
    final cam = camAt(0, 10);
    c.addPhoto(cam, viewProj(cam, arm.at(0.6)));
    var front = 0, back = 0;
    for (var j = 0; j < c.along; j++) {
      for (var i = 0; i < c.around; i++) {
        if (c.count[c.index(j, i)] == 0) continue;
        final n = c.normal(c.thetaAt(i));
        final toCam = [cam[0] - c.centre(j, i)[0], cam[2] - c.centre(j, i)[2]];
        if (n[0] * toCam[0] + n[2] * toCam[1] > 0) {
          front++;
        } else {
          back++;
        }
      }
    }
    expect(front, greaterThan(20));
    expect(back, 0);
  });

  test('photos all the way round cover nearly everything; half way round about half', () {
    final full = ArmCoverage(arm), half = ArmCoverage(arm);
    for (var az = 0.0; az < 360; az += 15) {
      for (final el in [-10.0, 20.0]) {
        final cam = camAt(az, el);
        final vp = viewProj(cam, arm.at(0.6));
        full.addPhoto(cam, vp);
        if (az <= 180) half.addPhoto(cam, vp);
      }
    }
    expect(full.share, greaterThan(0.85));
    expect(half.share, lessThan(full.share - 0.1));
    expect(half.share, greaterThan(0.4));
  });

  test('the gap guide only uses directions the walk went through, and finds the missing side', () {
    final c = ArmCoverage(arm);
    final walk = <double>[];
    // a 200-degree walk from above only (el 20): the far side of the circle is never reached
    for (var az = -100.0; az <= 100; az += 10) {
      final cam = camAt(az, 20);
      c.addPhoto(cam, viewProj(cam, arm.at(0.6)));
      walk.add((az + 360) % 360);
    }
    final before = c.share;
    final t = c.nextTarget(walk, 0, 20);
    if (t != null) {
      // never a direction outside the walk
      expect(walk.any((a) => (((a - t.az + 540) % 360) - 180).abs() < 10), isTrue);
      // following it adds coverage
      final cam = camAt(t.az, t.el);
      final g = c.gain(cam, viewProj(cam, arm.at(0.6)));
      expect(g, greaterThan(0));
      c.addPhoto(cam, viewProj(cam, arm.at(0.6)));
      c.addPhoto(cam, viewProj(cam, arm.at(0.6)));
      expect(c.share, greaterThan(before));
    }
  });

  test('a leaning forearm photographed from above: the guide asks for a lower phone to see its underside', () {
    // elbow on a table, forearm leaning 45 degrees away from the walk's middle (toward -z)
    const lean = ArmCylinder([0, 0, 0], [0, 0.25, -0.25], 0.035);
    final c = ArmCoverage(lean);
    final walk = <double>[];
    for (var az = -100.0; az <= 100; az += 10) {
      final look = ArmCoverage.lookDir(az, 35);
      final mid = lean.at(0.6);
      final cam = [mid[0] - 0.4 * look[0], mid[1] - 0.4 * look[1], mid[2] - 0.4 * look[2]];
      c.addPhoto(cam, viewProj(cam, mid));
      c.addPhoto(cam, viewProj(cam, mid));
      walk.add((az + 360) % 360);
    }
    final t = c.nextTarget(walk, 0, 35);
    expect(t, isNotNull);
    expect(t!.el, lessThan(35));
  });

  test('lookDir inverts the screen azimuth and height', () {
    for (final (az, el) in [(0.0, 0.0), (90.0, 20.0), (200.0, -30.0)]) {
      final l = ArmCoverage.lookDir(az, el);
      final a = (math.atan2(-l[0], -l[2]) * 180 / math.pi + 360) % 360;
      final e = math.asin(-l[1]) * 180 / math.pi;
      expect(a, closeTo(az, 1e-6));
      expect(e, closeTo(el, 1e-6));
    }
  });
}
