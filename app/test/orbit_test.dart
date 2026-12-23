import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/capture/orbit.dart';

void main() {
  test('symmetric 3x3 eigen-decomposition', () {
    final rnd = math.Random(3);
    for (var k = 0; k < 50; k++) {
      final b = [for (var i = 0; i < 9; i++) rnd.nextDouble() * 2 - 1];
      final m = List<double>.filled(9, 0); // b b^T: symmetric
      for (var r = 0; r < 3; r++) {
        for (var c = 0; c < 3; c++) {
          for (var i = 0; i < 3; i++) {
            m[3 * r + c] += b[3 * r + i] * b[3 * c + i];
          }
        }
      }
      final (vals, vecs) = Orbit.eigSym3(m);
      expect(vals[0] <= vals[1] && vals[1] <= vals[2], isTrue);
      for (var j = 0; j < 3; j++) {
        final v = vecs[j];
        for (var r = 0; r < 3; r++) {
          final mv = m[3 * r] * v[0] + m[3 * r + 1] * v[1] + m[3 * r + 2] * v[2];
          expect(mv, closeTo(vals[j] * v[r], 1e-9));
        }
      }
    }
  });

  // circling an upright limb (axis z) with the camera 10 degrees above it, some hand shake
  List<double> look(double azDeg, double tiltDeg, math.Random rnd) {
    final az = (azDeg + rnd.nextDouble() * 2 - 1) * math.pi / 180;
    final el = (-tiltDeg + rnd.nextDouble() * 2 - 1) * math.pi / 180;
    return [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)];
  }

  test('counts the turn around an upright limb', () {
    final rnd = math.Random(1);
    final o = Orbit();
    for (var az = 0.0; az <= 200; az += 1) {
      o.add(look(az, 10, rnd));
    }
    expect(o.degrees, inInclusiveRange(190, 220));
    expect(o.axis![2].abs(), greaterThan(0.98));
  });

  test('back and forth over the same side counts once', () {
    final rnd = math.Random(2);
    final o = Orbit();
    for (var rep = 0; rep < 3; rep++) {
      for (var az = 0.0; az <= 90; az += 1) {
        o.add(look(rep.isEven ? az : 90 - az, 5, rnd));
      }
    }
    expect(o.degrees, inInclusiveRange(80, 110));
  });

  test('a limb held level (axis along y) works the same', () {
    final rnd = math.Random(4);
    final o = Orbit();
    for (var a = 0.0; a <= 300; a += 1.5) {
      final r = a * math.pi / 180;
      final j = (rnd.nextDouble() * 2 - 1) * 0.02;
      o.add([math.cos(r), j, math.sin(r)]);
    }
    expect(o.degrees, inInclusiveRange(290, 320));
    expect(o.axis![1].abs(), greaterThan(0.98));
  });

  test('nearest angle', () {
    expect(Orbit.nearest([1, 0, 0], [[0, 1, 0], [1, 1, 0]]), closeTo(45, 1e-9));
  });
}
