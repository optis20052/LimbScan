import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/capture/arm_model.dart';

// Holes between photos on the walk: shown, asked to be filled, never a trap.
void main() {
  var t = 0;
  ScanArc walk() {
    t = 0;
    return ScanArc()
      ..origin = 0
      ..walkDir = 1;
  }

  void go(ScanArc a, double p, {bool photo = true}) {
    t += 400;
    a.track(p, t);
    if (photo) a.add(10, [p / 100, 0, 0], [0, 0, -1]);
  }

  test('photos every 5 degrees: no hole, done', () {
    final a = walk();
    for (var p = 0.0; p <= 300; p += 5) {
      go(a, p);
    }
    expect(a.gap, isNull);
    expect(a.complete, isTrue);
  });

  test('a 20-degree hole is found once passed, asked back to, and filled', () {
    final a = walk();
    for (var p = 0.0; p <= 25; p += 5) {
      go(a, p);
    }
    for (var p = 30.0; p < 45; p += 5) {
      go(a, p, photo: false); // refused as blurred
    }
    for (var p = 45.0; p <= 300; p += 5) {
      go(a, p);
    }
    expect(a.gap, (25.0, 45.0));
    expect(a.complete, isFalse, reason: 'not done with a hole left');
    expect(a.gapWay, -1, reason: 'the hole is behind');
    // back into it (steps under 45 degrees: the walk follows them)
    for (var p = 290.0; p >= 40; p -= 10) {
      go(a, p, photo: false);
    }
    go(a, 35, photo: false);
    expect(a.gapWay, isNull, reason: 'in the hole');
    expect(a.wants(10), isTrue, reason: 'a photo is wanted here');
    go(a, 35);
    expect(a.gap, isNull);
    expect(a.complete, isTrue);
  });

  test('a hole that cannot be filled is let go after a while', () {
    final a = walk();
    for (var p = 0.0; p <= 20; p += 5) {
      go(a, p);
    }
    for (var p = 40.0; p <= 300; p += 5) {
      go(a, p);
    }
    for (var p = 290.0; p >= 40; p -= 10) {
      go(a, p, photo: false);
    }
    // in the hole, no photo comes (the hand off screen): 9 s
    for (var k = 0; k < 23; k++) {
      go(a, 30, photo: false);
    }
    expect(a.gap, isNull);
    expect(a.complete, isTrue);
  });
}
