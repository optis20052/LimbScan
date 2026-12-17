import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/capture/arm_model.dart';

// The left/right words, the ring's direction and the start, from the geometry of a raised hand (AR world: y up,
// right-handed; a camera looking along f has its right along f x up).
List<double> cross(List<double> a, List<double> b) =>
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
double azOf(List<double> v) => (math.atan2(v[0], v[2]) * 180 / math.pi + 360) % 360;
List<double> dirAt(double az) => [math.sin(az * math.pi / 180), 0, math.cos(az * math.pi / 180)];

void main() {
  const up = [0.0, 1.0, 0.0];
  final mid = [0.3, 1.8, -0.2];

  for (final palm in [0.0, 77.0, 180.0, 300.0]) {
    for (final right in [true, false]) {
      test('${right ? 'right' : 'left'} hand, palm toward $palm deg', () {
        // the one in front, facing the palm: a right hand's thumb is on their right
        final fFront = [for (final x in dirAt(palm)) -x];
        final viewerRight = cross(fFront, up);
        final thumb = azOf(right ? viewerRight : [for (final x in viewerRight) -x]);
        expect(ScanArc.diff(thumb, palm).abs(), closeTo(90, 1e-6));
        // the phone on the thumb side, a little toward the palm (the start view)
        final s = ScanArc.diff(thumb, palm) > 0 ? 1 : -1;
        final phoneAz = (palm + 75 * s + 360) % 360;
        final pos = [for (var k = 0; k < 3; k++) mid[k] + 0.35 * dirAt(phoneAz)[k]];
        final f = [for (var k = 0; k < 3; k++) mid[k] - pos[k]];
        final r = cross(f, up);
        final walkSign = ScanRings.rightSign(mid, pos, r);
        final plan = walkStart(palm, thumb, phoneAz)!;
        expect(ScanArc.diff(plan.origin, phoneAz).abs(), lessThan(1e-6), reason: 'the first dot is where the phone is');
        // from a right hand's thumb side the palm is to the user's left (and the ring runs right to left)
        expect(walkWord(plan.walkDir, walkSign), right ? 'left' : 'right');
        expect(ringMirror(plan.walkDir, walkSign), right);
        // walking that way really goes toward the palm
        final step = walkWord(plan.walkDir, walkSign) == 'right' ? 0.05 : -0.05;
        final pos2 = [for (var k = 0; k < 3; k++) pos[k] + step * r[k] / math.sqrt(r[0] * r[0] + r[2] * r[2])];
        final az2 = azOf([pos2[0] - mid[0], 0, pos2[2] - mid[2]]);
        expect(ScanArc.diff(az2, palm).abs(), lessThan(ScanArc.diff(phoneAz, palm).abs()));
        // the last dot: 300 degrees on, still 30+ degrees short of facing the back straight on from the thumb side
        final end = plan.origin + plan.walkDir * ScanArc.target;
        expect(ScanArc.diff(end, palm).abs(), greaterThan(100));
      });
    }
  }

  test('start kept 50-90 degrees from the palm', () {
    expect(walkStart(0, 90, 30)!.origin, closeTo(50, 1e-9));
    expect(walkStart(0, 90, 120)!.origin, closeTo(90, 1e-9));
    expect(walkStart(0, 90, 70)!.origin, closeTo(70, 1e-9));
    expect(walkStart(0, 90, null)!.origin, closeTo(80, 1e-9));
    expect(walkStart(10, 30, 70), isNull); // the sides unclear
  });

  test('a walk restarted after the hand turned counts from the new start', () {
    final a = ScanArc()
      ..origin = 260
      ..walkDir = -1
      ..startFirst = true;
    a.track(180, 0); // the hand turned: the phone, unmoved, now faces its palm
    expect(a.position, closeTo(80, 1e-9));
    a.restartAt(180 + 80, -1);
    expect(a.position, closeTo(80, 1e-9));
    a.restartAt(185, -1);
    expect(a.position, closeTo(5, 1e-9));
    expect(ScanArc.dotAt(a.position), 0);
  });
}
