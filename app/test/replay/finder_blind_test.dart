import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/capture/arm_model.dart';

import 'synthetic.dart';

// The synthetic hand finder is as blind toward the thumb as the real one (else the walks prove nothing).
void main() {
  for (final right in [true, false]) {
    test('${right ? 'right' : 'left'} hand: the synthetic finder reads the measured angles', () {
      final w = SyntheticWalk(right: right);
      final t = w.build();
      // at the start (5-8 s) the phone is 75 degrees toward the thumb: the real finder reads about -103 there
      final readings = <double>[];
      for (final l in t.of('ev')) {
        final e = l['e'] as Map;
        final ms = (l['w'] as int) - t.t0;
        if (e['type'] != 'hand' || ms < 5500 || ms > 7500) continue;
        final world = [for (final v in ((e['hands'] as List).first as Map)['world'] as List) (v as num).toDouble()];
        readings.add(handViewAngle(world)!);
      }
      final want = SyntheticWalk.finderAngle(75);
      for (final r in readings) {
        expect(((r - want + 540) % 360 - 180).abs(), lessThan(8), reason: 'read $r, want $want');
      }
      expect(readings, isNotEmpty);
      expect(math.max(1, 0), 1);
    });
  }
}
