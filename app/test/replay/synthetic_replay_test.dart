import 'package:flutter_test/flutter_test.dart';

import 'replayer.dart';
import 'synthetic.dart';

// The whole scan screen on made-up walks (see synthetic.dart): from finding the hand to sending the scan.
void main() {
  for (final right in [true, false]) {
    testWidgets('a still ${right ? 'right' : 'left'} hand: start on the thumb side, one way round, finished',
        (tester) async {
      final r = await replay(tester, SyntheticWalk(right: right).build(name: 'still_${right ? 'right' : 'left'}'));
      // ignore: avoid_print
      print('${r.summary()}\n${r.timeline(kinds: const {'stage', 'hint', 'say', 'plan'})}');
      final plan = r.of('plan').single.data;
      expect(plan['walkDir'], isNotNull, reason: 'the walk has a way from the start');
      final way = right ? 'left' : 'right';
      expect(r.of('say').any((m) => (m.data['text'] as String).contains('walk slowly to the $way')), isTrue,
          reason: 'a ${right ? 'right' : 'left'} hand is walked to the $way from its thumb side');
      expect(r.saidHint('Hand turned'), isFalse);
      expect(r.saidHint('First: walk'), isFalse, reason: 'the first dot is where the phone stands');
      expect(r.photos, greaterThanOrEqualTo(48));
      expect(r.finished, isTrue);
    });
  }

  testWidgets('the patient turns the palm to the phone during the toward-and-back move, then back', (tester) async {
    double turn(double t) => t < 9 ? 0 : (t < 10 ? -80 * (t - 9) : (t < 13 ? -80 : (t < 14 ? -80 * (14 - t) : 0)));
    final r = await replay(tester, SyntheticWalk(turn: turn).build(name: 'turned_back'));
    // ignore: avoid_print
    print('${r.summary()}\n${r.timeline(kinds: const {'stage', 'hint', 'plan'})}');
    expect(r.saidHint('Hand turned'), isTrue);
    expect(r.saidHint('First: walk'), isFalse, reason: 'the start stays where the phone stood');
    expect(r.finished, isTrue);
  });

  testWidgets('the patient follows the phone with the palm, is told, and stops: then the start on the thumb side',
      (tester) async {
    // while the phone goes from the palm to the thumb side (2-5 s) the hand turns with it; told, it turns back (8-9 s)
    late SyntheticWalk w;
    double turn(double t) {
      final (az, _) = w.phone(t);
      final follow = (((az - w.palmAz) % 360) + 540) % 360 - 180;
      final f = follow * w.thumbSide.sign;
      return t < 8 ? f : (t < 9 ? f * (9 - t) : 0);
    }

    w = SyntheticWalk(turn: turn, hold: 12);
    final r = await replay(tester, w.build(name: 'follows'));
    // ignore: avoid_print
    print('${r.summary()}\n${r.timeline(kinds: const {'stage', 'hint', 'plan'})}');
    expect(r.of('plan').single.data['here'], isFalse, reason: 'started on the thumb side, not on the fallback');
    expect(r.saidHint('First: walk'), isFalse);
    expect(r.finished, isTrue);
  });
}
