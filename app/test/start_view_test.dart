import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/capture/arm_model.dart';

// The live check of a left hand (10 Nov 22:19-22:20, logged readings: azimuth, knuckle span, hand finder angle):
// palm, round to the thumb side (azimuth falling), back, round to the little finger's side (azimuth rising).
void main() {
  const thumbSide = [
    (357.0, -0.64, -11.0), (354.0, -0.65, -13.0), (346.0, -0.65, -10.0), (332.0, -0.61, -11.0), (318.0, -0.57, -16.0),
    (309.0, -0.48, -17.0), (297.0, -0.38, -31.0), (288.0, -0.18, -29.0), (287.0, -0.22, 2.0), (285.0, -0.27, 9.0),
  ];
  const littleSide = [
    (358.0, -0.64, -11.0), (13.0, -0.62, -13.0), (28.0, -0.55, -26.0), (43.0, -0.34, -57.0), (53.0, -0.23, -65.0),
    (64.0, -0.02, -85.0), (72.0, 0.12, -110.0), (77.0, 0.27, -117.0),
  ];
  // a left hand faces the palm with its thumb on the left: going to the user's left, the azimuth fell (the log), so
  // the azimuth falls toward the thumb
  const toThumbAz = -1;

  test('the thumb side reads as the thumb side, 60+ degrees at the end (the hand finder read 2 to 9 there)', () {
    final v = StartView();
    double? last;
    for (final (az, span, f) in thumbSide) {
      last = v.add(span: span, az: az, finderAngle: f, toThumbAz: toThumbAz);
    }
    expect(v.thumbOnRight, isFalse, reason: 'a left hand, facing the palm');
    expect(last, greaterThan(60));
    expect(last, lessThan(90));
  });

  test('the little finger side reads as the little finger side, past its edge at the end', () {
    final v = StartView();
    double? last;
    final out = <double?>[];
    for (final (az, span, f) in littleSide) {
      last = v.add(span: span, az: az, finderAngle: f, toThumbAz: toThumbAz);
      out.add(last);
    }
    expect(out.whereType<double>().every((a) => a <= 5), isTrue, reason: '$out');
    expect(last, lessThan(-90));
  });

  test('nothing before the palm was seen', () {
    final v = StartView();
    expect(v.add(span: -0.2, az: 290, finderAngle: 5, toThumbAz: -1), isNull);
  });
}
