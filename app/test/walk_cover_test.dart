import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/capture/arm_model.dart';
import 'package:limbscan/capture/coverage.dart';

import 'coverage_test.dart' show viewProj;

void main() {
  // an upright forearm + hand; the palm faces azimuth 0, the thumb side +90 (the head side)
  const arm = ArmCylinder([0, 0, 0], [0, 0.35, 0], 0.035);
  double walk(double from, double to) {
    final c = ArmCoverage(arm);
    final step = from < to ? 2.5 : -2.5;
    for (var az = from; (to - az) * step.sign >= 0; az += step) {
      final look = ArmCoverage.lookDir(az, 20);
      final mid = arm.at(0.6);
      final cam = [mid[0] - 0.38 * look[0], mid[1] - 0.38 * look[1], mid[2] - 0.38 * look[2]];
      c.addPhoto(cam, viewProj(cam, mid));
    }
    return c.share;
  }

  test('the walk covers most of the arm; three quarters round would cover it all', () {
    expect(walk(75, 75 - ScanArc.target), greaterThan(0.75)); // the side left is the back of the hand
    expect(walk(60, 60 - 280.0), greaterThan(0.97));
  });
}
