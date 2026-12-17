import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:limb_capture/limb_capture.dart';

import '../capture/ar_math.dart';
import '../capture/coverage.dart';
import '../theme.dart';

/// The arm "painted" on the live camera: the parts no photo has covered yet shown as an amber skin over the arm,
/// fading away as photos cover them (like the 3D scanner apps). Only the side facing the phone is drawn.
class CoveragePaint extends StatelessWidget {
  const CoveragePaint({super.key, required this.coverage, required this.pose, this.strong = false, this.pulse});

  final ArmCoverage coverage;
  final ValueNotifier<ArPose?> pose;
  final bool strong; // filling the gaps: the missing parts stand out more
  final Animation<double>? pulse;

  @override
  Widget build(BuildContext context) => CustomPaint(
        painter: _CoveragePainter(coverage, pose, strong, pulse),
        size: Size.infinite,
      );
}

class _CoveragePainter extends CustomPainter {
  _CoveragePainter(this.c, this.pose, this.strong, this.pulse)
      : super(repaint: pulse == null ? pose : Listenable.merge([pose, pulse]));

  final ArmCoverage c;
  final ValueNotifier<ArPose?> pose;
  final bool strong;
  final Animation<double>? pulse;

  @override
  void paint(Canvas canvas, Size size) {
    final p = pose.value;
    final vp = p?.vp;
    if (p == null || vp == null || !p.isTracking) return;
    final cam = p.pos;
    final glow = strong ? 0.75 + 0.25 * (pulse?.value ?? 0) : 1.0;
    final fill = Paint()..style = PaintingStyle.fill;
    final edge = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.0
      ..color = Colors.white.withValues(alpha: strong ? 0.35 : 0.2);
    for (var j = 0; j < c.along; j++) {
      if (!c.counts(j)) continue;
      final t0 = j / c.along, t1 = (j + 1) / c.along;
      for (var i = 0; i < c.around; i++) {
        if (c.covered(j, i)) continue;
        final th = c.thetaAt(i);
        // only the side facing the phone (the far side would show through the arm)
        final mid = c.point((t0 + t1) / 2, th);
        final n = c.normal(th);
        final to = [cam[0] - mid[0], cam[1] - mid[1], cam[2] - mid[2]];
        final d = math.sqrt(to[0] * to[0] + to[1] * to[1] + to[2] * to[2]);
        final facing = (n[0] * to[0] + n[1] * to[1] + n[2] * to[2]) / d;
        if (facing < 0.1) continue;
        final th0 = th - math.pi / c.around, th1 = th + math.pi / c.around;
        final q = [
          project(vp, c.point(t0, th0, 1.03), size),
          project(vp, c.point(t1, th0, 1.03), size),
          project(vp, c.point(t1, th1, 1.03), size),
          project(vp, c.point(t0, th1, 1.03), size),
        ];
        if (q.any((o) => o == null)) continue;
        // how much is still missing there: a patch half-way covered is paler
        final k = c.index(j, i);
        final missing = (1 - (c.score[k] / ArmCoverage.enough).clamp(0.0, 1.0)) * (c.count[k] >= 2 ? 0.6 : 1.0);
        final a = (strong ? 0.45 : 0.28) * missing * glow * (0.4 + 0.6 * facing);
        if (a < 0.03) continue;
        final path = Path()..addPolygon(q.cast<Offset>(), true);
        fill.color = C.amber.withValues(alpha: a);
        canvas.drawPath(path, fill);
        if (strong) canvas.drawPath(path, edge);
      }
    }
  }

  @override
  bool shouldRepaint(covariant _CoveragePainter o) => true;
}
