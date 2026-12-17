import 'package:flutter/material.dart';

import 'start_outline_data.dart';

/// The hand to copy at the start of the walk, drawn on the camera view as thin line art (like a sketch over the
/// picture): a real scanned hand seen from the start (thumb nearest you, palm partly visible), its forearm running
/// off the bottom. Right hand as traced, mirrored for the [left] one. White while looking, [colour] says the state.
class StartOutline extends StatelessWidget {
  const StartOutline({super.key, required this.left, required this.colour});
  final bool left;
  final Color colour;

  @override
  Widget build(BuildContext context) => CustomPaint(painter: _OutlinePainter(left, colour), size: Size.infinite);
}

class _OutlinePainter extends CustomPainter {
  _OutlinePainter(this.left, this.colour);
  final bool left;
  final Color colour;

  @override
  void paint(Canvas canvas, Size size) {
    // the drawing's height: most of the view; centred across, from a little below the top
    // as tall as fits, but never wider than the view (the palm view is wide: the thumb must stay on screen)
    // about a hand's size on screen at 35-40 cm (a guide to hold it like this, not a template to fill exactly)
    final h = (size.height * 0.74).clamp(0.0, size.width * 0.9 / startOutlineAspect).toDouble(), w = h * startOutlineAspect;
    final x0 = (size.width - w) / 2, y0 = size.height * 0.12;
    Offset at(double x, double y) => Offset(x0 + (left ? startOutlineAspect - x : x) * h, y0 + y * h);
    final shadow = Paint()
      ..color = Colors.black.withValues(alpha: 0.35)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 5.5
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 2);
    final line = Paint()
      ..color = colour
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.6
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;
    for (final l in startOutlineLines) {
      final pts = [for (var k = 0; k + 1 < l.length; k += 2) at(l[k], l[k + 1])];
      if (pts.length < 2) continue;
      // smooth: through the midpoints, the points as controls
      final p = Path()..moveTo(pts.first.dx, pts.first.dy);
      for (var k = 1; k < pts.length - 1; k++) {
        final m = (pts[k] + pts[k + 1]) / 2;
        p.quadraticBezierTo(pts[k].dx, pts[k].dy, m.dx, m.dy);
      }
      p.lineTo(pts.last.dx, pts.last.dy);
      canvas.drawPath(p, shadow);
      canvas.drawPath(p, line);
    }
  }

  @override
  bool shouldRepaint(_OutlinePainter o) => o.left != left || o.colour != colour;
}
