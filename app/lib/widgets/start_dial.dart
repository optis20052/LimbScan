import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../theme.dart';

/// Where the phone is round the hand, live, seen from above: the hand in the middle (its palm toward the bottom, the
/// thumb on the side it is on when you face the palm: a right hand's on your right), the start zone (the thumb side,
/// MyFit's start) in green, and a dot for the phone. Move until the dot is in the green; no outline to fit.
/// [phi]: the angle the phone sees the hand from (0 facing the palm, +90 the thumb side, see handViewAngle).
class StartDial extends StatelessWidget {
  const StartDial({super.key, required this.left, required this.phi});
  final bool left;
  final double? phi;

  // the start zone, as the start check takes it (StartView's angle, which reads a few degrees under the true one
  // toward the thumb: 55 here is about 60 true)
  static const lo = 55.0, hi = 115.0;

  @override
  Widget build(BuildContext context) => CustomPaint(painter: _DialPainter(left, phi), size: Size.infinite);
}

class _DialPainter extends CustomPainter {
  _DialPainter(this.left, this.phi);
  final bool left;
  final double? phi;

  static const green = C.good, amber = C.primary, skin = C.limb;

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.center(Offset.zero);
    final r = size.shortestSide / 2 - 9;
    final t = left ? -1.0 : 1.0; // the thumb's side on the dial
    Offset at(double deg, double rad) {
      final a = deg * math.pi / 180;
      return c + Offset(t * math.sin(a) * rad, math.cos(a) * rad);
    }

    canvas.drawCircle(c, r + 8, Paint()..color = C.deep.withValues(alpha: 0.78));
    canvas.drawCircle(
        c,
        r,
        Paint()
          ..color = Colors.white30
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2);
    // the start zone
    final zone = Path()..moveTo(at(StartDial.lo, r).dx, at(StartDial.lo, r).dy);
    for (var d = StartDial.lo; d <= StartDial.hi; d += 3) {
      zone.lineTo(at(d, r).dx, at(d, r).dy);
    }
    canvas.drawPath(
        zone,
        Paint()
          ..color = green.withValues(alpha: 0.85)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 9
          ..strokeCap = StrokeCap.round);
    // the hand from above: across the knuckles, the palm toward the bottom, the thumb at its end, a little to the palm
    final bar = RRect.fromRectAndRadius(Rect.fromCenter(center: c, width: r * 0.7, height: r * 0.24), Radius.circular(r * 0.12));
    canvas.drawRRect(bar, Paint()..color = skin);
    canvas.drawCircle(c + Offset(t * r * 0.36, r * 0.2), r * 0.12, Paint()..color = skin); // the thumb
    _text(canvas, 'palm', c + Offset(0, r * 0.42), 11, Colors.white);
    // the phone
    final f = phi;
    if (f != null) {
      final ok = f >= StartDial.lo && f <= StartDial.hi;
      final p = at(f, r);
      canvas.drawCircle(p, 9, Paint()..color = Colors.black54);
      canvas.drawCircle(p, 7, Paint()..color = ok ? green : amber);
      canvas.drawCircle(
          p,
          7,
          Paint()
            ..color = Colors.white
            ..style = PaintingStyle.stroke
            ..strokeWidth = 2);
    }
    _text(canvas, 'you: dot', c + Offset(0, -r * 0.5), 11, Colors.white);
  }

  void _text(Canvas canvas, String s, Offset centre, double size, Color colour, {bool bold = false}) {
    final tp = TextPainter(
      text: TextSpan(
          text: s,
          style: TextStyle(fontFamily: kText, color: colour, fontSize: size, fontWeight: bold ? FontWeight.w800 : FontWeight.w500)),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, centre - Offset(tp.width / 2, tp.height / 2));
  }

  @override
  bool shouldRepaint(_DialPainter o) => o.left != left || o.phi != phi;
}
