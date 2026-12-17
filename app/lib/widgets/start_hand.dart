import 'dart:math' as math;

import 'package:flutter/material.dart';

/// The hand as it should look on screen at the start of the walk: palm toward you, fingers spread, the thumb nearest
/// the phone (the hand turned a little, thumb side forward). Drawn for the [left] or right hand, the palm seen from
/// the front: a right hand's thumb is on the viewer's right. [turn] 0 is the palm straight on, 1 the start view.
class StartHand extends StatelessWidget {
  const StartHand({super.key, required this.left, required this.colour, this.turn = 1, this.fill = 0.12, this.dashed = false});
  final bool left;
  final Color colour;
  final double turn, fill;
  final bool dashed;

  @override
  Widget build(BuildContext context) =>
      CustomPaint(painter: _StartHandPainter(left, colour, turn, fill, dashed), size: Size.infinite);
}

class _StartHandPainter extends CustomPainter {
  _StartHandPainter(this.left, this.colour, this.turn, this.fill, this.dashed);
  final bool left;
  final Color colour;
  final double turn, fill;
  final bool dashed;

  /// A finger: a capsule from [base] [len] long, [deg] from straight up (positive leans right), [w] wide.
  static Path _finger(Offset base, double deg, double len, double w) {
    final a = deg * math.pi / 180;
    final r = Rect.fromLTWH(-w / 2, -len, w, len + w / 2);
    final m = Matrix4.identity()
      ..translateByDouble(base.dx, base.dy, 0, 1)
      ..rotateZ(a);
    return (Path()..addRRect(RRect.fromRectAndRadius(r, Radius.circular(w / 2)))).transform(m.storage);
  }

  /// The right hand's palm straight on, fingers up, in a 100 x 150 box (the thumb on the right).
  List<Path> _palmOn() => [
        Path()
          ..addRRect(RRect.fromRectAndCorners(const Rect.fromLTRB(24, 62, 78, 118),
              topLeft: const Radius.circular(10), topRight: const Radius.circular(10),
              bottomLeft: const Radius.circular(18), bottomRight: const Radius.circular(16)))
          ..addRect(const Rect.fromLTRB(33, 112, 69, 150)), // wrist and forearm
        _finger(const Offset(30, 70), -16, 30, 10.5), // little
        _finger(const Offset(42, 66), -6, 41, 11.5), // ring
        _finger(const Offset(54, 65), 3, 45, 12), // middle
        _finger(const Offset(67, 68), 13, 40, 11.5), // index
        _finger(const Offset(74, 100), 52, 34, 13), // thumb
      ];

  /// The right hand from the start of the walk: turned so its thumb side faces you (the MyFit start picture). The
  /// palm is a narrow strip, the fingers stand one behind the other (the little finger farthest, thinnest), the
  /// thumb big in front. Back to front, so the outlines of the nearer parts cross the farther ones.
  List<Path> _thumbSide() => [
        Path()
          ..addRRect(RRect.fromRectAndCorners(const Rect.fromLTRB(36, 64, 68, 120),
              topLeft: const Radius.circular(8), topRight: const Radius.circular(12),
              bottomLeft: const Radius.circular(10), bottomRight: const Radius.circular(18)))
          ..addRect(const Rect.fromLTRB(39, 114, 65, 150)), // wrist and forearm, seen from the side
        _finger(const Offset(40, 72), -13, 27, 7), // little, farthest
        _finger(const Offset(45, 68), -6, 37, 8.5), // ring
        _finger(const Offset(52, 66), 1, 43, 10), // middle
        _finger(const Offset(60, 68), 8, 40, 12), // index, nearest of the fingers
        _finger(const Offset(64, 104), 58, 36, 16), // thumb, in front and big
      ];

  @override
  void paint(Canvas canvas, Size size) {
    final s = math.min(size.width / 120, size.height / 150);
    canvas.save();
    canvas.translate(size.width / 2, size.height / 2);
    canvas.scale(s);
    canvas.scale(left ? -1 : 1, 1); // the left hand is the mirror image
    canvas.translate(-50, -75);
    final parts = turn >= 0.5 ? _thumbSide() : _palmOn();
    var outline = parts.first;
    for (final f in parts.skip(1)) {
      outline = Path.combine(PathOperation.union, outline, f);
    }
    canvas.drawPath(outline, Paint()..color = colour.withValues(alpha: fill));
    final line = Paint()
      ..color = colour
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3 / s
      ..strokeJoin = StrokeJoin.round;
    // the edges inside the hand (one finger in front of another), thinner
    if (turn >= 0.5) {
      final inner = Paint()
        ..color = colour.withValues(alpha: 0.7)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.8 / s;
      for (var k = 2; k < parts.length; k++) {
        // the part of this finger's edge that lies over the parts behind it
        var behind = parts.first;
        for (final b in parts.sublist(1, k)) {
          behind = Path.combine(PathOperation.union, behind, b);
        }
        // a finger's edge only over the fingers behind it (its rounded base inside the palm is hidden); the thumb's
        // edge also over the palm, which it lies in front of
        if (k < parts.length - 1) behind = Path.combine(PathOperation.difference, behind, parts.first);
        canvas.save();
        canvas.clipPath(behind);
        canvas.drawPath(parts[k], inner);
        canvas.restore();
      }
    }
    if (!dashed) {
      canvas.drawPath(outline, line);
    } else {
      for (final m in outline.computeMetrics()) {
        for (var d = 0.0; d < m.length; d += 9) {
          canvas.drawPath(m.extractPath(d, math.min(d + 5.5, m.length)), line);
        }
      }
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(_StartHandPainter o) =>
      o.left != left || o.colour != colour || o.turn != turn || o.fill != fill || o.dashed != dashed;
}
