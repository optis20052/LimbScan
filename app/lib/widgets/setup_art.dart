import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../capture/arm_model.dart' show ScanArc;
import 'start_outline_data.dart';
import '../theme.dart';

/// The setup pictures for the scanned hand ([left] or right): how the patient holds the arm (seen from the front)
/// and where the phone walks (seen from above), with the start point. Drawn for the left hand and mirrored for the
/// right one (the words are not mirrored).
class ArmPoseArt extends StatelessWidget {
  const ArmPoseArt({super.key, required this.left, this.height = 210});
  final bool left;
  final double height;

  @override
  Widget build(BuildContext context) =>
      SizedBox(height: height, child: CustomPaint(painter: _PosePainter(left), size: Size.infinite));
}

class WalkPathArt extends StatefulWidget {
  const WalkPathArt({super.key, required this.left, this.height = 230});
  final bool left;
  final double height;

  @override
  State<WalkPathArt> createState() => _WalkPathArtState();
}

class _WalkPathArtState extends State<WalkPathArt> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: const Duration(seconds: 9))..repeat();

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => SizedBox(
        height: widget.height,
        child: AnimatedBuilder(
          animation: _c,
          builder: (_, _) => CustomPaint(painter: _WalkPainter(widget.left, _c.value), size: Size.infinite),
        ),
      );
}

/// Shared: a [w] x [h] design canvas, scaled to fit and centred; x mirrored for the right hand.
abstract class _Art extends CustomPainter {
  _Art(this.left, this.w, this.h);
  final bool left;
  final double w, h;
  late Canvas c;

  double x(double v) => left ? v : w - v;

  /// The design x of a point already on the canvas (the inverse of [x]).
  double ux(double canvasX) => left ? canvasX : w - canvasX;
  Offset o(double a, double b) => Offset(x(a), b);

  void begin(Canvas canvas, Size size) {
    c = canvas;
    final s = math.min(size.width / w, size.height / h);
    canvas.translate((size.width - w * s) / 2, (size.height - h * s) / 2);
    canvas.scale(s);
  }

  /// Text at design point (a, b): [align] -1 ends there, 0 centred, 1 starts there (in the left-hand drawing; the
  /// right-hand one swaps start and end so the words stay beside what they name).
  void label(String t, double a, double b, {double size = 10.5, Color colour = C.muted, int align = 1, bool bold = false}) {
    final tp = TextPainter(
      text: TextSpan(text: t, style: TextStyle(fontFamily: 'Roboto', color: colour, fontSize: size, fontWeight: bold ? FontWeight.w700 : FontWeight.w400, height: 1.2)),
      textDirection: TextDirection.ltr,
      textAlign: TextAlign.center,
    )..layout(maxWidth: 150);
    final al = left ? align : -align;
    final dx = al == 0 ? -tp.width / 2 : (al > 0 ? 0.0 : -tp.width);
    tp.paint(c, Offset(x(a) + dx, b - tp.height / 2));
  }

  Paint fill(Color col) => Paint()..color = col;
  Paint stroke(Color col, double w) => Paint()
    ..color = col
    ..style = PaintingStyle.stroke
    ..strokeWidth = w
    ..strokeCap = StrokeCap.round;

  @override
  bool shouldRepaint(covariant CustomPainter old) => true;
}

/// Seen from the front (the patient faces you, standing or sitting): the scanned hand raised above the head, palm
/// toward you, fingers spread (the hand is the camera's outline, traced from a scanned hand); the phone goes all the
/// way round it at hand height, above the head (like MyFit's capture).
class _PosePainter extends _Art {
  _PosePainter(bool left) : super(left, 360, 210);

  @override
  void paint(Canvas canvas, Size size) {
    begin(canvas, size);
    const shirt = Color(0xFF4A5A72), hair = Color(0xFF3A2C24);
    // the patient
    c.drawRRect(RRect.fromRectAndRadius(Rect.fromPoints(o(108, 140), o(196, 214)), const Radius.circular(24)), fill(shirt));
    c.drawCircle(o(152, 116), 21, fill(C.skin));
    c.drawArc(Rect.fromCircle(center: o(152, 112), radius: 22), math.pi, math.pi, true, fill(hair));
    // the other arm down, the scanned one up: upper arm out and up to the elbow, forearm up
    c.drawLine(o(114, 152), o(102, 206), stroke(shirt, 13));
    c.drawLine(o(188, 150), o(222, 104), stroke(shirt, 14));
    // the ring the phone walks round, behind the hand (its far half)
    final ring = Rect.fromCenter(center: o(232, 58), width: 150, height: 30);
    final dash = stroke(C.teal, 2.2);
    for (var a = 180.0; a < 360; a += 12) {
      c.drawArc(ring, a * math.pi / 180, 6 * math.pi / 180, false, dash..style = PaintingStyle.stroke);
    }
    // the forearm and hand, palm toward you: the traced outline
    _hand(c, bottom: 112, top: 2, centreX: 232);
    // the near half of the ring, in front of the hand, and the phone on it
    for (var a = 0.0; a < 180; a += 12) {
      c.drawArc(ring, a * math.pi / 180, 6 * math.pi / 180, false, dash..style = PaintingStyle.stroke);
    }
    c.drawRRect(RRect.fromRectAndRadius(Rect.fromCenter(center: o(232, 74), width: 10, height: 16), const Radius.circular(2.5)),
        fill(Colors.white));
    // words
    label('hand up, above the head,\npalm toward you,\nfingers apart if possible', 72, 26, colour: C.text, align: 0, size: 10);
    label('the phone goes all the way\nround, at hand height', 72, 74, colour: C.teal, align: 0, size: 10);
    label('seated on a stool', 60, 190, colour: C.muted, align: 0);
  }

  /// The traced hand, filled, its forearm ending at [bottom] (design units).
  void _hand(Canvas c, {required double bottom, required double top, required double centreX}) {
    final h = bottom - top, w = h * startOutlineAspect;
    // the traced hand is a right one. The left-hand picture shows it mirrored; the right-hand picture is the
    // left-hand one mirrored as a whole (x()), so the hand is mirrored here too and comes out as traced
    Offset at(double px, double py) {
      final xx = centreX - w / 2 + (startOutlineAspect - px) * h;
      return o(xx, top + py * h);
    }

    Path path(List<double> l) {
      final p = Path()..moveTo(at(l[0], l[1]).dx, at(l[0], l[1]).dy);
      for (var k = 2; k + 1 < l.length; k += 2) {
        final q = at(l[k], l[k + 1]);
        p.lineTo(q.dx, q.dy);
      }
      return p;
    }

    final a = startOutlineLines[0], b = startOutlineLines[1];
    final body = path([...a, ...b])..close();
    c.drawPath(body, fill(C.skin));
    for (final l in startOutlineLines.skip(2)) {
      c.drawPath(path(l), stroke(C.skinLine, 1.3)..style = PaintingStyle.stroke);
    }
    c.drawPath(body, stroke(C.skinLine, 1.2)..style = PaintingStyle.stroke);
  }
}

/// Seen from above: the hand raised above the head, the walk all the way round it from facing the palm (either way),
/// at hand height: the phone passes above the patient's head, so nothing is in the way.
class _WalkPainter extends _Art {
  _WalkPainter(bool left, this.t) : super(left, 320, 230);
  final double t;

  @override
  void paint(Canvas canvas, Size size) {
    begin(canvas, size);
    const shirt = Color(0xFF4A5A72), hair = Color(0xFF3A2C24);
    final hand = o(170, 104);
    const r = 72.0;
    // the patient below the ring (lower down), dimmed: shoulders and head, facing you (down)
    c.drawOval(Rect.fromCenter(center: o(132, 92), width: 104, height: 34), fill(shirt.withValues(alpha: 0.5)));
    c.drawCircle(o(132, 88), 16, fill(hair.withValues(alpha: 0.55)));
    // the arm up to the hand: the hand from above, palm toward you (down), thumb toward the head
    c.drawLine(o(170, 92), o(170, 100), stroke(shirt, 9));
    c.drawOval(Rect.fromCenter(center: hand, width: 30, height: 10), fill(C.skin));
    c.drawCircle(o(152, 108), 4.5, fill(C.skin));
    // screen angles (y down): 90 = facing the palm (toward you); this drawing walks to your left first
    // MyFit's walk: START on the thumb side (thumb nearest you), toward the palm, round the little finger and the back
    // to just before the head; screen angles (y down): palm = 90, thumb side = 180 (toward the head)
    const startDeg = 170.0;
    Offset at(double d) {
      final a = d * math.pi / 180;
      return o(170 + r * math.cos(a), 104 + r * math.sin(a));
    }

    final faint = stroke(C.line, 2);
    for (var d = startDeg - 360; d < startDeg - ScanArc.target; d += 8) {
      c.drawLine(at(d), at(d + 4), faint);
    }
    final path = Path()..moveTo(at(startDeg).dx, at(startDeg).dy);
    for (var d = 0.0; d <= ScanArc.target; d += 4) {
      final q = at(startDeg - d);
      path.lineTo(q.dx, q.dy);
    }
    c.drawPath(path, stroke(C.teal.withValues(alpha: 0.55), 3)..style = PaintingStyle.stroke);
    for (var k = 0; k < ScanArc.dots; k++) {
      c.drawCircle(at(startDeg - k * ScanArc.dotStep), k == 0 ? 6.5 : 4.5, fill(k == 0 ? kStart : C.teal));
    }
    final f = (t * 1.15).clamp(0.0, 1.0);
    final ph = at(startDeg - f * ScanArc.target);
    final toHand = (hand - ph) / (hand - ph).distance;
    c.save();
    c.translate(ph.dx, ph.dy);
    c.rotate(math.atan2(toHand.dy, toHand.dx) - math.pi / 2);
    c.drawRRect(RRect.fromRectAndRadius(Rect.fromCenter(center: Offset.zero, width: 9, height: 15), const Radius.circular(2.5)),
        fill(Colors.white));
    c.restore();
    final s = at(startDeg);
    label('START: thumb nearest you', ux(s.dx) - 10, 192, colour: kStart, bold: true, align: 0);
    label('then across the palm, round the back, to the last dot', 160, 214, colour: C.text, align: 0);
    label('over the head:\nleft out', 22, 44, align: 1, size: 9.5);
  }

  static const kStart = Color(0xFF39D98A);
}
