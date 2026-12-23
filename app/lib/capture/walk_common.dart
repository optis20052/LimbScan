import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../theme.dart';

/// A time stamp for a walk's folder: 20261217-160342.
String stampNow() {
  final t = DateTime.now();
  String two(int v) => v.toString().padLeft(2, '0');
  return '${t.year}${two(t.month)}${two(t.day)}-${two(t.hour)}${two(t.minute)}${two(t.second)}';
}

/// The wave's beat: a phone sliding left and right once a second (half a second each way), with a tick at each end.
/// [strong]: the user's own movement is big enough to count.
class WaveGuide extends StatefulWidget {
  const WaveGuide({super.key, this.strong = false});
  final bool strong;

  @override
  State<WaveGuide> createState() => _WaveGuideState();
}

class _WaveGuideState extends State<WaveGuide> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: const Duration(milliseconds: 500))
    ..addStatusListener((s) {
      if (s == AnimationStatus.completed || s == AnimationStatus.dismissed) HapticFeedback.lightImpact();
    })
    ..repeat(reverse: true);

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => SizedBox(
        height: 88,
        child: AnimatedBuilder(
          animation: _c,
          builder: (_, _) => CustomPaint(
              size: Size.infinite,
              painter: _WavePainter(Curves.easeInOutSine.transform(_c.value), widget.strong ? C.good : C.primary)),
        ),
      );
}

class _WavePainter extends CustomPainter {
  _WavePainter(this.x, this.colour);
  final double x;
  final Color colour;

  @override
  void paint(Canvas canvas, Size size) {
    const w = 38.0, h = 72.0;
    final y = size.height / 2, l = size.width * 0.18, r = size.width * 0.82;
    final line = Paint()
      ..color = C.sky
      ..strokeWidth = 3
      ..strokeCap = StrokeCap.round;
    canvas.drawLine(Offset(l, y), Offset(r, y), line);
    for (final (e, d) in [(l, -1.0), (r, 1.0)]) {
      // an arrow head past each end
      final tip = e + d * (w / 2 + 16);
      canvas.drawLine(Offset(tip, y), Offset(tip - d * 8, y - 8), line);
      canvas.drawLine(Offset(tip, y), Offset(tip - d * 8, y + 8), line);
    }
    RRect body(double at) => RRect.fromRectAndRadius(Rect.fromCenter(center: Offset(at, y), width: w, height: h), const Radius.circular(9));
    for (final e in [l, r]) {
      canvas.drawRRect(body(e), Paint()..color = C.frost);
    }
    final b = body(l + x * (r - l));
    canvas.drawRRect(b, Paint()..color = colour);
    canvas.drawRRect(b.deflate(4), Paint()..color = Color.lerp(colour, Colors.white, 0.84)!);
  }

  @override
  bool shouldRepaint(_WavePainter o) => o.x != x || o.colour != colour;
}
