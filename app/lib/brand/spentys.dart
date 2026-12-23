import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../theme.dart';

/// The Spentys symbol: the fourteen triangles of the logo (spentys.com), each with its colour on paper and on navy.
/// In the order they follow each other round the S, which is also the order they light up in [SpentysLoader].
const _w = 21.8405, _h = 27.1345;
const _triangles = <(List<double>, Color, Color)>[
  ([6.1765, 10.9265, 9.3272, 16.2574, 3.0258, 16.2154], Color(0xFF2A546A), Color(0xFF486792)),
  ([0, 11.0065, 3.0266, 16.2129, 6.1757, 10.9272], Color(0xFF4C7EA6), Color(0xFF6990CA)),
  ([0, 11.0065, 6.1757, 10.9272, 3.0659, 5.5947], Color(0xFF639CCD), Color(0xFF80ADEF)),
  ([6.1765, 10.9265, 3.0666, 5.5941, 9.3146, 5.4992], Color(0xFF78B2DF), Color(0xFF93BBF1)),
  ([3.0662, 5.5941, 9.3142, 5.4992, 6.1760, 0.0719], Color(0xFF8ABDE4), Color(0xFFAECEF1)),
  ([6.1759, 0.0728, 9.3140, 5.4986, 12.4726, 0], Color(0xFFA7CCEC), Color(0xFFCFE7F3)),
  ([12.4726, 0, 9.3140, 5.4986, 15.7050, 5.5032], Color(0xFFDAE6F0), Color(0xFFFFFFFF)),
  ([15.6634, 16.2086, 12.5127, 10.8777, 18.8157, 10.9197], Color(0xFF2A546A), Color(0xFF486792)),
  ([15.6632, 16.2089, 21.8405, 16.1280, 18.8139, 10.9231], Color(0xFF4C7EA6), Color(0xFF6990CA)),
  ([15.6632, 16.2089, 18.7746, 21.5398, 21.8405, 16.1280], Color(0xFF639CCD), Color(0xFF80ADEF)),
  ([15.6634, 16.2086, 18.7732, 21.5410, 12.5252, 21.6359], Color(0xFF78B2DF), Color(0xFF93BBF1)),
  ([12.5249, 21.6367, 15.6631, 27.0609, 18.7745, 21.5402], Color(0xFF8ABDE4), Color(0xFFAECEF1)),
  ([9.3668, 27.1345, 15.6635, 27.0598, 12.5254, 21.6372], Color(0xFFA7CCEC), Color(0xFFCFE7F3)),
  ([9.3668, 27.1345, 12.5254, 21.6372, 6.1360, 21.6309], Color(0xFFDAE6F0), Color(0xFFFFFFFF)),
];

class _MarkPainter extends CustomPainter {
  _MarkPainter(this.dark, [this.phase]) : super(repaint: phase);
  final bool dark;
  final Animation<double>? phase;

  @override
  void paint(Canvas canvas, Size size) {
    final s = math.min(size.width / _w, size.height / _h);
    canvas.translate((size.width - _w * s) / 2, (size.height - _h * s) / 2);
    canvas.scale(s);
    final n = _triangles.length;
    for (var i = 0; i < n; i++) {
      final (p, light, onDark) = _triangles[i];
      final t = phase;
      var a = 1.0;
      if (t != null) {
        final d = (t.value * n - i) % n; // triangles behind the running light
        a = 0.18 + 0.82 * math.pow(1 - d / n, 2.2);
      }
      final c = dark ? onDark : light;
      final path = Path()
        ..moveTo(p[0], p[1])
        ..lineTo(p[2], p[3])
        ..lineTo(p[4], p[5])
        ..close();
      canvas.drawPath(path, Paint()..color = c.withValues(alpha: a));
    }
  }

  @override
  bool shouldRepaint(_MarkPainter o) => o.dark != dark || o.phase != phase;
}

class SpentysMark extends StatelessWidget {
  const SpentysMark({super.key, this.height = 28, this.dark = false});
  final double height;
  final bool dark; // on a dark surface

  @override
  Widget build(BuildContext context) =>
      CustomPaint(size: Size(height * _w / _h, height), painter: _MarkPainter(dark));
}

/// Symbol and name side by side, in the website's proportions.
class SpentysLogo extends StatelessWidget {
  const SpentysLogo({super.key, this.height = 28, this.dark = false});
  final double height;
  final bool dark;

  @override
  Widget build(BuildContext context) => Semantics(
        label: 'Spentys',
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          SpentysMark(height: height, dark: dark),
          SizedBox(width: height * 0.32),
          Image.asset('assets/brand/wordmark.png',
              height: height * 0.47, color: dark ? Colors.white : C.text, filterQuality: FilterQuality.medium, excludeFromSemantics: true),
        ]),
      );
}

/// Waiting: a light running round the symbol's triangles.
class SpentysLoader extends StatefulWidget {
  const SpentysLoader({super.key, this.height = 44, this.dark = false});
  final double height;
  final bool dark;

  @override
  State<SpentysLoader> createState() => _SpentysLoaderState();
}

class _SpentysLoaderState extends State<SpentysLoader> with SingleTickerProviderStateMixin {
  late final _c = AnimationController(vsync: this, duration: const Duration(milliseconds: 1500))..repeat();

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Semantics(
        label: 'Loading',
        child: CustomPaint(
            size: Size(widget.height * _w / _h, widget.height), painter: _MarkPainter(widget.dark, _c)),
      );
}
