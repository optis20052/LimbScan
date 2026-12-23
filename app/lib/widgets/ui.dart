import 'package:flutter/material.dart';

import '../theme.dart';

/// A white sheet with a thin outline: the app's one kind of card.
class Panel extends StatelessWidget {
  const Panel({super.key, required this.child, this.padding = const EdgeInsets.all(18), this.colour = C.surface, this.outline = C.line, this.onTap});
  final Widget child;
  final EdgeInsets padding;
  final Color colour;
  final Color outline;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) => Material(
        color: colour,
        clipBehavior: Clip.antiAlias,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24), side: BorderSide(color: outline)),
        child: InkWell(onTap: onTap, child: Padding(padding: padding, child: child)),
      );
}

/// An icon on a soft square.
class IconTile extends StatelessWidget {
  const IconTile(this.icon, {super.key, this.colour = C.blue, this.fill = C.frost, this.size = 44});
  final IconData icon;
  final Color colour, fill;
  final double size;

  @override
  Widget build(BuildContext context) => Container(
        width: size,
        height: size,
        decoration: BoxDecoration(color: fill, borderRadius: BorderRadius.circular(size * 0.32)),
        child: Icon(icon, color: colour, size: size * 0.52),
      );
}

enum Mood { good, warn, bad, info }

(Color text, Color fill, Color plain) moodColours(Mood m) => switch (m) {
      Mood.good => (C.goodText, C.goodSoft, C.good),
      Mood.warn => (C.amberText, C.amberSoft, C.amber),
      Mood.bad => (C.redText, C.redSoft, C.red),
      Mood.info => (C.muted, C.frost, C.blue),
    };

/// A short state: "Ready", "Scale checked".
class Pill extends StatelessWidget {
  const Pill(this.label, {super.key, this.mood = Mood.info, this.icon});
  final String label;
  final Mood mood;
  final IconData? icon;

  @override
  Widget build(BuildContext context) {
    final (text, fill, _) = moodColours(mood);
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
      decoration: BoxDecoration(color: fill, borderRadius: BorderRadius.circular(99)),
      child: Row(mainAxisSize: MainAxisSize.min, children: [
        if (icon != null) ...[Icon(icon, size: 15, color: text), const SizedBox(width: 5)],
        Flexible(child: Text(label, style: TextStyle(color: text, fontSize: 13, fontWeight: FontWeight.w600))),
      ]),
    );
  }
}

/// Something to know or do: an icon, a title and a line or two.
class Note extends StatelessWidget {
  const Note({super.key, required this.mood, required this.icon, required this.title, required this.text, this.action});
  final Mood mood;
  final IconData icon;
  final String title, text;
  final Widget? action;

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme;
    final (colour, fill, _) = moodColours(mood);
    return Panel(
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          IconTile(icon, colour: colour, fill: fill),
          const SizedBox(width: 14),
          Expanded(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(title, style: t.titleMedium),
              const SizedBox(height: 3),
              Text(text, style: t.bodyMedium),
            ]),
          ),
        ]),
        ?action,
      ]),
    );
  }
}

/// One of a few, side by side.
class Choice<V> extends StatelessWidget {
  const Choice({super.key, required this.value, required this.options, required this.onChanged, this.dark = false});
  final V value;
  final List<(V, String)> options;
  final ValueChanged<V> onChanged;
  final bool dark;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.all(4),
        decoration: BoxDecoration(
          color: dark ? const Color(0x1FFFFFFF) : C.frost,
          borderRadius: BorderRadius.circular(18),
        ),
        child: Row(children: [
          for (final (v, label) in options)
            Expanded(
              child: Semantics(
                button: true,
                selected: v == value,
                child: GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onTap: () => onChanged(v),
                  child: AnimatedContainer(
                    duration: const Duration(milliseconds: 220),
                    curve: Curves.easeOutCubic,
                    height: 44,
                    alignment: Alignment.center,
                    decoration: BoxDecoration(
                      color: v == value ? Colors.white : Colors.transparent,
                      borderRadius: BorderRadius.circular(14),
                    ),
                    child: Text(label,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: display(16.5, color: v == value ? C.text : (dark ? Colors.white : C.muted), height: 1.2)),
                  ),
                ),
              ),
            ),
        ]),
      );
}

// ---- over the camera ----------------------------------------------------------------------------------------------

/// The white instruction sheet at the bottom of the camera screens.
class CameraSheet extends StatelessWidget {
  const CameraSheet({super.key, required this.children, this.margin = const EdgeInsets.all(12)});
  final List<Widget> children;
  final EdgeInsets margin;

  @override
  Widget build(BuildContext context) => Container(
        margin: margin,
        padding: const EdgeInsets.fromLTRB(18, 18, 18, 16),
        decoration: BoxDecoration(
          color: C.surface,
          borderRadius: BorderRadius.circular(28),
          boxShadow: const [BoxShadow(color: Color(0x40172A41), blurRadius: 28, offset: Offset(0, 10))],
        ),
        child: AnimatedSize(
          duration: const Duration(milliseconds: 220),
          curve: Curves.easeOutCubic,
          alignment: Alignment.bottomCenter,
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, mainAxisSize: MainAxisSize.min, children: children),
        ),
      );
}

/// What to do now, over the camera: the state's icon, one line to act on, and a smaller one.
class Instruction extends StatelessWidget {
  const Instruction({super.key, required this.icon, required this.title, this.text, this.mood = Mood.info, this.lead});
  final IconData icon;
  final String title;
  final String? text;
  final Mood mood;
  final Widget? lead;

  @override
  Widget build(BuildContext context) {
    final (colour, fill, _) = moodColours(mood);
    final plain = mood == Mood.info;
    return Semantics(
      liveRegion: true,
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, mainAxisSize: MainAxisSize.min, children: [
        Row(children: [
          lead ?? IconTile(icon, size: 48, colour: plain ? C.primary : colour, fill: plain ? C.blush : fill),
          const SizedBox(width: 14),
          Expanded(child: Text(title, style: display(21, height: 1.15))),
        ]),
        if (text != null) ...[
          const SizedBox(height: 10),
          Text(text!, style: Theme.of(context).textTheme.bodyMedium),
        ],
      ]),
    );
  }
}

/// A round button over the camera.
class CamButton extends StatelessWidget {
  const CamButton(this.icon, {super.key, required this.onTap, required this.label, this.colour = Colors.white});
  final IconData icon;
  final VoidCallback? onTap;
  final String label;
  final Color colour;

  @override
  Widget build(BuildContext context) => IconButton(
        onPressed: onTap,
        tooltip: label,
        style: IconButton.styleFrom(backgroundColor: const Color(0x8C172A41), fixedSize: const Size.square(46)),
        icon: Icon(icon, color: colour, size: 23),
      );
}

/// A bar that fills; [label] on the left, [end] on the right.
class FillBar extends StatelessWidget {
  const FillBar(this.value, {super.key, this.label, this.end, this.colour = C.primary});
  final double value;
  final String? label, end;
  final Color colour;

  @override
  Widget build(BuildContext context) {
    const st = TextStyle(fontSize: 13.5, fontWeight: FontWeight.w600, color: C.muted);
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, mainAxisSize: MainAxisSize.min, children: [
      if (label != null || end != null) ...[
        Row(children: [Expanded(child: Text(label ?? '', style: st)), Text(end ?? '', style: st)]),
        const SizedBox(height: 7),
      ],
      Container(
        height: 12,
        decoration: BoxDecoration(color: C.line, borderRadius: BorderRadius.circular(6)),
        alignment: Alignment.centerLeft,
        child: AnimatedFractionallySizedBox(
          duration: const Duration(milliseconds: 120),
          widthFactor: value.clamp(0.0, 1.0),
          heightFactor: 1,
          child: DecoratedBox(decoration: BoxDecoration(color: colour, borderRadius: BorderRadius.circular(6))),
        ),
      ),
    ]);
  }
}

/// The aim marks in the middle of the camera: keep them on the limb.
class AimFrame extends StatelessWidget {
  const AimFrame({super.key});

  @override
  Widget build(BuildContext context) => const IgnorePointer(child: CustomPaint(size: Size(52, 52), painter: _AimPainter()));
}

class _AimPainter extends CustomPainter {
  const _AimPainter();

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width, h = size.height, k = w * 0.26;
    final corners = Path();
    for (final (x, y, dx, dy) in [(0.0, 0.0, 1.0, 1.0), (w, 0.0, -1.0, 1.0), (0.0, h, 1.0, -1.0), (w, h, -1.0, -1.0)]) {
      corners
        ..moveTo(x + dx * k, y)
        ..quadraticBezierTo(x, y, x, y + dy * k);
    }
    Paint pen(Color c, double width) => Paint()
      ..color = c
      ..strokeWidth = width
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;
    canvas.drawPath(corners, pen(C.deep.withValues(alpha: 0.4), 5));
    canvas.drawPath(corners, pen(Colors.white, 2.6));
    canvas.drawCircle(size.center(Offset.zero), 3, Paint()..color = C.primary);
  }

  @override
  bool shouldRepaint(_AimPainter old) => false;
}
