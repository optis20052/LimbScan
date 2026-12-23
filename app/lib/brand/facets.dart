import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/scheduler.dart';

import '../theme.dart';
import 'facet_mesh.dart';

/// Light to dark over the triangles: the logo's own blues.
const kFacetBlues = [Color(0xFF2C4667), Color(0xFF486792), Color(0xFF6990CA), Color(0xFF80ADEF), Color(0xFFAECEF1), Color(0xFFCFE7F3), Colors.white];
const kFacetNight = [Color(0xFF0F1D2E), Color(0xFF15263A), Color(0xFF1B2F47), Color(0xFF223750), Color(0xFF2C4667)];

/// A girth marked on the model: a ring at height [y] (mm in the model).
class FacetBand {
  const FacetBand(this.y, {this.strong = false, this.label});
  final double y;
  final bool strong;
  final String? label;
}

/// Draws a [FacetMesh]: flat triangles lit from the upper left, with rings, a sweeping measuring plane, a phone going
/// round it, or only built up to [built].
class FacetPainter extends CustomPainter {
  FacetPainter(
    this.mesh, {
    required this.yaw,
    this.pitch = 0.2,
    this.roll = 0,
    this.fill = 0.94,
    this.bands = const [],
    this.plane,
    this.phone,
    this.built,
    this.colours = kFacetBlues,
    this.light = const (-0.42, 0.52, 0.74),
    this.centre = Alignment.center,
  });

  final FacetMesh mesh;
  final double yaw, pitch, roll;
  final double fill; // share of the canvas height the limb takes
  final List<FacetBand> bands;
  final double? plane; // the measuring plane's height, mm
  final double? phone; // angle of the phone on its way round, radians (0 in front)
  final double? built; // 0..1 from the arm to the fingertips; the rest is a wire frame
  final List<Color> colours;
  final (double, double, double) light;
  final Alignment centre;

  @override
  void paint(Canvas canvas, Size size) {
    final c = centre.alongSize(size);
    final along = roll == 0 ? size.height : size.width;
    var scale = along * fill / mesh.height;
    final wide = (phone != null ? mesh.reach * 2.5 : mesh.reach * 2) * scale;
    final across = roll == 0 ? size.width : size.height;
    if (wide > across * 1.05 && centre == Alignment.center) scale *= across * 1.05 / wide;

    canvas.save();
    canvas.translate(c.dx, c.dy);
    if (roll != 0) canvas.rotate(roll);
    final cy = math.cos(yaw), sy = math.sin(yaw), cp = math.cos(pitch), sp = math.sin(pitch);
    final far = mesh.height * 5; // a little perspective
    (double, double, double) turn(double x, double y, double z, {bool spin = true}) {
      final x1 = spin ? x * cy + z * sy : x, z1 = spin ? -x * sy + z * cy : z;
      return (x1, y * cp - z1 * sp, y * sp + z1 * cp);
    }

    Offset screen((double, double, double) q) {
      final k = scale * far / (far - q.$3);
      return Offset(q.$1 * k, -q.$2 * k);
    }

    final v = mesh.v, f = mesh.f;
    final nv = v.length ~/ 3, nf = f.length ~/ 3;
    final px = Float32List(nv), py = Float32List(nv), pz = Float32List(nv);
    for (var i = 0; i < nv; i++) {
      final q = turn(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
      final o = screen(q);
      px[i] = o.dx;
      py[i] = o.dy;
      pz[i] = q.$3;
    }
    // the triangles facing the viewer, far ones first
    final front = List.filled(nf, false);
    final depth = Float32List(nf);
    final order = <int>[];
    for (var t = 0; t < nf; t++) {
      final a = f[3 * t], b = f[3 * t + 1], d = f[3 * t + 2];
      front[t] = (px[b] - px[a]) * (py[d] - py[a]) - (py[b] - py[a]) * (px[d] - px[a]) < 0;
      if (!front[t]) continue;
      depth[t] = pz[a] + pz[b] + pz[d];
      order.add(t);
    }
    order.sort((a, b) => depth[a].compareTo(depth[b]));
    final limit = built == null ? double.infinity : mesh.bottom + built!.clamp(0.0, 1.0) * mesh.height;
    double mid(int t) => (v[3 * f[3 * t] + 1] + v[3 * f[3 * t + 1] + 1] + v[3 * f[3 * t + 2] + 1]) / 3;

    void solid(Iterable<int> tris) {
      final list = tris.toList(growable: false);
      if (list.isEmpty) return;
      final pos = Float32List(list.length * 6);
      final col = Int32List(list.length * 3);
      final l = math.sqrt(light.$1 * light.$1 + light.$2 * light.$2 + light.$3 * light.$3);
      for (var i = 0; i < list.length; i++) {
        final t = list[i];
        final a = 3 * f[3 * t], b = 3 * f[3 * t + 1], d = 3 * f[3 * t + 2];
        final ux = v[b] - v[a], uy = v[b + 1] - v[a + 1], uz = v[b + 2] - v[a + 2];
        final wx = v[d] - v[a], wy = v[d + 1] - v[a + 1], wz = v[d + 2] - v[a + 2];
        final (nx, ny, nz) = turn(uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx);
        final nn = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9;
        final s = ((nx * light.$1 + ny * light.$2 + nz * light.$3) / (nn * l) * 0.62 + 0.38).clamp(0.0, 1.0);
        final at = s * (colours.length - 1);
        final k = math.min(at.floor(), colours.length - 2);
        final colour = Color.lerp(colours[k], colours[k + 1], at - k)!.toARGB32();
        for (var q = 0; q < 3; q++) {
          pos[6 * i + 2 * q] = px[f[3 * t + q]];
          pos[6 * i + 2 * q + 1] = py[f[3 * t + q]];
          col[3 * i + q] = colour;
        }
      }
      final vertices = ui.Vertices.raw(ui.VertexMode.triangles, pos, colors: col);
      canvas.drawVertices(vertices, BlendMode.dst, Paint());
      vertices.dispose();
    }

    if (phone != null) _path(canvas, screen, turn, scale, behind: true);
    if (built != null) {
      final wire = <Offset>[];
      for (final t in order) {
        if (mid(t) <= limit) continue;
        for (var q = 0; q < 3; q++) {
          final a = f[3 * t + q], b = f[3 * t + (q + 1) % 3];
          wire.addAll([Offset(px[a], py[a]), Offset(px[b], py[b])]);
        }
      }
      canvas.drawPoints(ui.PointMode.lines, wire, Paint()
        ..color = C.sky.withValues(alpha: 0.28)
        ..strokeWidth = 0.8);
    }
    final h = plane;
    if (h == null) {
      solid(order.where((t) => mid(t) <= limit));
    } else {
      // seen from a little above: what is under the plane, the plane, what is over it
      solid(order.where((t) => mid(t) < h));
      final r = mesh.reach * 0.82;
      final quad = [(-r, -r), (r, -r), (r, r), (-r, r)].map((q) => screen(turn(q.$1, h, q.$2, spin: false))).toList();
      final shape = Path()..addPolygon(quad, true);
      canvas.drawPath(shape, Paint()..color = C.primary.withValues(alpha: 0.30));
      solid(order.where((t) => mid(t) >= h));
      canvas.drawPath(shape, Paint()
        ..color = C.rose.withValues(alpha: 0.75)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.2);
      _ring(canvas, h, screen, turn, front, 3, C.primary);
      _tag(canvas, quad[3] + const Offset(-10, -2), '${mesh.girth(h).round()} mm', left: true);
    }
    if (built != null && limit > mesh.bottom && limit < mesh.top) _ring(canvas, limit, screen, turn, front, 2.5, C.rose);
    for (final b in bands.where((b) => !b.strong)) {
      _ring(canvas, b.y, screen, turn, front, 2, C.rose.withValues(alpha: 0.8));
    }
    for (final b in bands.where((b) => b.strong)) {
      final end = _ring(canvas, b.y, screen, turn, front, 4.5, C.primary);
      if (b.label != null && end != null) _tag(canvas, end + const Offset(14, 0), b.label!);
    }
    if (phone != null) _path(canvas, screen, turn, scale, behind: false);
    canvas.restore();
  }

  /// The cut line at height [y]: bold where it can be seen, faint round the back. Returns its right-hand end.
  Offset? _ring(Canvas canvas, double y, Offset Function((double, double, double)) screen,
      (double, double, double) Function(double, double, double) turn, List<bool> front, double w, Color colour) {
    final near = <Offset>[], back = <Offset>[];
    Offset? right;
    for (final (x0, z0, x1, z1, t) in mesh.cut(y)) {
      final a = screen(turn(x0, y, z0)), b = screen(turn(x1, y, z1));
      (front[t] ? near : back).addAll([a, b]);
      for (final p in [a, b]) {
        if (right == null || p.dx > right.dx) right = p;
      }
    }
    final p = Paint()
      ..strokeWidth = w
      ..strokeCap = StrokeCap.round;
    canvas.drawPoints(ui.PointMode.lines, back, p..color = colour.withValues(alpha: colour.a * 0.22));
    canvas.drawPoints(ui.PointMode.lines, near, p..color = colour);
    return right;
  }

  /// A label beside [at]; [left]: ending there instead of starting there.
  void _tag(Canvas canvas, Offset at, String text, {bool left = false}) {
    final tp = TextPainter(
      text: TextSpan(text: text, style: display(14, color: Colors.white, height: 1.2)),
      textDirection: TextDirection.ltr,
    )..layout();
    final box = Rect.fromLTWH(left ? at.dx - tp.width - 18 : at.dx, at.dy - 13, tp.width + 18, 26);
    canvas.drawRRect(RRect.fromRectAndRadius(box, const Radius.circular(9)), Paint()..color = C.primary);
    tp.paint(canvas, Offset(box.left + 9, box.center.dy - tp.height / 2));
  }

  /// The way round the limb, and the phone on it.
  void _path(Canvas canvas, Offset Function((double, double, double)) screen,
      (double, double, double) Function(double, double, double, {bool spin}) turn, double scale, {required bool behind}) {
    final r = mesh.reach * 1.35, y = mesh.top - mesh.height * 0.38;
    Offset at(double a) => screen(turn(r * math.sin(a), y, r * math.cos(a), spin: false));
    final dash = Paint()
      ..color = (behind ? C.sky.withValues(alpha: 0.5) : C.blue)
      ..strokeWidth = 2.4
      ..strokeCap = StrokeCap.round;
    const n = 48;
    for (var i = 0; i < n; i += 2) {
      final a = i / n * 2 * math.pi;
      if ((math.cos(a + math.pi / n) < 0) == behind) canvas.drawLine(at(a), at(a + 2 * math.pi / n), dash);
    }
    final a = phone!;
    if ((math.cos(a) < 0) != behind) return;
    final p = at(a), k = 0.86 + 0.18 * math.cos(a);
    canvas.save();
    canvas.translate(p.dx, p.dy);
    canvas.scale(k);
    final body = RRect.fromRectAndRadius(Rect.fromCenter(center: Offset.zero, width: 25, height: 44), const Radius.circular(6));
    canvas.drawRRect(body, Paint()..color = C.primary);
    canvas.drawRRect(body.deflate(3), Paint()..color = behind ? C.primary : const Color(0xFFFFE3EE));
    canvas.restore();
  }

  @override
  bool shouldRepaint(FacetPainter o) => true;
}

/// The turning hand: the app's picture of what it does. It can be turned by hand too.
class FacetHand extends StatefulWidget {
  const FacetHand({
    super.key,
    this.left = false,
    this.spin = true,
    this.sweep = false,
    this.orbit = false,
    this.built,
    this.yaw,
    this.pitch = 0.2,
    this.roll = 0,
    this.fill = 0.94,
    this.colours = kFacetBlues,
    this.light = const (-0.42, 0.52, 0.74),
    this.centre = Alignment.center,
  });
  final bool left;
  final bool spin; // turns slowly by itself
  final bool sweep; // the pink measuring plane runs up and down it
  final bool orbit; // the hand stays still and a phone goes round it
  final double? built;
  final double? yaw; // null: the palm
  final double pitch, roll, fill;
  final List<Color> colours;
  final (double, double, double) light;
  final Alignment centre;

  @override
  State<FacetHand> createState() => _FacetHandState();
}

class _FacetHandState extends State<FacetHand> with SingleTickerProviderStateMixin {
  FacetMesh? _right, _mesh;
  final _t = ValueNotifier(0.0); // seconds
  late final Ticker _ticker = createTicker((e) => _t.value = e.inMicroseconds / 1e6);
  double _drag = 0;

  @override
  void initState() {
    super.initState();
    FacetMesh.hand().then((m) {
      if (mounted) setState(() { _right = m; _mesh = widget.left ? m.mirrored() : m; });
    });
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _run();
  }

  @override
  void didUpdateWidget(FacetHand old) {
    super.didUpdateWidget(old);
    if (old.left != widget.left && _right != null) _mesh = widget.left ? _right!.mirrored() : _right;
    _run();
  }

  void _run() {
    final moves = (widget.spin || widget.sweep || widget.orbit) && !MediaQuery.disableAnimationsOf(context);
    if (moves && !_ticker.isActive) _ticker.start();
    if (!moves && _ticker.isActive) _ticker.stop();
  }

  @override
  void dispose() {
    _ticker.dispose();
    _t.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final m = _mesh;
    if (m == null) return const SizedBox.expand();
    final palm = widget.yaw ?? FacetMesh.palmYaw;
    final base = widget.left ? -palm : palm;
    return ExcludeSemantics(
      child: GestureDetector(
        onHorizontalDragUpdate: widget.spin ? (d) => setState(() => _drag += d.delta.dx * 0.012) : null,
        child: RepaintBoundary(
          child: ValueListenableBuilder<double>(
            valueListenable: _t,
            builder: (_, t, _) {
              // the plane runs over the forearm, wrist and palm, easing at both ends
              final s = 0.5 - 0.5 * math.cos(t * 2 * math.pi / 8);
              return CustomPaint(
                size: Size.infinite,
                painter: FacetPainter(
                  m,
                  yaw: base + _drag + (widget.spin ? 0.75 * math.sin(t * 2 * math.pi / 17) : 0),
                  pitch: widget.pitch,
                  roll: widget.roll,
                  fill: widget.fill,
                  plane: widget.sweep ? m.bottom + (0.1 + 0.46 * s) * m.height : null,
                  phone: widget.orbit ? t * 2 * math.pi / 7 : null,
                  built: widget.built,
                  colours: widget.colours,
                  light: widget.light,
                  centre: widget.centre,
                ),
              );
            },
          ),
        ),
      ),
    );
  }
}

/// A scanned limb, turned with a finger: rings where it was measured, the chosen one strong.
class FacetLimb extends StatefulWidget {
  const FacetLimb({super.key, required this.mesh, required this.bands});
  final FacetMesh mesh;
  final List<FacetBand> bands;

  @override
  State<FacetLimb> createState() => _FacetLimbState();
}

class _FacetLimbState extends State<FacetLimb> with SingleTickerProviderStateMixin {
  late final _in = AnimationController(vsync: this, duration: const Duration(milliseconds: 1300))..forward();
  double _yaw = 0;

  @override
  void dispose() {
    _in.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Semantics(
        label: 'The scanned limb in 3D. Drag to turn it.',
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onHorizontalDragUpdate: (d) => setState(() => _yaw += d.delta.dx * 0.011),
          child: RepaintBoundary(
            child: AnimatedBuilder(
              animation: _in,
              builder: (_, _) {
                final k = Curves.easeOutCubic.transform(_in.value);
                return CustomPaint(
                  size: Size.infinite,
                  painter: FacetPainter(
                    widget.mesh,
                    yaw: _yaw - 1.6 * (1 - k),
                    centre: const Alignment(0.3, 0),
                    built: _in.isCompleted ? null : k,
                    bands: _in.isCompleted ? widget.bands : const [],
                  ),
                );
              },
            ),
          ),
        ),
      );
}

/// A ring of triangles, like the logo's: lit where something is done. [lit] one per slice, or [value] 0..1.
class FacetRing extends StatelessWidget {
  const FacetRing({super.key, this.lit, this.value, this.size = 120, this.dark = false, this.child, this.colour = C.primary});
  final List<bool>? lit;
  final double? value;
  final double size;
  final bool dark;
  final Color colour;
  final Widget? child;

  @override
  Widget build(BuildContext context) => SizedBox.square(
        dimension: size,
        child: CustomPaint(
          painter: _RingPainter(lit ?? [for (var i = 0; i < 24; i++) i < ((value ?? 0) * 24).round()], dark, colour),
          child: Center(child: child),
        ),
      );
}

class _RingPainter extends CustomPainter {
  _RingPainter(this.lit, this.dark, this.colour);
  final List<bool> lit;
  final bool dark;
  final Color colour;

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.center(Offset.zero), r1 = size.shortestSide / 2, r0 = r1 * 0.8;
    final n = lit.length, a = 2 * math.pi / n;
    Offset at(double r, double t) => c + Offset(math.sin(t) * r, -math.cos(t) * r);
    final pale = Color.lerp(colour, Colors.white, 0.35)!;
    final off0 = dark ? const Color(0xFF2C4667) : C.line, off1 = dark ? const Color(0xFF223750) : C.frost;
    for (var i = 0; i < n; i++) {
      // each slice: one triangle standing on the inside, one hanging from the outside
      final t = i * a;
      final up = Path()..addPolygon([at(r0, t), at(r0, t + a), at(r1, t + a / 2)], true);
      final down = Path()..addPolygon([at(r1, t + a / 2), at(r1, t + a * 1.5), at(r0, t + a)], true);
      canvas.drawPath(up, Paint()..color = lit[i] ? colour : off0);
      canvas.drawPath(down, Paint()..color = lit[i] ? pale : off1);
    }
  }

  @override
  bool shouldRepaint(_RingPainter o) => true;
}

/// The website's drawing grid: thin lines that fade out from the middle, behind a limb.
class GridBackdrop extends StatelessWidget {
  const GridBackdrop({super.key, this.colour = C.sky, this.centre = Alignment.center, this.step = 22});
  final Color colour;
  final Alignment centre;
  final double step;

  @override
  Widget build(BuildContext context) => IgnorePointer(
        child: RepaintBoundary(child: CustomPaint(size: Size.infinite, painter: _GridPainter(colour, centre, step))),
      );
}

class _GridPainter extends CustomPainter {
  _GridPainter(this.colour, this.centre, this.step);
  final Color colour;
  final Alignment centre;
  final double step;

  @override
  void paint(Canvas canvas, Size size) {
    final c = centre.alongSize(size), r = size.longestSide * 0.55;
    final p = Paint()
      ..strokeWidth = 1
      ..shader = ui.Gradient.radial(c, r, [colour.withValues(alpha: 0.34), colour.withValues(alpha: 0)]);
    for (var x = c.dx % step; x < size.width; x += step) {
      canvas.drawLine(Offset(x, 0), Offset(x, size.height), p);
    }
    for (var y = c.dy % step; y < size.height; y += step) {
      canvas.drawLine(Offset(0, y), Offset(size.width, y), p);
    }
  }

  @override
  bool shouldRepaint(_GridPainter o) => o.colour != colour || o.centre != centre || o.step != step;
}
