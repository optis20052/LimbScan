import 'dart:math' as math;

/// How far around the limb the walk-around scan has gone, from where the camera looked (the phone's rotation sensor,
/// no AR tracking). Circling a limb while pointing at it, the viewing directions lie in the plane across the limb's
/// axis: that axis is fitted from them (least-varying direction), whatever way the limb is held, and the turn is
/// counted in [bins] slices of that plane (back and forth over the same side counts once).
class Orbit {
  Orbit({this.bins = 36});

  final int bins;
  final List<List<double>> _dirs = [];
  List<double>? _axis;
  late List<bool> _hit = List.filled(bins, false);
  List<double>? _e1;

  /// The limb's axis as fitted (unit); world up until the directions spread enough to tell; null when looking steeply
  /// down or up before then.
  List<double>? get axis => _axis;

  /// Degrees around the limb covered so far.
  double get degrees => _hit.where((h) => h).length * 360 / bins;

  /// Which slices are covered (for drawing), in order around the axis.
  List<bool> get slices => List.unmodifiable(_hit);

  /// Adds one viewing direction (any length). Returns true when it lands in a slice not covered before.
  bool add(List<double> fwd) {
    final f = _unit(fwd);
    if (f == null) return false;
    _dirs.add(f);
    if (_dirs.length <= 8 || _dirs.length % 5 == 0) _fit();
    final n = _axis;
    if (n == null) return false;
    final i = _slice(f, n);
    if (i == null || _hit[i]) return false;
    _hit[i] = true;
    return true;
  }

  /// Smallest angle (degrees) between [fwd] and any of [others].
  static double nearest(List<double> fwd, Iterable<List<double>> others) {
    final f = _unit(fwd);
    if (f == null) return 0;
    var best = 180.0;
    for (final o in others) {
      final u = _unit(o);
      if (u == null) continue;
      final c = (f[0] * u[0] + f[1] * u[1] + f[2] * u[2]).clamp(-1.0, 1.0);
      best = math.min(best, math.acos(c) * 180 / math.pi);
    }
    return best;
  }

  int? _slice(List<double> f, List<double> n) {
    final d = _dot(f, n);
    final p = [f[0] - d * n[0], f[1] - d * n[1], f[2] - d * n[2]];
    final pl = _unit(p);
    if (pl == null) return null; // looking along the axis: no side of the limb
    var e1 = _e1;
    if (e1 == null) return null;
    final e2 = _cross(n, e1);
    final a = math.atan2(_dot(pl, e2), _dot(pl, e1));
    return (((a + math.pi) / (2 * math.pi)) * bins).floor().clamp(0, bins - 1);
  }

  void _fit() {
    // spread of the directions about their mean: circling a limb, they lie on a circle (a cone when looking down a
    // little) whose plane is across the limb; its normal (least spread) is the axis
    final m = [0.0, 0.0, 0.0];
    for (final f in _dirs) {
      for (var r = 0; r < 3; r++) {
        m[r] += f[r] / _dirs.length;
      }
    }
    final s = List<double>.filled(9, 0);
    for (final f in _dirs) {
      for (var r = 0; r < 3; r++) {
        for (var c = 0; c < 3; c++) {
          s[3 * r + c] += (f[r] - m[r]) * (f[c] - m[c]) / _dirs.length;
        }
      }
    }
    final (vals, vecs) = eigSym3(s);
    List<double>? n;
    if (vals[1] > 0.003 && vals[1] > 6 * vals[0]) {
      n = vecs[0]; // the arc is curved enough to show its plane (~30 degrees of turn)
    } else if (m[2].abs() < 0.6) {
      n = const [0.0, 0.0, 1.0]; // until then: the usual upright limb (world z is up), looked at from the side
    }
    if (n == null) return;
    final old = _axis;
    if (old != null && _dot(old, n) < 0) n = [-n[0], -n[1], -n[2]]; // keep the sense of rotation
    _axis = n;
    if (_e1 == null || old == null || _dot(old, n) < 0.995) {
      // new or moved axis: re-count every direction in the new plane (first direction = slice origin)
      final d = _dot(_dirs.first, n);
      _e1 = _unit([_dirs.first[0] - d * n[0], _dirs.first[1] - d * n[1], _dirs.first[2] - d * n[2]]);
      _hit = List.filled(bins, false);
      for (final f in _dirs) {
        final i = _slice(f, n);
        if (i != null) _hit[i] = true;
      }
    }
  }

  static List<double>? _unit(List<double> v) {
    final l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return l < 1e-9 ? null : [v[0] / l, v[1] / l, v[2] / l];
  }

  static double _dot(List<double> a, List<double> b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  static List<double> _cross(List<double> a, List<double> b) =>
      [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

  /// Eigen-decomposition of a symmetric 3x3 (row-major) by Jacobi rotations: values ascending, vectors to match.
  static (List<double>, List<List<double>>) eigSym3(List<double> m) {
    final a = [for (var r = 0; r < 3; r++) [for (var c = 0; c < 3; c++) m[3 * r + c]]];
    final v = [
      [1.0, 0.0, 0.0],
      [0.0, 1.0, 0.0],
      [0.0, 0.0, 1.0]
    ];
    for (var sweep = 0; sweep < 30; sweep++) {
      final off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
      if (off < 1e-20) break;
      for (var p = 0; p < 2; p++) {
        for (var q = p + 1; q < 3; q++) {
          if (a[p][q].abs() < 1e-15) continue;
          final theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
          final t = theta == 0 ? 1.0 : theta.sign / (theta.abs() + math.sqrt(theta * theta + 1));
          final c = 1 / math.sqrt(t * t + 1), s = t * c;
          for (var k = 0; k < 3; k++) {
            final akp = a[k][p], akq = a[k][q];
            a[k][p] = c * akp - s * akq;
            a[k][q] = s * akp + c * akq;
          }
          for (var k = 0; k < 3; k++) {
            final apk = a[p][k], aqk = a[q][k];
            a[p][k] = c * apk - s * aqk;
            a[q][k] = s * apk + c * aqk;
          }
          for (var k = 0; k < 3; k++) {
            final vkp = v[k][p], vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
          }
        }
      }
    }
    final idx = [0, 1, 2]..sort((i, j) => a[i][i].compareTo(a[j][j]));
    return (
      [for (final i in idx) a[i][i]],
      [for (final i in idx) [v[0][i], v[1][i], v[2][i]]]
    );
  }
}
