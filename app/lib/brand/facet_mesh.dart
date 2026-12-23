import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;

/// A small triangle model of a limb for drawing in the app's facet style: millimetres, x to the right, y up (toward
/// the fingers), z toward the viewer, centred on the middle of its box.
class FacetMesh {
  FacetMesh(this.v, this.f) {
    var lo = double.infinity, hi = -double.infinity, r = 0.0;
    for (var i = 0; i < v.length; i += 3) {
      lo = math.min(lo, v[i + 1]);
      hi = math.max(hi, v[i + 1]);
      r = math.max(r, math.sqrt(v[i] * v[i] + v[i + 2] * v[i + 2]));
    }
    bottom = lo;
    top = hi;
    reach = r;
  }

  final Float32List v;
  final Uint32List f;
  late final double top, bottom;
  late final double reach; // farthest point from the vertical axis
  double get height => top - bottom;

  /// The printed hand used for testing, as a right hand with its palm at yaw [palmYaw].
  static const palmYaw = -0.95;
  static Future<FacetMesh>? _hand;
  static Future<FacetMesh> hand() => _hand ??= rootBundle.load('assets/models/hand.bin').then((d) {
        final nv = d.getUint32(0, Endian.little), nf = d.getUint32(4, Endian.little);
        final v = Float32List(nv * 3), f = Uint32List(nf * 3);
        for (var i = 0; i < v.length; i++) {
          v[i] = d.getFloat32(8 + 4 * i, Endian.little);
        }
        for (var i = 0; i < f.length; i++) {
          f[i] = d.getUint16(8 + 12 * nv + 2 * i, Endian.little);
        }
        return FacetMesh(v, f);
      });

  /// The other hand.
  FacetMesh mirrored() {
    final w = Float32List.fromList(v), g = Uint32List.fromList(f);
    for (var i = 0; i < w.length; i += 3) {
      w[i] = -w[i];
    }
    for (var i = 0; i < g.length; i += 3) {
      final t = g[i];
      g[i] = g[i + 1];
      g[i + 1] = t;
    }
    return FacetMesh(w, g);
  }

  /// The cut at height [y]: for every triangle it crosses, the two ends (x, z) and the triangle's number.
  List<(double, double, double, double, int)> cut(double y) {
    final out = <(double, double, double, double, int)>[];
    for (var t = 0; t < f.length; t += 3) {
      final p = <double>[];
      for (var k = 0; k < 3; k++) {
        final a = f[t + k] * 3, b = f[t + (k + 1) % 3] * 3;
        final ya = v[a + 1], yb = v[b + 1];
        if ((ya < y) == (yb < y)) continue;
        final u = (y - ya) / (yb - ya);
        p.addAll([v[a] + u * (v[b] - v[a]), v[a + 2] + u * (v[b + 2] - v[a + 2])]);
      }
      if (p.length == 4) out.add((p[0], p[1], p[2], p[3], t ~/ 3));
    }
    return out;
  }

  /// A tape measure round the limb at height [y], mm (0 off the model).
  double girth(double y) {
    final p = [for (final (a, b, c, d, _) in cut(y)) ...[(a, b), (c, d)]]
      ..sort((a, b) => a.$1 != b.$1 ? a.$1.compareTo(b.$1) : a.$2.compareTo(b.$2));
    if (p.length < 3) return 0;
    double cross((double, double) o, (double, double) a, (double, double) b) =>
        (a.$1 - o.$1) * (b.$2 - o.$2) - (a.$2 - o.$2) * (b.$1 - o.$1);
    List<(double, double)> half(Iterable<(double, double)> q) {
      final h = <(double, double)>[];
      for (final r in q) {
        while (h.length > 1 && cross(h[h.length - 2], h.last, r) <= 0) {
          h.removeLast();
        }
        h.add(r);
      }
      return h..removeLast();
    }

    final h = [...half(p), ...half(p.reversed)];
    var s = 0.0;
    for (var i = 0; i < h.length; i++) {
      final a = h[i], b = h[(i + 1) % h.length];
      s += math.sqrt(math.pow(a.$1 - b.$1, 2) + math.pow(a.$2 - b.$2, 2));
    }
    return s;
  }

  /// A finished scan's own model (the server's limb.glb) made light enough to turn under a finger: fingers up.
  /// [stations]: (distance from the fingertips, girth) in mm, to tell which end is the hand.
  static Future<FacetMesh> fromGlb(Uint8List glb, List<(double, double)> stations) =>
      compute(_fromGlb, (glb, stations));
}

FacetMesh _fromGlb((Uint8List, List<(double, double)>) arg) {
  final (glb, stations) = arg;
  final d = ByteData.sublistView(glb);
  if (d.getUint32(0, Endian.little) != 0x46546C67) throw const FormatException('not a GLB file');
  final n = d.getUint32(12, Endian.little);
  final j = jsonDecode(utf8.decode(Uint8List.sublistView(glb, 20, 20 + n))) as Map<String, dynamic>;
  final bin = 20 + n + 8;
  final prim = ((j['meshes'] as List).first as Map)['primitives'][0] as Map;
  (int, int, int) accessor(int i) {
    final a = (j['accessors'] as List)[i] as Map, b = (j['bufferViews'] as List)[a['bufferView'] as int] as Map;
    return (bin + ((b['byteOffset'] as int?) ?? 0) + ((a['byteOffset'] as int?) ?? 0), a['count'] as int, a['componentType'] as int);
  }

  final (po, pn, _) = accessor((prim['attributes'] as Map)['POSITION'] as int);
  final (io, ic, it) = accessor(prim['indices'] as int);
  final p = Float64List(pn * 3);
  for (var i = 0; i < p.length; i++) {
    p[i] = d.getFloat32(po + 4 * i, Endian.little);
  }
  int index(int i) => it == 5125 ? d.getUint32(io + 4 * i, Endian.little) : d.getUint16(io + 2 * i, Endian.little);

  // the limb's own axes: along it, across it, and through it
  final m = [0.0, 0.0, 0.0];
  for (var i = 0; i < p.length; i++) {
    m[i % 3] += p[i] / pn;
  }
  final c = List.filled(9, 0.0);
  for (var i = 0; i < p.length; i += 3) {
    for (var a = 0; a < 3; a++) {
      for (var b = 0; b < 3; b++) {
        c[3 * a + b] += (p[i + a] - m[a]) * (p[i + b] - m[b]) / pn;
      }
    }
  }
  double dot(List<double> a, List<double> b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  List<double> unit(List<double> a) => [for (final q in a) q / math.sqrt(dot(a, a))];
  List<double> cross(List<double> a, List<double> b) =>
      [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  List<double> widest(List<double>? not) {
    var x = unit(not == null ? [0.3, 0.5, 0.8] : cross(not, not[0].abs() < 0.8 ? [1, 0, 0] : [0, 1, 0]));
    for (var k = 0; k < 80; k++) {
      var y = [for (var a = 0; a < 3; a++) c[3 * a] * x[0] + c[3 * a + 1] * x[1] + c[3 * a + 2] * x[2]];
      if (not != null) {
        final q = dot(y, not);
        y = [for (var a = 0; a < 3; a++) y[a] - q * not[a]];
      }
      x = unit(y);
    }
    return x;
  }

  final up = widest(null), side = widest(up), front = cross(side, up);

  // made light: seeds picked among the model's own points at least [gap] apart, every point joined to its nearest
  // seed. The gap gives about 2600 triangles whatever the limb's size
  var area = 0.0;
  for (var i = 0; i < ic; i += 3) {
    final a = index(i) * 3, b = index(i + 1) * 3, e = index(i + 2) * 3;
    final x = cross([p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]], [p[e] - p[a], p[e + 1] - p[a + 1], p[e + 2] - p[a + 2]]);
    area += math.sqrt(dot(x, x)) / 2;
  }
  final gap = math.sqrt(1.1 * area / 1300);
  final q = Float64List(pn * 3); // the points along the limb's own axes
  for (var i = 0; i < pn; i++) {
    final w = [p[3 * i] - m[0], p[3 * i + 1] - m[1], p[3 * i + 2] - m[2]];
    q[3 * i] = dot(w, side);
    q[3 * i + 1] = dot(w, up);
    q[3 * i + 2] = dot(w, front);
  }
  final seeds = <int>[];
  final near = <int, List<int>>{}; // seeds by [gap]-sized cell
  int cell(int x, int y, int z) => (x + 512) | (y + 512) << 10 | (z + 512) << 20;
  (int, double) nearest(int i) {
    final cx = (q[3 * i] / gap).floor(), cy = (q[3 * i + 1] / gap).floor(), cz = (q[3 * i + 2] / gap).floor();
    var best = -1, d2 = gap * gap;
    for (var x = cx - 1; x <= cx + 1; x++) {
      for (var y = cy - 1; y <= cy + 1; y++) {
        for (var z = cz - 1; z <= cz + 1; z++) {
          for (final k in near[cell(x, y, z)] ?? const <int>[]) {
            final s = 3 * seeds[k];
            final dx = q[s] - q[3 * i], dy = q[s + 1] - q[3 * i + 1], dz = q[s + 2] - q[3 * i + 2];
            final e = dx * dx + dy * dy + dz * dz;
            if (e < d2) {
              d2 = e;
              best = k;
            }
          }
        }
      }
    }
    return (best, d2);
  }

  for (final i in List.generate(pn, (i) => i)..shuffle(math.Random(1))) {
    if (nearest(i).$1 >= 0) continue;
    near.putIfAbsent(cell((q[3 * i] / gap).floor(), (q[3 * i + 1] / gap).floor(), (q[3 * i + 2] / gap).floor()), () => []).add(seeds.length);
    seeds.add(i);
  }
  final of = Uint32List(pn);
  for (var i = 0; i < pn; i++) {
    of[i] = nearest(i).$1;
  }
  final v = Float32List(seeds.length * 3);
  final lo = [double.infinity, double.infinity, double.infinity], hi = [for (final q in lo) -q];
  for (var i = 0; i < v.length; i++) {
    v[i] = q[3 * seeds[i ~/ 3] + i % 3];
    lo[i % 3] = math.min(lo[i % 3], v[i]);
    hi[i % 3] = math.max(hi[i % 3], v[i]);
  }
  for (var i = 0; i < v.length; i++) {
    v[i] -= (lo[i % 3] + hi[i % 3]) / 2;
  }
  final f = <int>[];
  final seen = <int>{};
  for (var i = 0; i < ic; i += 3) {
    final a = of[index(i)], b = of[index(i + 1)], e = of[index(i + 2)];
    if (a == b || b == e || a == e) continue;
    final s = [a, b, e]..sort();
    if (seen.add(s[0] | s[1] << 20 | s[2] << 40)) f.addAll([a, b, e]);
  }
  final mesh = FacetMesh(v, Uint32List.fromList(f));

  // which end is the hand: the one from which the measured girths are found at their distances
  double miss(bool topIsHand) {
    var e = 0.0;
    for (final (s, g) in stations) {
      e += (mesh.girth(topIsHand ? mesh.top - s : mesh.bottom + s) - g).abs();
    }
    return e;
  }

  if (miss(true) <= miss(false)) return mesh;
  for (var i = 0; i < v.length; i += 3) {
    // half a turn about z: the other end up, still the same hand
    v[i] = -v[i];
    v[i + 1] = -v[i + 1];
  }
  return FacetMesh(v, mesh.f);
}
