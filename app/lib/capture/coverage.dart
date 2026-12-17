import 'dart:math' as math;
import 'dart:ui' show Size;

import 'ar_math.dart';
import 'arm_model.dart' show ArmCylinder;
import 'guidance.dart' show Vec3;

/// Which parts of the arm's surface the photos have seen, and where the phone should go for the rest.
///
/// The arm is the fixed cylinder placed at the start (elbow end a -> fingertips b), cut into patches around it and
/// along it. A photo sees a patch when the patch is in the frame and faces the camera (its outward normal within
/// ~70 degrees of the direction to the camera). A patch is "covered" when two or more photos saw it, well enough in
/// total. Parts no photo looks at are built from the outlines alone and bulge (+1.9 mm on the 17 % of a forearm no
/// photo saw, against a Structure Sensor scan, 9 Nov): this map lets the app ask for them while the patient is there.
class ArmCoverage {
  ArmCoverage(this.arm, {this.around = 24, this.along = 12}) {
    final u = _unit(_sub(arm.b, arm.a));
    // a frame around the axis: e1 as horizontal as possible (the arm is usually upright), e2 = u x e1
    var e1 = _cross([0, 1, 0], u);
    if (_len(e1) < 0.3) e1 = _cross([1, 0, 0], u);
    e1 = _unit(e1);
    final e2 = _unit(_cross(u, e1));
    _u = u;
    _e1 = e1;
    _e2 = e2;
    score = List.filled(around * along, 0.0);
    count = List.filled(around * along, 0);
  }

  final ArmCylinder arm;
  final int around, along;
  late final Vec3 _u, _e1, _e2;
  late List<double> score;
  late List<int> count;

  /// The part of the arm that counts: from [from] (share of the axis from the elbow end) to the fingertips. The elbow
  /// end is often out of the frame on purpose (the hand must be big on screen) and is not needed for a forearm cast.
  static const from = 0.15;

  /// Facing: cos of the angle between the patch's outward normal and the direction to the camera (60 degrees: seen
  /// more obliquely, skin shows too little to place or colour it).
  static const minCos = 0.5;

  /// A patch is covered with 2+ photos and this much facing in total (e.g. two photos at ~50 degrees).
  static const enough = 1.2;

  int index(int j, int i) => j * around + i; // j along (0 = elbow end), i around

  double tAt(int j) => (j + 0.5) / along;
  double thetaAt(int i) => (i + 0.5) / around * 2 * math.pi;

  Vec3 normal(double theta) => _add(_scale(_e1, math.cos(theta)), _scale(_e2, math.sin(theta)));

  /// A point on the cylinder's surface: share [t] along the axis, angle [theta] around it.
  Vec3 point(double t, double theta, [double grow = 1.0]) => _add(arm.at(t), _scale(normal(theta), arm.r * grow));

  Vec3 centre(int j, int i) => point(tAt(j), thetaAt(i));

  bool counts(int j) => tAt(j) >= from;

  bool covered(int j, int i) => count[index(j, i)] >= 2 && score[index(j, i)] >= enough;

  /// How much of the arm that counts is covered, 0..1.
  double get share {
    var n = 0, c = 0;
    for (var j = 0; j < along; j++) {
      if (!counts(j)) continue;
      for (var i = 0; i < around; i++) {
        n++;
        if (covered(j, i)) c++;
      }
    }
    return n == 0 ? 0 : c / n;
  }

  /// How strongly a camera at [cam] sees patch (j, i): its facing cos, or 0 when it does not see it. [inFrame] says
  /// whether a world point is inside the photo.
  double sees(int j, int i, Vec3 cam, bool Function(Vec3 p) inFrame) {
    final th = thetaAt(i);
    final p = point(tAt(j), th);
    final to = _sub(cam, p);
    final d = _len(to);
    if (d < 0.05) return 0;
    final c = _dot(normal(th), to) / d;
    if (c < minCos) return 0;
    return inFrame(p) ? c : 0;
  }

  /// A photo taken from [cam] with the preview's world -> clip matrix [vp]: the patches it saw.
  void addPhoto(Vec3 cam, List<double> vp) {
    bool inFrame(Vec3 p) {
      final q = project(vp, p, const Size(1, 1));
      return q != null && q.dx > 0.02 && q.dx < 0.98 && q.dy > 0.02 && q.dy < 0.98;
    }

    for (var j = 0; j < along; j++) {
      for (var i = 0; i < around; i++) {
        final c = sees(j, i, cam, inFrame);
        if (c > 0) {
          score[index(j, i)] += c;
          count[index(j, i)]++;
        }
      }
    }
  }

  /// How many patches that count and are not covered yet a photo from here would see: the reason to take it.
  int gain(Vec3 cam, List<double> vp) {
    bool inFrame(Vec3 p) {
      final q = project(vp, p, const Size(1, 1));
      return q != null && q.dx > 0.02 && q.dx < 0.98 && q.dy > 0.02 && q.dy < 0.98;
    }

    var g = 0;
    for (var j = 0; j < along; j++) {
      if (!counts(j)) continue;
      for (var i = 0; i < around; i++) {
        if (!covered(j, i) && sees(j, i, cam, inFrame) >= 0.55) g++;
      }
    }
    return g;
  }

  /// Where to take the next photos from, among places the user can stand: the walk's own directions (azimuths it
  /// already took photos from: never round to the patient's head), at heights from well below the hand (looking up)
  /// to well above. The phone looks at the arm's middle from [dist] metres. Null when no such place would cover
  /// enough of what is missing (it cannot be reached: the result marks it as estimated).
  GapTarget? nextTarget(List<double> walkAz, double nowAz, double nowEl, {double dist = 0.38, int minGain = 4}) {
    if (walkAz.isEmpty) return null;
    // the walk's directions, every 10 degrees
    final azs = <double>[];
    for (final a in walkAz) {
      if (!azs.any((b) => _angDiff(a, b).abs() < 10)) azs.add(a);
    }
    final mid = arm.at(0.6); // the wrist and hand matter most for the cast: aim there
    GapTarget? best;
    for (final az in azs) {
      for (var el = -35.0; el <= 55.0; el += 15) {
        final look = lookDir(az, el);
        final cam = _sub(mid, _scale(look, dist));
        // in frame: within ~24 degrees of the line of sight (the portrait preview's narrower half-angle)
        bool inFrame(Vec3 p) {
          final v = _sub(p, cam);
          final c = _dot(_unit(v), look);
          return c > math.cos(24 * math.pi / 180);
        }

        var g = 0;
        final cells = <(int, int)>[];
        for (var j = 0; j < along; j++) {
          if (!counts(j)) continue;
          for (var i = 0; i < around; i++) {
            if (!covered(j, i) && sees(j, i, cam, inFrame) >= 0.55) {
              g++;
              cells.add((j, i));
            }
          }
        }
        if (g < minGain) continue;
        // the most gain; between near-equals, the nearest to where the phone is now
        final cost = _angDiff(az, nowAz).abs() / 60 + (el - nowEl).abs() / 45;
        final value = g - 2.0 * cost;
        if (best == null || value > best.value) best = GapTarget(az, el, g, cells, value);
      }
    }
    return best;
  }

  /// The direction the phone looks along (from the phone to the hand) for a walk azimuth and height, the inverse of
  /// the capture screen's az = atan2(-look.x, -look.z), el = asin(-look.y).
  static Vec3 lookDir(double azDeg, double elDeg) {
    final az = azDeg * math.pi / 180, el = elDeg * math.pi / 180;
    return [-math.sin(az) * math.cos(el), -math.sin(el), -math.cos(az) * math.cos(el)];
  }

  /// Where on the arm a set of patches lies, in words: 'the fingers', 'the hand', 'the wrist', 'the forearm'.
  String partOf(List<(int, int)> cells) {
    if (cells.isEmpty) return 'the hand';
    final t = cells.map((c) => tAt(c.$1)).reduce((a, b) => a + b) / cells.length;
    return t > 0.82 ? 'the fingers' : t > 0.62 ? 'the hand' : t > 0.45 ? 'the wrist' : 'the forearm';
  }
}

class GapTarget {
  GapTarget(this.az, this.el, this.gain, this.cells, this.value);
  final double az, el; // where to stand (walk azimuth) and how high (degrees above the hand)
  final int gain; // patches it would cover
  final List<(int, int)> cells;
  final double value;
}

double _angDiff(double a, double b) => ((a - b + 540) % 360) - 180;

Vec3 _add(Vec3 a, Vec3 b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
Vec3 _sub(Vec3 a, Vec3 b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
Vec3 _scale(Vec3 a, double k) => [a[0] * k, a[1] * k, a[2] * k];
double _dot(Vec3 a, Vec3 b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
double _len(Vec3 a) => math.sqrt(_dot(a, a));
Vec3 _unit(Vec3 a) {
  final n = _len(a);
  return n < 1e-9 ? [0, 0, 0] : [a[0] / n, a[1] / n, a[2] / n];
}

Vec3 _cross(Vec3 a, Vec3 b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
