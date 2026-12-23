import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:webview_flutter/webview_flutter.dart';

import '../api/limbscan_api.dart';
import '../brand/facet_mesh.dart';
import '../brand/facets.dart';
import '../brand/spentys.dart';
import '../theme.dart';
import '../widgets/ui.dart';

/// Processing progress (the hand built up triangle by triangle), then the scanned limb itself with its measurements.
class ResultScreen extends StatefulWidget {
  const ResultScreen({super.key, required this.api, required this.scanId, this.name});
  final LimbScanApi api;
  final String scanId;
  final String? name;

  @override
  State<ResultScreen> createState() => _ResultScreenState();
}

/// Server pipeline stages and the progress value at which each one starts.
const _stages = [
  (0.0, 'Receiving the photos'),
  (0.05, 'Finding the arm in each photo'),
  (0.12, 'Matching the photos'),
  (0.25, 'Working out where you stood'),
  (0.35, 'Measuring the real size'),
  (0.45, 'Building the surface'),
  (0.9, 'Measuring the girths'),
];

class _ResultScreenState extends State<ResultScreen> {
  ScanStatus? _status;
  Timer? _timer;
  final _started = DateTime.now();

  @override
  void initState() {
    super.initState();
    _poll();
    // every half second: the result shows up within ~0.25 s of the server finishing instead of ~1 s (22 Dec)
    _timer = Timer.periodic(const Duration(milliseconds: 500), (_) => _poll());
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  bool _asking = false; // one question at a time: a late answer must not undo a newer one (e.g. 'done')

  Future<void> _poll() async {
    if (_asking) return;
    _asking = true;
    try {
      final s = await widget.api.status(widget.scanId);
      if (!mounted) return;
      setState(() => _status = s);
      if (s.done || s.failed) _timer?.cancel();
    } catch (_) {/* keep polling */} finally {
      _asking = false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = _status;
    return Scaffold(
      appBar: AppBar(title: Text(widget.name ?? 'Scan')),
      body: SafeArea(
        child: AnimatedSwitcher(
          duration: const Duration(milliseconds: 300),
          child: s == null
              ? const Center(child: SpentysLoader(height: 56))
              : s.stage == 'capturing'
                  ? _notSent(s)
                  : s.done
                      ? _Results(s, api: widget.api, scanId: widget.scanId)
                      : s.failed
                          ? _failed(s)
                          : _processing(s),
        ),
      ),
    );
  }

  Widget _processing(ScanStatus s) {
    final t = Theme.of(context).textTheme;
    final current = math.max(0, _stages.lastIndexWhere((st) => s.progress >= st.$1));
    final secs = DateTime.now().difference(_started).inSeconds;
    return ListView(key: const ValueKey('proc'), padding: const EdgeInsets.fromLTRB(14, 4, 14, 20), children: [
      Container(
        height: 400,
        clipBehavior: Clip.antiAlias,
        decoration: BoxDecoration(color: C.deep, borderRadius: BorderRadius.circular(32)),
        child: Stack(fit: StackFit.expand, children: [
          const GridBackdrop(),
          TweenAnimationBuilder<double>(
            tween: Tween(end: s.progress.clamp(0.03, 1.0)),
            duration: const Duration(milliseconds: 900),
            curve: Curves.easeInOut,
            builder: (_, v, _) => Padding(
              padding: const EdgeInsets.fromLTRB(0, 22, 0, 22),
              child: FacetHand(built: v, centre: const Alignment(0.25, 0)),
            ),
          ),
          Positioned(
            left: 22,
            bottom: 16,
            child: Text.rich(
              TextSpan(children: [
                TextSpan(text: '${(s.progress * 100).round()}'),
                TextSpan(text: ' %', style: display(24, color: C.ice)),
              ]),
              style: display(64, color: Colors.white, height: 1),
            ),
          ),
        ]),
      ),
      const SizedBox(height: 22),
      Padding(
        padding: const EdgeInsets.symmetric(horizontal: 8),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text(_stages[current].$2, style: t.headlineSmall),
          const SizedBox(height: 14),
          Row(children: [
            for (var i = 0; i < _stages.length; i++)
              Expanded(
                child: AnimatedContainer(
                  duration: const Duration(milliseconds: 300),
                  height: 6,
                  margin: EdgeInsets.only(right: i + 1 == _stages.length ? 0 : 5),
                  decoration: BoxDecoration(
                      color: i < current ? C.sky : (i == current ? C.primary : C.line), borderRadius: BorderRadius.circular(3)),
                ),
              ),
          ]),
          const SizedBox(height: 14),
          Text('${s.photos} photos, ${secs < 60 ? '$secs s' : '${secs ~/ 60} min ${secs % 60} s'} so far. Usually a few minutes.',
              style: t.bodyMedium),
          const SizedBox(height: 4),
          Text('You can leave this screen, the work goes on without it.', style: t.bodyMedium),
        ]),
      ),
    ]);
  }

  /// One thing to say in the middle of the screen, and what to do about it.
  Widget _message(String key, Mood mood, IconData icon, String title, List<String> text, Widget button) {
    final t = Theme.of(context).textTheme;
    final (colour, fill, _) = moodColours(mood);
    return Center(
      key: ValueKey(key),
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(26),
        child: Column(children: [
          IconTile(icon, size: 84, colour: colour, fill: fill),
          const SizedBox(height: 22),
          Text(title, style: t.headlineSmall, textAlign: TextAlign.center),
          for (final p in text) ...[
            const SizedBox(height: 10),
            Text(p, style: t.bodyLarge?.copyWith(color: C.muted), textAlign: TextAlign.center),
          ],
          const SizedBox(height: 28),
          button,
        ]),
      ),
    );
  }

  /// Photos are on the server but processing was never started (app closed, network drop at the end).
  Widget _notSent(ScanStatus s) => _message('notsent', Mood.info, Icons.cloud_done_rounded, '${s.photos} photos on the server',
      ['This scan was not processed yet.'],
      FilledButton(
        onPressed: s.photos < 10
            ? null
            : () async {
                try {
                  await widget.api.start(widget.scanId);
                  _timer?.cancel();
                  _timer = Timer.periodic(const Duration(milliseconds: 500), (_) => _poll());
                  _poll();
                } catch (_) {
                  if (mounted) {
                    ScaffoldMessenger.of(context)
                        .showSnackBar(const SnackBar(content: Text('The server is not answering. Try again.')));
                  }
                }
              },
        child: const Text('Build the 3D model'),
      ));

  Widget _failed(ScanStatus s) => _message('fail', Mood.bad, Icons.priority_high_rounded, 'This scan could not be measured', [
        s.error ?? 'Processing failed.',
        'Usually the arm moved, or one side was missed. Scan again, a little slower and all the way round.',
      ], FilledButton(onPressed: () => Navigator.pop(context), child: const Text('Back to your scans')));
}

/// The places the server measures, from the fingers up the arm.
const _places = [
  ('hand_max', 'Hand'),
  ('wrist', 'Wrist'),
  ('wrist_plus_50', '5 cm up'),
  ('wrist_plus_100', '10 cm up'),
  ('wrist_plus_150', '15 cm up'),
];

class _Results extends StatefulWidget {
  const _Results(this.s, {required this.api, required this.scanId});
  final ScanStatus s;
  final LimbScanApi api;
  final String scanId;

  @override
  State<_Results> createState() => _ResultsState();
}

class _ResultsState extends State<_Results> {
  FacetMesh? _mesh;
  bool _noMesh = false;
  String _at = 'wrist';

  ScanStatus get s => widget.s;
  Map<String, dynamic>? get _lm => s.measurements?['landmarks'] as Map<String, dynamic>?;
  double? _far(String k) => ((_lm?[k] as Map?)?['s_mm'] as num?)?.toDouble();
  double? _girth(String k) => s.value('${k}_girth_mm');

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final stations = [
        for (final (k, _) in _places)
          if (_far(k) != null && _girth(k) != null) (_far(k)!, _girth(k)!),
      ];
      final m = await FacetMesh.fromGlb(await widget.api.model(widget.scanId), stations);
      if (mounted) setState(() => _mesh = m);
    } catch (_) {
      if (mounted) setState(() => _noMesh = true);
    }
  }

  void _open3d() => Navigator.of(context)
      .push(MaterialPageRoute(builder: (_) => _ModelPage(url: widget.api.resultPageUrl(widget.scanId))));

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme;
    final scale = s.value('scale_check_pct');
    final cov = s.value('data_coverage_pct');
    final profile = ((s.measurements?['profile'] as List?) ?? const [])
        .map((e) => (((e as Map)['s_mm'] as num).toDouble(), (e['girth_mm'] as num).toDouble()))
        .toList();
    // single cuts between the fingers can read several times too much: the middle one of five neighbours, as the
    // server does for its own landmarks
    final smooth = [
      for (final (i, (x, _)) in profile.indexed)
        (x, _middle([for (var k = math.max(0, i - 2); k <= math.min(profile.length - 1, i + 2); k++) profile[k].$2])),
    ];
    final places = [for (final p in _places) if (_girth(p.$1) != null) p];
    return ListView(key: const ValueKey('res'), padding: const EdgeInsets.fromLTRB(14, 4, 14, 24), children: [
      _model(),
      const SizedBox(height: 12),
      if (s.warning != null) ...[
        Note(
          mood: Mood.warn,
          icon: Icons.warning_amber_rounded,
          title: 'Size not reliable: scan again',
          text: switch (s.warning!['kind']) {
            'moved' => 'The arm moved while the phone slid left and right, so the girths can be a few percent off. Scan again '
                'and keep the arm still for those few seconds. A small movement later, during the walk, does no harm.',
            'overlap' => 'Two neighbouring photos of this quick scan show too little of the same arm to be matched, so the '
                'size between them rests on the phone alone. Scan again with the whole hand and forearm in view at every '
                'dot, or use a full scan.',
            _ => "The phone's tracking lost its place during this scan. Scans like this came out 4 to 11 % wrong in size in "
                'four of six cases. Keep the phone pointed at the arm and the room from the moment the hand is found '
                'until the last dot, and scan again.',
          },
        ),
        const SizedBox(height: 12),
      ],
      if (s.summary?['elbow'] == false) ...[
        const Note(
          mood: Mood.warn,
          icon: Icons.warning_amber_rounded,
          title: 'The model ends below the elbow',
          text: 'Too little of the upper arm was in the photos. For a model with the elbow: sleeve up to the shoulder, elbow in '
              'the air, and the second round with the phone low.',
        ),
        const SizedBox(height: 12),
      ],
      if ((s.value('elbow_seen_pct') ?? 100) < 85) ...[
        Note(
          mood: Mood.warn,
          icon: Icons.warning_amber_rounded,
          title: 'Part of the elbow is a guess',
          text: 'About ${(100 - s.value('elbow_seen_pct')!).round()} % of its skin, mostly the underside, was in no photo. '
              'Scan again and take the second round lower: phone below the elbow, looking up.',
        ),
        const SizedBox(height: 12),
      ],
      Panel(
        padding: const EdgeInsets.symmetric(vertical: 6),
        child: Column(children: [
          for (final (i, (k, label)) in places.indexed) ...[
            if (i > 0) const Divider(height: 1, thickness: 1, color: C.line, indent: 18, endIndent: 18),
            _PlaceRow(label: label, value: _girth(k)!, selected: k == _at, onTap: () => setState(() => _at = k)),
          ],
        ]),
      ),
      const SizedBox(height: 12),
      Row(children: [
        Expanded(child: _Figure('Forearm volume', s.value('volume_ml'), 'ml')),
        const SizedBox(width: 12),
        Expanded(child: _Figure('Scanned length', s.value('length_mm'), 'mm')),
      ]),
      const SizedBox(height: 12),
      if (s.agreed != null && ((s.agreed!['scans'] as num?) ?? 1) > 1) ...[  // one scan is the result as it is
        _AgreedCard(s.agreed!),
        const SizedBox(height: 12),
      ],
      if (profile.length > 3) ...[
        Panel(
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('Girth along the arm', style: t.titleLarge),
            const SizedBox(height: 14),
            SizedBox(
              height: 190,
              child: CustomPaint(size: Size.infinite, painter: _ProfilePainter(smooth, _far(_at), _girth(_at))),
            ),
          ]),
        ),
        const SizedBox(height: 12),
      ],
      if (s.warning == null && (scale != null || cov != null))
        Padding(
          padding: const EdgeInsets.fromLTRB(4, 2, 4, 14),
          child: Wrap(spacing: 8, runSpacing: 8, children: [
            if (scale != null)
              Pill(scale.abs() < 1 ? 'Size checked' : 'Size check ${scale.toStringAsFixed(1)} % off',
                  mood: scale.abs() < 1 ? Mood.good : Mood.warn, icon: Icons.straighten_rounded),
            if (cov != null)
              Pill('${cov.round()} % of the limb seen', mood: cov >= 90 ? Mood.good : Mood.warn, icon: Icons.visibility_rounded),
          ]),
        ),
      FilledButton(onPressed: _open3d, child: const Text('Open the full 3D model')),
    ]);
  }

  /// The limb itself; the chosen place stands out on it and in large figures.
  Widget _model() {
    final m = _mesh, g = _girth(_at);
    final name = _places.firstWhere((p) => p.$1 == _at).$2;
    return Container(
      height: 430,
      clipBehavior: Clip.antiAlias,
      decoration: BoxDecoration(color: C.deep, borderRadius: BorderRadius.circular(32)),
      child: Stack(fit: StackFit.expand, children: [
        const GridBackdrop(),
        if (m != null)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 16),
            child: FacetLimb(mesh: m, bands: [
              for (final (k, _) in _places)
                if (_far(k) != null && _girth(k) != null) FacetBand(m.top - _far(k)!, strong: k == _at),
            ]),
          )
        else if (!_noMesh)
          const Center(child: SpentysLoader(height: 52, dark: true)),
        Positioned(
          left: 22,
          bottom: 18,
          child: IgnorePointer(
            child: MediaQuery.withClampedTextScaling(
              maxScaleFactor: 1.1,
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(name, style: display(21, color: C.ice)),
              const SizedBox(height: 2),
              CountUp(g, key: ValueKey(_at), decimals: 1,
                    style: display(math.min(48, MediaQuery.sizeOf(context).width * 0.117), color: Colors.white, height: 1.05)),
              Text('mm around', style: display(17, color: C.ice)),
            ])),
          ),
        ),
        if (_noMesh)
          const Positioned(
            left: 22,
            right: 22,
            top: 22,
            child: Text('The 3D view could not be loaded. The measurements are complete.',
                style: TextStyle(color: C.ice, fontSize: 14, height: 1.4)),
          ),
      ]),
    );
  }
}

class _PlaceRow extends StatelessWidget {
  const _PlaceRow({required this.label, required this.value, required this.selected, required this.onTap});
  final String label;
  final double value;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Semantics(
        button: true,
        selected: selected,
        child: InkWell(
          onTap: onTap,
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 14),
            child: Row(children: [
              AnimatedContainer(
                duration: const Duration(milliseconds: 200),
                width: selected ? 22 : 12,
                height: 5,
                decoration: BoxDecoration(color: selected ? C.primary : C.line, borderRadius: BorderRadius.circular(3)),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Text(label,
                    style: TextStyle(fontSize: 16, fontWeight: selected ? FontWeight.w600 : FontWeight.w500, color: C.text)),
              ),
              Text(value.toStringAsFixed(1), style: display(22, color: selected ? C.primary : C.text)),
              const SizedBox(width: 5),
              const Text('mm', style: TextStyle(fontSize: 13.5, color: C.faint)),
            ]),
          ),
        ),
      );
}

class _Figure extends StatelessWidget {
  const _Figure(this.label, this.value, this.unit);
  final String label;
  final double? value;
  final String unit;

  @override
  Widget build(BuildContext context) => Panel(
        padding: const EdgeInsets.fromLTRB(18, 15, 14, 15),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text(label, style: Theme.of(context).textTheme.bodyMedium, maxLines: 1, overflow: TextOverflow.ellipsis),
          const SizedBox(height: 4),
          Row(crossAxisAlignment: CrossAxisAlignment.baseline, textBaseline: TextBaseline.alphabetic, children: [
            CountUp(value, decimals: 0, style: display(28)),
            const SizedBox(width: 5),
            Text(unit, style: const TextStyle(fontSize: 14, color: C.faint)),
          ]),
        ]),
      );
}

/// A number that counts up to its value when it appears.
class CountUp extends StatelessWidget {
  const CountUp(this.value, {super.key, this.decimals = 1, required this.style});
  final double? value;
  final int decimals;
  final TextStyle style;

  @override
  Widget build(BuildContext context) => value == null
      ? Text('–', style: style)
      : TweenAnimationBuilder<double>(
          tween: Tween(begin: value! * 0.8, end: value!),
          duration: const Duration(milliseconds: 700),
          curve: Curves.easeOutCubic,
          builder: (_, v, _) => Text(v.toStringAsFixed(decimals), style: style),
        );
}

double _middle(List<double> v) => (v..sort())[v.length ~/ 2];

/// Girth (mm) against the distance from the fingertips, with the chosen place marked.
class _ProfilePainter extends CustomPainter {
  _ProfilePainter(this.pts, this.at, this.girth);
  final List<(double, double)> pts;
  final double? at, girth;

  @override
  void paint(Canvas canvas, Size size) {
    final xs = pts.map((p) => p.$1), ys = pts.map((p) => p.$2);
    final x0 = xs.reduce(math.min), x1 = xs.reduce(math.max);
    // round steps for the scale
    final lo = ys.reduce(math.min), hi = ys.reduce(math.max);
    final step = [10.0, 20.0, 25.0, 50.0, 100.0, 200.0].firstWhere((s) => (hi - lo) / s <= 3.5, orElse: () => 500);
    final y0 = (lo / step).floor() * step, y1 = (hi / step).ceil() * step;
    const left = 36.0, bottom = 24.0, top = 6.0;
    final base = size.height - bottom;
    Offset map(double x, double y) =>
        Offset(left + (x - x0) / (x1 - x0) * (size.width - left - 6), top + (base - top) * (1 - (y - y0) / (y1 - y0)));
    const small = TextStyle(fontFamily: kText, color: C.faint, fontSize: 12);
    for (var y = y0; y <= y1 + 1e-6; y += step) {
      final p = map(x0, y);
      canvas.drawLine(p, Offset(size.width, p.dy), Paint()..color = C.line);
      _text(canvas, '${y.round()}', Offset(0, p.dy), small);
    }
    final line = Path(), area = Path()..moveTo(map(x0, y0).dx, base);
    for (final (i, (x, y)) in pts.indexed) {
      final p = map(x, y);
      i == 0 ? line.moveTo(p.dx, p.dy) : line.lineTo(p.dx, p.dy);
      area.lineTo(p.dx, p.dy);
    }
    area
      ..lineTo(map(x1, y0).dx, base)
      ..close();
    canvas.drawPath(area, Paint()..color = C.frost);
    canvas.drawPath(line, Paint()
      ..color = C.blue
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.6
      ..strokeJoin = StrokeJoin.round
      ..strokeCap = StrokeCap.round);
    if (at != null && girth != null) {
      final p = map(at!, girth!.clamp(y0, y1));
      canvas.drawLine(Offset(p.dx, base), p, Paint()..color = C.primary..strokeWidth = 2);
      canvas.drawCircle(p, 7, Paint()..color = Colors.white);
      canvas.drawCircle(p, 5, Paint()..color = C.primary);
    }
    _text(canvas, 'fingertips', Offset(left, size.height - 7), small);
    _text(canvas, 'up the arm', Offset(size.width - 6, size.height - 7), small, end: true);
  }

  void _text(Canvas c, String s, Offset o, TextStyle st, {bool end = false}) {
    final tp = TextPainter(text: TextSpan(text: s, style: st), textDirection: TextDirection.ltr)..layout();
    tp.paint(c, Offset(end ? o.dx - tp.width : o.dx, o.dy - tp.height / 2));
  }

  @override
  bool shouldRepaint(covariant _ProfilePainter o) => o.pts != pts || o.at != at;
}

/// The server's own 3D page (model, photos, files to download), in the app's colours.
class _ModelPage extends StatefulWidget {
  const _ModelPage({required this.url});
  final String url;

  @override
  State<_ModelPage> createState() => _ModelPageState();
}

class _ModelPageState extends State<_ModelPage> {
  bool _ready = false;

  static const _dress = '''
(() => {
  const s = document.createElement('style');
  s.textContent = `:root{--bg:#fafbfc;--card:#fff;--line:#d8e5ef;--fg:#223750;--mut:#40546c;--acc:#e6337c;--ok:#027a48;--warn:#8a5500;--bad:#b42318}
    body{font-family:system-ui,sans-serif} header{display:none!important}
    .card{border-radius:24px} button,.btn{border-radius:16px} button.sec,.btn.sec{background:#eff5fa}
    .pill,.bar{background:#eff5fa} .stat{background:#fafbfc;border-radius:16px} #viewer{border-radius:20px}
    .vbar button{background:#eff5fa;color:#223750} .vbar button.on{color:#fff} .vhint{color:#acceee}`;
  document.head.appendChild(s);
})()''';

  late final WebViewController _web = WebViewController()
    ..setJavaScriptMode(JavaScriptMode.unrestricted)
    ..setBackgroundColor(C.bg)
    ..setNavigationDelegate(NavigationDelegate(onPageFinished: (_) async {
      await _web.runJavaScript(_dress);
      if (mounted) setState(() => _ready = true);
    }))
    ..loadRequest(Uri.parse(widget.url));

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('3D model')),
        body: Stack(fit: StackFit.expand, children: [
          WebViewWidget(controller: _web),
          if (!_ready) const ColoredBox(color: C.bg, child: Center(child: SpentysLoader(height: 56))),
        ]),
      );
}

/// The size the scans of this arm agree on (the server's limbscan/agree.py), shown only when the arm was scanned more
/// than once: one scan is the normal result, a second is a check of it.
class _AgreedCard extends StatelessWidget {
  const _AgreedCard(this.a);
  final Map<String, dynamic> a;

  @override
  Widget build(BuildContext context) {
    final state = a['state'] as String?;
    final agrees = a['agrees'] != false;
    final off = (((a['factor'] as num?) ?? 1).toDouble() - 1) * 100;
    final offText = '${off >= 0 ? '+' : ''}${off.toStringAsFixed(1)} %';
    final girths = (a['girths'] as Map?) ?? const {};
    double? g(String k) => ((girths[k] as Map?)?['agreed_mm'] as num?)?.toDouble();
    final (mood, icon, title, body) = switch (state) {
      'agreed' => (
          agrees ? Mood.good : Mood.warn,
          agrees ? Icons.check_rounded : Icons.warning_amber_rounded,
          'Agreed size from ${a['agreeing']} scans',
          agrees
              ? 'This scan is $offText against it. For printing, take "STL at the agreed size" on the 3D page.'
              : 'This scan is $offText against it and is left out: the arm probably moved during the walk.',
        ),
      'disagree' => (
          Mood.warn,
          Icons.warning_amber_rounded,
          'The scans of this arm disagree',
          'They differ by more than 2 % and there are too few to tell which is right. Scan the same arm once more '
              'from the home screen.',
        ),
      _ => (Mood.info, Icons.info_outline_rounded, 'Size check', 'Waiting for the other scan of this arm.'),
    };
    return Note(
      mood: mood,
      icon: icon,
      title: title,
      text: body,
      action: state != 'agreed'
          ? null
          : Padding(
              padding: const EdgeInsets.only(top: 14),
              child: Wrap(spacing: 22, runSpacing: 10, children: [
                for (final (k, label) in _places)
                  if (g(k) != null)
                    Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text(label, style: const TextStyle(fontSize: 13, color: C.muted)),
                      Text('${g(k)!.toStringAsFixed(1)} mm', style: display(18)),
                    ]),
              ]),
            ),
    );
  }
}
