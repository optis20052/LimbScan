import 'dart:async';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:limb_capture/limb_capture.dart';
import 'package:path_provider/path_provider.dart';
import 'package:permission_handler/permission_handler.dart';

import '../api/limbscan_api.dart';
import '../brand/facets.dart';
import '../brand/spentys.dart';
import '../capture/walk_upload.dart';
import '../config.dart';
import '../theme.dart';
import '../util/ar_ready.dart';
import '../widgets/ui.dart';
import 'result_screen.dart';
import 'settings_screen.dart';
import 'setup_screen.dart';
import 'walk_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key, required this.config, this.api});
  final AppConfig config;
  final LimbScanApi? api; // (tests)

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  late LimbScanApi _api = widget.api ?? LimbScanApi(widget.config.serverUrl);
  List<ScanSummary>? _scans;
  bool? _online;
  late String _mode = widget.config.scanMode;
  final _scroll = ScrollController();
  bool _past = false; // the big button has scrolled away

  @override
  void initState() {
    super.initState();
    _scroll.addListener(() {
      final past = _scroll.offset > 480;
      if (past != _past) setState(() => _past = past);
    });
    _load();
    _sendCrashReport();
    if (widget.api == null) _resend();
    // the list again every few seconds while this screen is the one showing: a scan just sent must be in it for
    // "Scan the same arm again" (the list was only read when the setup screen closed, i.e. before the scan: the
    // button never showed, 12 Nov), and a scan being processed turns ready by itself
    _refresh = Timer.periodic(const Duration(seconds: 5), (_) {
      if (mounted && (ModalRoute.of(context)?.isCurrent ?? false)) _load();
    });
  }

  Timer? _refresh;

  @override
  void dispose() {
    _refresh?.cancel();
    _scroll.dispose();
    super.dispose();
  }

  /// If the last session crashed, send the native report to the server so it can be diagnosed.
  Future<void> _sendCrashReport() async {
    try {
      final r = await LimbCapture.lastCrash();
      if (r != null) await _api.reportCrash(r);
    } catch (_) {}
  }

  /// Walk-around scans whose sending did not get through (no network, app closed): sent now, processed like the others.
  Future<void> _resend() async {
    try {
      final base = (Platform.isAndroid ? await getExternalStorageDirectory() : null) ??
          await getApplicationDocumentsDirectory();
      final n = await WalkUpload.resend(Directory('${base.path}/walk'), _api);
      if (n > 0 && mounted) {
        _snack(n == 1 ? 'A scan that was still waiting has been sent.' : '$n scans that were still waiting have been sent.');
        _load();
      }
    } catch (_) {} // (still no network: the next time)
  }

  Future<void> _load() async {
    try {
      final s = await _api.listScans();
      // scans never sent (started, then left or discarded) are not shown: only what was sent for processing
      final sent = [for (final x in s) if (x.stage != 'capturing') x]..sort((a, b) => b.created.compareTo(a.created));
      if (mounted) setState(() { _scans = sent; _online = true; });
    } catch (e) {
      if (mounted) setState(() => _online = false);
      return;
    }
  }

  /// The arm scanned last, if that was within three hours: its group ("Scan the same arm again" adds a scan to it).
  String? get _again {
    final live = [for (final s in _scans ?? const <ScanSummary>[]) if (s.stage != 'failed') s];
    if (live.isEmpty) return null;
    final last = live.reduce((a, b) => a.created.isAfter(b.created) ? a : b);
    return DateTime.now().difference(last.created).inHours >= 3 ? null : last.group;
  }

  Future<bool> _ready() async {
    final blocked = await arBlocker();
    if (blocked != null) {
      _snack(blocked);
      return false;
    }
    if (!(await Permission.camera.request()).isGranted) {
      _snack('Camera permission is needed to scan.');
      return false;
    }
    return mounted;
  }

  Future<void> _open(Widget screen) async {
    await Navigator.of(context).push(MaterialPageRoute(builder: (_) => screen));
    if (mounted) _load();
  }

  Future<void> _start({String? group}) async {
    if (!await _ready()) return;
    // walk-around: size from the motion sensors, no AR tracking needed
    await _open(_mode == 'walk'
        ? WalkScreen(config: widget.config, group: group)
        : SetupScreen(config: widget.config, group: group));
  }

  Future<void> _settings() async {
    await Navigator.of(context).push(MaterialPageRoute(builder: (_) => SettingsScreen(config: widget.config)));
    if (!mounted) return;
    if (widget.api == null) _api = LimbScanApi(widget.config.serverUrl);
    setState(() {});
    _load();
  }

  void _snack(String m) => ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(m)));

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme;
    final scans = _scans ?? const <ScanSummary>[];
    // the list with a heading for every day
    final rows = <Object>[];
    String? day;
    for (final s in scans) {
      final d = _day(s.created);
      if (d != day) rows.add(day = d);
      rows.add(s);
    }
    const side = EdgeInsets.symmetric(horizontal: 20);
    return Scaffold(
      floatingActionButton: AnimatedScale(
        scale: _past ? 1 : 0,
        duration: const Duration(milliseconds: 220),
        curve: Curves.easeOutCubic,
        child: FloatingActionButton.extended(
          onPressed: _past ? _start : null,
          backgroundColor: C.primary,
          foregroundColor: Colors.white,
          elevation: 3,
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
          icon: const Icon(Icons.add_rounded),
          label: Text('New scan', style: display(17, color: Colors.white)),
        ),
      ),
      body: SafeArea(
        bottom: false,
        child: RefreshIndicator(
          onRefresh: _load,
          color: C.primary,
          child: CustomScrollView(controller: _scroll, physics: const AlwaysScrollableScrollPhysics(), slivers: [
            SliverPadding(
              padding: const EdgeInsets.fromLTRB(22, 10, 12, 10),
              sliver: SliverToBoxAdapter(
                child: Row(children: [
                  const SpentysLogo(height: 30),
                  const Spacer(),
                  IconButton(
                    onPressed: _settings,
                    tooltip: 'Settings',
                    icon: Badge(
                      isLabelVisible: _online == false,
                      backgroundColor: C.red,
                      smallSize: 10,
                      child: const Icon(Icons.tune_rounded, color: C.text),
                    ),
                  ),
                ]),
              ),
            ),
            SliverPadding(padding: const EdgeInsets.symmetric(horizontal: 14), sliver: SliverToBoxAdapter(child: _hero())),
            if (_again case final g?)
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(14, 12, 14, 0),
                sliver: SliverToBoxAdapter(
                  child: Panel(
                    padding: const EdgeInsets.all(14),
                    onTap: () => _start(group: g),
                    child: Row(children: [
                      const IconTile(Icons.replay_rounded),
                      const SizedBox(width: 14),
                      Expanded(
                        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                          Text('Scan the same arm again', style: t.titleMedium),
                          Text('Checks the size of your last scan', style: t.bodyMedium),
                        ]),
                      ),
                      const Icon(Icons.chevron_right_rounded, color: C.faint),
                    ]),
                  ),
                ),
              ),
            SliverPadding(
              padding: const EdgeInsets.fromLTRB(22, 30, 22, 4),
              sliver: SliverToBoxAdapter(
                child: Row(crossAxisAlignment: CrossAxisAlignment.baseline, textBaseline: TextBaseline.alphabetic, children: [
                  Expanded(child: Text('Your scans', style: t.headlineSmall)),
                  if (scans.isNotEmpty) Text('${scans.length}', style: display(20, color: C.faint)),
                ]),
              ),
            ),
            if (_online == false)
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(14, 10, 14, 6),
                sliver: SliverToBoxAdapter(
                  child: Note(
                    mood: Mood.warn,
                    icon: Icons.cloud_off_rounded,
                    title: 'The scan server is not answering',
                    text: 'Scans need it to become a 3D model. Check the internet connection, or the address in settings.',
                    action: TextButton(onPressed: _load, child: const Text('Try again')),
                  ),
                ),
              ),
            if (_scans == null && _online != false)
              const SliverToBoxAdapter(
                  child: Padding(padding: EdgeInsets.all(48), child: Center(child: SpentysLoader()))),
            if (_scans != null && scans.isEmpty)
              SliverPadding(
                padding: side,
                sliver: SliverToBoxAdapter(
                  child: Text('Nothing here yet. Your first scan shows up as soon as you send it.', style: t.bodyMedium),
                ),
              ),
            SliverList.builder(
              itemCount: rows.length,
              itemBuilder: (_, i) => switch (rows[i]) {
                final ScanSummary s => _ScanRow(s,
                    last: i + 1 == rows.length || rows[i + 1] is String,
                    onTap: () => _open(ResultScreen(api: _api, scanId: s.id, name: s.name))),
                final d => Padding(
                    padding: const EdgeInsets.fromLTRB(22, 18, 22, 4),
                    child: Text('$d', style: t.bodySmall?.copyWith(fontWeight: FontWeight.w600, color: C.faint)),
                  ),
              },
            ),
            SliverToBoxAdapter(child: SizedBox(height: 96 + MediaQuery.paddingOf(context).bottom)),
          ]),
        ),
      ),
    );
  }

  /// What the app does, shown instead of told: the hand turning while the measuring plane runs over it; then how to
  /// scan and the one button.
  Widget _hero() {
    final walk = _mode == 'walk';
    const soft = TextStyle(color: Color(0xFFC3D6E8), fontSize: 14.5, height: 1.4);
    return Container(
      clipBehavior: Clip.antiAlias,
      decoration: BoxDecoration(color: C.deep, borderRadius: BorderRadius.circular(32)),
      child: Stack(children: [
        const Positioned.fill(child: GridBackdrop(centre: Alignment(0.45, -0.35))),
        Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          SizedBox(
            height: 330,
            child: Stack(children: [
              const Positioned.fill(
                top: 16,
                child: FacetHand(sweep: true, centre: Alignment(0.48, 0.04), fill: 0.92),
              ),
              Positioned(
                left: 22,
                top: 24,
                child: IgnorePointer(
                  child: Text.rich(
                    TextSpan(children: [
                      const TextSpan(text: 'Hand and\nforearm,\n'),
                      const TextSpan(text: 'measured\nin 3D', style: TextStyle(color: C.rose)),
                    ]),
                    textScaler: MediaQuery.textScalerOf(context).clamp(maxScaleFactor: 1.1),
                    style: display(math.min(32, MediaQuery.sizeOf(context).width * 0.078), color: Colors.white, height: 1.06),
                  ),
                ),
              ),
            ]),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 10, 16, 16),
            child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
              Choice(
                dark: true,
                value: _mode,
                options: const [('guided', 'Guided'), ('walk', 'Walk-around')],
                onChanged: (m) {
                  setState(() => _mode = m);
                  widget.config.setScanMode(m);
                },
              ),
              Padding(
                padding: const EdgeInsets.fromLTRB(6, 12, 6, 14),
                child: AnimatedSwitcher(
                  duration: const Duration(milliseconds: 180),
                  child: Align(
                    key: ValueKey('$walk${widget.config.quickScan}'),
                    alignment: Alignment.centerLeft,
                    child: Text(
                      walk
                          ? 'Slide the phone left and right, then walk once around the limb. Works without the phone\'s AR tracking.'
                          : widget.config.quickScan
                              ? 'Quick scan is on: eight dots around the hand, one photo at each.'
                              : 'Follow the dots around the hand. Photos take themselves; the result is ready in a few minutes.',
                      style: soft,
                    ),
                  ),
                ),
              ),
              FilledButton(onPressed: _start, child: const Text('New scan')),
            ]),
          ),
        ]),
      ]),
    );
  }

  static const _months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

  static String _day(DateTime d) {
    final now = DateTime.now();
    final ago = DateTime(now.year, now.month, now.day).difference(DateTime(d.year, d.month, d.day)).inHours / 24;
    return switch (ago.round()) {
      0 => 'Today',
      1 => 'Yesterday',
      _ => '${d.day} ${_months[d.month - 1]}${d.year == now.year ? '' : ' ${d.year}'}',
    };
  }
}

class _ScanRow extends StatelessWidget {
  const _ScanRow(this.s, {required this.onTap, required this.last});
  final ScanSummary s;
  final VoidCallback onTap;
  final bool last;

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme;
    final done = s.stage == 'done', failed = s.stage == 'failed';
    // the size the scans of this arm agree on, once there are enough of them (else this scan's own)
    final a = s.agreed;
    final state = a?['state'] as String?;
    final agrees = a?['agrees'] != false;
    final wrist = (state == 'agreed' ? (a?['wrist_mm'] as num?)?.toDouble() : null) ?? s.wristGirth;
    final (note, mood) = switch (a) {
      _ when failed => ('Could not be measured', Mood.bad),
      _ when !done => ('Building the 3D model', Mood.info),
      _ when s.warning != null => ('Size not reliable', Mood.warn),
      _ when !agrees => ('Differs from the other scans, left out', Mood.warn),
      _ when state == 'agreed' => ('${a!['agreeing']} scans agree', Mood.good),
      _ when state == 'disagree' => ('The scans of this arm disagree', Mood.warn),
      _ => (null, Mood.info),
    };
    final time = '${s.created.hour.toString().padLeft(2, '0')}:${s.created.minute.toString().padLeft(2, '0')}';
    return InkWell(
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 22),
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 13),
          decoration: last ? null : const BoxDecoration(border: Border(bottom: BorderSide(color: C.line))),
          child: Row(children: [
            SizedBox.square(
              dimension: 44,
              child: failed
                  ? const IconTile(Icons.priority_high_rounded, colour: C.redText, fill: C.redSoft)
                  : done
                      ? CustomPaint(painter: _GirthPainter(wrist ?? 160))
                      : const Center(child: SpentysLoader(height: 34)),
            ),
            const SizedBox(width: 14),
            Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(s.name, style: t.titleMedium, maxLines: 1, overflow: TextOverflow.ellipsis),
                const SizedBox(height: 2),
                Text.rich(
                  TextSpan(children: [
                    TextSpan(text: time),
                    if (note != null) ...[
                      const TextSpan(text: '  ·  '),
                      TextSpan(text: note, style: TextStyle(color: moodColours(mood).$1, fontWeight: FontWeight.w500)),
                    ],
                  ]),
                  style: t.bodySmall,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
              ]),
            ),
            const SizedBox(width: 10),
            if (wrist != null && done)
              Column(crossAxisAlignment: CrossAxisAlignment.end, children: [
                Text(wrist.toStringAsFixed(1), style: display(21)),
                Text('wrist, mm', style: t.bodySmall?.copyWith(color: C.faint)),
              ])
            else
              const Icon(Icons.chevron_right_rounded, color: C.faint),
          ]),
        ),
      ),
    );
  }
}

/// A scan in the list: the wrist's cut as a ring of the logo's triangles, wider for a wider wrist.
class _GirthPainter extends CustomPainter {
  const _GirthPainter(this.girth);
  final double girth;

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.center(Offset.zero);
    final r1 = size.width / 2 * ((girth - 60) / 150).clamp(0.5, 1.0), r0 = r1 * 0.58;
    const n = 9, a = 2 * math.pi / n;
    Offset at(double r, double t) => c + Offset(math.sin(t) * r, -math.cos(t) * r * 0.86);
    for (var i = 0; i < n; i++) {
      final t = i * a;
      final lit = (0.5 + 0.5 * math.cos(t + a / 2 + 0.7)) * (kFacetBlues.length - 2.6) + 1;
      Color shade(double v) => Color.lerp(kFacetBlues[v.floor()], kFacetBlues[v.floor() + 1], v - v.floor())!;
      canvas.drawPath(Path()..addPolygon([at(r0, t), at(r0, t + a), at(r1, t + a / 2)], true), Paint()..color = shade(lit));
      canvas.drawPath(Path()..addPolygon([at(r1, t + a / 2), at(r1, t + 1.5 * a), at(r0, t + a)], true),
          Paint()..color = shade((lit - 0.7).clamp(0.5, 5)));
    }
  }

  @override
  bool shouldRepaint(_GirthPainter o) => o.girth != girth;
}
