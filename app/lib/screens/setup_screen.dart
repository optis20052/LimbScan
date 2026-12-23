import 'package:flutter/material.dart';

import '../brand/facets.dart';
import '../config.dart';
import '../theme.dart';
import '../widgets/setup_art.dart';
import '../widgets/ui.dart';
import 'capture_screen.dart';

/// Four short steps before scanning: which hand, how the arm is held and where to start, light, how it works.
/// Then the AR capture.
class SetupScreen extends StatefulWidget {
  const SetupScreen({super.key, required this.config, this.group});
  final AppConfig config;
  final String? group; // see CaptureScreen.group

  @override
  State<SetupScreen> createState() => _SetupScreenState();
}

class _SetupScreenState extends State<SetupScreen> {
  late String _pose = widget.config.pose;
  late String? _hand = widget.config.hand;
  final _pager = PageController();
  int _page = 0;
  static const _pages = 4;

  @override
  void dispose() {
    _pager.dispose();
    super.dispose();
  }

  Future<void> _next() async {
    if (_page < _pages - 1) {
      _pager.nextPage(duration: const Duration(milliseconds: 320), curve: Curves.easeOutCubic);
      return;
    }
    await widget.config.setPose(_pose);
    if (_hand != null) await widget.config.setHand(_hand!);
    if (!mounted) return;
    Navigator.of(context).pushReplacement(MaterialPageRoute(builder: (_) => CaptureScreen(config: widget.config, group: widget.group)));
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(
          title: _Steps(page: _page, names: const ['Hand', 'Position', 'Light', 'Walk']),
          titleSpacing: 0,
          toolbarHeight: 64,
        ),
        body: SafeArea(
          child: Column(children: [
            Expanded(
              child: PageView(
                controller: _pager,
                onPageChanged: (p) => setState(() => _page = p),
                children: [_handStep(), _poseStep(), _lightStep(), _walkStep()],
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 10, 16, 14),
              child: FilledButton(
                onPressed: _page == 0 && _hand == null ? null : _next,
                child: Text(_page == _pages - 1 ? 'Open the camera' : 'Next'),
              ),
            ),
          ]),
        ),
      );

  Widget _step(String title, String body, List<Widget> children) {
    final t = Theme.of(context).textTheme;
    return ListView(padding: const EdgeInsets.fromLTRB(16, 12, 16, 12), children: [
      Padding(
        padding: const EdgeInsets.symmetric(horizontal: 6),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text(title, style: t.headlineMedium),
          const SizedBox(height: 8),
          Text(body, style: t.bodyLarge?.copyWith(color: C.muted)),
        ]),
      ),
      const SizedBox(height: 18),
      ...children,
    ]);
  }

  /// A picture on the drawing grid.
  Widget _picture(Widget child, {double height = 240}) => Panel(
        padding: EdgeInsets.zero,
        child: SizedBox(
          height: height,
          child: Stack(fit: StackFit.expand, children: [const GridBackdrop(), Padding(padding: const EdgeInsets.all(12), child: child)]),
        ),
      );

  Widget _handStep() => _step('Which hand?', 'The pictures and the start point follow your choice.', [
        Row(children: [
          for (final left in [true, false]) ...[
            if (!left) const SizedBox(width: 12),
            Expanded(
              child: _HandCard(
                left: left,
                selected: _hand == (left ? 'left' : 'right'),
                onTap: () => setState(() => _hand = left ? 'left' : 'right'),
              ),
            ),
          ],
        ]),
      ]);

  Widget _poseStep() {
    final left = _hand != 'right';
    if (_pose == 'resting') {
      return _step('Rest the arm', 'Forearm on a pillow or the table, the hand free past the edge if possible.', [
        _picture(
          Stack(children: [
            Positioned(
              left: 0,
              right: 0,
              bottom: 34,
              child: Container(height: 10, decoration: BoxDecoration(color: C.sky, borderRadius: BorderRadius.circular(5))),
            ),
            Positioned.fill(
              bottom: 40,
              child: FittedBox(
                alignment: Alignment.bottomCenter, // on the table at any width
                child: SizedBox(
                  width: 356,
                  height: 176,
                  child: FacetHand(left: left, spin: false, roll: left ? 1.5708 : -1.5708, pitch: 0.1, fill: 0.8, centre: const Alignment(0, 0.15)),
                ),
              ),
            ),
          ]),
        ),
        const SizedBox(height: 18),
        const _Tip(Icons.back_hand_rounded, 'Hand still', 'Fingers a little apart. No watch or band, sleeve above the elbow.'),
        TextButton(
          onPressed: () => setState(() => _pose = 'upright'),
          child: const Text('Use the raised arm instead'),
        ),
      ]);
    }
    return _step('Raise the ${left ? 'left' : 'right'} hand', 'The patient sits. You stand, so the phone passes well above their head.', [
      _picture(ArmPoseArt(left: left), height: 234),
      const SizedBox(height: 18),
      const _Tip(Icons.back_hand_rounded, 'Hand above the head, palm forward',
          'Fingers a little apart if possible. No watch or band, sleeve above the elbow.'),
      const _Tip(Icons.do_not_touch_rounded, 'The hand does not follow the phone',
          'Ask the patient to keep it exactly where it is. People turn it without noticing; the app tells you if it happens.'),
      const _Tip(Icons.table_bar_rounded, 'Rest the elbow if you can',
          'On a table, an armrest or the knee. A free arm drifts, and the size can come out up to 3 % off.'),
      const _Tip(Icons.timer_rounded, 'Still for half a minute', 'If the arm gets tired, rest and start again.'),
      TextButton(
        onPressed: () => setState(() => _pose = 'resting'),
        child: const Text('The patient cannot hold the arm up'),
      ),
    ]);
  }

  Widget _lightStep() => _step('Light in front', 'Stand with the light behind you. A window behind the arm turns the hand into a dark shape.', [
        Row(children: [
          for (final ok in [true, false]) ...[
            if (!ok) const SizedBox(width: 12),
            Expanded(
              child: Container(
                height: 270,
                clipBehavior: Clip.antiAlias,
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(24),
                  color: ok ? C.deep : Colors.white,
                  border: Border.all(color: C.line),
                  gradient: ok ? null : const RadialGradient(radius: 0.9, colors: [Colors.white, Color(0xFFFFE9B8)]),
                ),
                child: Stack(fit: StackFit.expand, children: [
                  if (ok) const GridBackdrop(),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(8, 14, 8, 54),
                    child: FacetHand(left: _hand == 'left', spin: false, colours: ok ? kFacetBlues : kFacetNight),
                  ),
                  Positioned(
                    left: 12,
                    right: 12,
                    bottom: 12,
                    child: Center(
                      child: Pill(ok ? 'Light on the hand' : 'Light behind it',
                          mood: ok ? Mood.good : Mood.bad, icon: ok ? Icons.check_rounded : Icons.close_rounded),
                    ),
                  ),
                ]),
              ),
            ),
          ],
        ]),
        const SizedBox(height: 18),
        const _Tip(Icons.checkroom_rounded, 'Bare skin', 'Sleeve above the elbow. Take off the watch, and rings if allowed.'),
        const _Tip(Icons.flashlight_on_rounded, 'The torch helps',
            'It is on during the scan. If it glares, switch it off before the first photo.'),
      ]);

  Widget _walkStep() {
    final left = _hand != 'right';
    return _step('Only the phone moves', 'Keep the whole hand on screen and walk once around it. Photos take themselves.', [
      _picture(FacetHand(left: left, spin: false, orbit: true, fill: 0.9), height: 270),
      const SizedBox(height: 18),
      const _Tip(Icons.center_focus_strong_rounded, 'Point at the hand', 'The app finds it by itself.'),
      const _Tip(Icons.swap_vert_rounded, 'Move toward it and back', 'Slowly, until the bar is full. This sets the size.'),
      const _Tip(Icons.radio_button_checked_rounded, 'Walk from dot to dot',
          'Pink is the next dot, green is done. If one stays pink, the app sends you back to it. It ends by itself.'),
      if (_pose != 'resting') ...[
        const SizedBox(height: 4),
        _picture(WalkPathArt(left: left), height: 254),
        const SizedBox(height: 18),
        const _Tip(Icons.flag_rounded, 'Start on the thumb side',
            'The thumb nearest you. The small dial on the camera shows where you stand: bring the dot into the green.'),
      ],
    ]);
  }
}

/// Where you are in the preparation: numbered, like the steps in Spentys' own scan preparation.
class _Steps extends StatelessWidget {
  const _Steps({required this.page, required this.names});
  final int page;
  final List<String> names;

  @override
  Widget build(BuildContext context) => Semantics(
        label: 'Step ${page + 1} of ${names.length}, ${names[page]}',
        excludeSemantics: true,
        child: Row(children: [
          for (var i = 0; i < names.length; i++) ...[
            if (i > 0)
              Expanded(
                child: Container(
                    height: 2, constraints: const BoxConstraints(maxWidth: 34), margin: const EdgeInsets.symmetric(horizontal: 6), color: i <= page ? C.primary : C.line),
              ),
            AnimatedContainer(
              duration: const Duration(milliseconds: 240),
              curve: Curves.easeOutCubic,
              height: 32,
              constraints: const BoxConstraints(minWidth: 32),
              padding: EdgeInsets.symmetric(horizontal: i == page ? 13 : 0),
              alignment: Alignment.center,
              decoration: BoxDecoration(
                color: i == page ? C.primary : (i < page ? C.blush : C.frost),
                borderRadius: BorderRadius.circular(16),
              ),
              child: i < page
                  ? const Icon(Icons.check_rounded, size: 17, color: C.primary)
                  : Text(i == page ? '${i + 1}  ${names[i]}' : '${i + 1}',
                      style: display(15.5, color: i == page ? Colors.white : C.faint, height: 1.2)),
            ),
          ],
          const SizedBox(width: 20),
        ]),
      );
}

class _HandCard extends StatelessWidget {
  const _HandCard({required this.left, required this.selected, required this.onTap});
  final bool left;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Semantics(
        button: true,
        selected: selected,
        child: GestureDetector(
          onTap: onTap,
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 240),
            curve: Curves.easeOutCubic,
            height: (MediaQuery.sizeOf(context).height * 0.44).clamp(300, 420),
            clipBehavior: Clip.antiAlias,
            decoration: BoxDecoration(
              color: selected ? C.deep : C.surface,
              borderRadius: BorderRadius.circular(28),
              border: Border.all(color: selected ? C.deep : C.line, width: 1.5),
            ),
            child: Stack(fit: StackFit.expand, children: [
              const GridBackdrop(),
              // the palm as you see it, facing you: a right hand has its thumb on your right
              Padding(
                padding: const EdgeInsets.fromLTRB(10, 18, 10, 62),
                child: FacetHand(left: left, spin: false),
              ),
              Positioned(
                left: 16,
                right: 12,
                bottom: 14,
                child: Row(children: [
                  Expanded(child: Text(left ? 'Left' : 'Right', style: display(22, color: selected ? Colors.white : C.text))),
                  AnimatedOpacity(
                    duration: const Duration(milliseconds: 200),
                    opacity: selected ? 1 : 0,
                    child: const CircleAvatar(
                        radius: 14, backgroundColor: C.primary, child: Icon(Icons.check_rounded, size: 18, color: Colors.white)),
                  ),
                ]),
              ),
            ]),
          ),
        ),
      );
}

class _Tip extends StatelessWidget {
  const _Tip(this.icon, this.title, this.text);
  final IconData icon;
  final String title;
  final String text;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.fromLTRB(6, 0, 6, 16),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          IconTile(icon),
          const SizedBox(width: 14),
          Expanded(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(title, style: Theme.of(context).textTheme.titleMedium),
              const SizedBox(height: 2),
              Text(text, style: Theme.of(context).textTheme.bodyMedium),
            ]),
          ),
        ]),
      );
}
