import 'package:flutter/material.dart';

import '../config.dart';
import '../theme.dart';
import '../widgets/illustrations.dart';
import '../widgets/setup_art.dart';
import '../widgets/start_hand.dart';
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
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme;
    return Scaffold(
      appBar: AppBar(
        title: Text('Step ${_page + 1} of $_pages', style: t.bodyMedium),
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(6),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 20),
            child: Row(children: [
              for (var i = 0; i < _pages; i++)
                Expanded(
                  child: AnimatedContainer(
                    duration: const Duration(milliseconds: 250),
                    height: 4,
                    margin: const EdgeInsets.symmetric(horizontal: 3),
                    decoration: BoxDecoration(
                        color: i <= _page ? C.primary : C.line, borderRadius: BorderRadius.circular(4)),
                  ),
                ),
            ]),
          ),
        ),
      ),
      body: SafeArea(
        child: Column(children: [
          Expanded(
            child: PageView(
              controller: _pager,
              onPageChanged: (p) => setState(() => _page = p),
              children: [_handStep(t), _poseStep(t), _lightStep(t), _stillStep(t)],
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 16),
            child: FilledButton.icon(
              onPressed: _page == 0 && _hand == null ? null : _next,
              icon: Icon(_page == _pages - 1 ? Icons.view_in_ar_rounded : Icons.arrow_forward_rounded),
              label: Text(_page == _pages - 1 ? 'Start scanning' : 'Next'),
            ),
          ),
        ]),
      ),
    );
  }

  Widget _step(TextTheme t, String kicker, String title, String body, List<Widget> children) => ListView(
        padding: const EdgeInsets.fromLTRB(20, 20, 20, 8),
        children: [
          Text(kicker, style: t.labelSmall),
          const SizedBox(height: 6),
          Text(title, style: t.headlineSmall),
          const SizedBox(height: 8),
          Text(body, style: t.bodyMedium),
          const SizedBox(height: 18),
          ...children,
        ],
      );

  Widget _handStep(TextTheme t) => _step(t, 'HAND', 'Which hand are you scanning?',
          'The pictures and the start point are drawn for this hand.', [
        Row(children: [
          for (final h in ['left', 'right']) ...[
            if (h == 'right') const SizedBox(width: 12),
            Expanded(
              child: _HandCard(
                left: h == 'left',
                selected: _hand == h,
                onTap: () => setState(() => _hand = h),
              ),
            ),
          ],
        ]),
      ]);

  Widget _poseStep(TextTheme t) {
    final left = _hand != 'right';
    if (_pose == 'resting') {
      return _step(t, 'ARM POSITION', 'Resting position',
          'Forearm lying on a pillow or the table, hand free past the edge if possible.', [
        const Card(child: Padding(padding: EdgeInsets.all(12), child: Illustration(Scene.resting, height: 170))),
        const SizedBox(height: 8),
        TextButton(
          onPressed: () => setState(() => _pose = 'upright'),
          child: const Text('Back to the usual position (arm up)'),
        ),
      ]);
    }
    return _step(t, 'ARM POSITION', 'Set up the ${left ? 'left' : 'right'} arm',
        'The patient sits on a stool, you stand: the phone at hand height then passes well above their head, all the '
        'way round (like MyFit).', [
      Card(child: Padding(padding: const EdgeInsets.all(12), child: ArmPoseArt(left: left))),
      const SizedBox(height: 12),
      const _Tip(Icons.back_hand_rounded, 'Arm straight up',
          'The hand clearly above the top of the head, not beside the face. Palm forward (the way the patient looks), '
          'fingers a little apart if possible. No watch or band, sleeve above the elbow.'),
      const _Tip(Icons.do_not_touch_rounded, 'The hand does not follow the phone',
          'Tell the patient: keep the hand exactly where it is, do not turn it toward the phone. People do this without '
          'noticing; the app says so if it happens.'),
      const _Tip(Icons.table_bar_rounded, 'Rest the elbow if you can',
          'On a table edge, an armrest or the knee. A free arm drifts a few centimetres during the walk without anyone '
          'noticing, and the size then comes out up to 3 % off.'),
      const _Tip(Icons.timer_rounded, 'Quick and still',
          'The fingers must not move until the end: about half a minute. If they get tired, rest and start again.'),
      const SizedBox(height: 6),
      Text('WHERE YOU WALK', style: t.labelSmall),
      const SizedBox(height: 6),
      Card(child: Padding(padding: const EdgeInsets.all(12), child: WalkPathArt(left: left))),
      const SizedBox(height: 12),
      const _Tip(Icons.flag_rounded, 'Start on the thumb side',
          'Like MyFit: the thumb nearest you, the fingers one behind the other. The small dial on the camera shows '
          'where you are round the hand: move until the dot is in the green. The outline is only a rough picture.'),
      const _Tip(Icons.rotate_right_rounded, 'Then one way round',
          'From the thumb side across the palm, round the little-finger side and the back, to the last dot: it is '
          'just before the head. The dots turn green by themselves.'),
      TextButton(
        onPressed: () => setState(() => _pose = 'resting'),
        child: const Text('Patient can\'t hold the forearm up? Resting position'),
      ),
    ]);
  }

  Widget _lightStep(TextTheme t) => _step(t, 'LIGHT', 'Light on the arm, not behind it',
          'Stand with the light behind you. A bright window behind the arm turns the hand into a dark silhouette.', [
        const Card(child: Padding(padding: EdgeInsets.all(12), child: Illustration(Scene.light, height: 200))),
        const SizedBox(height: 14),
        const _Tip(Icons.checkroom_rounded, 'Bare skin', 'Sleeve above the elbow; remove watch and rings if allowed.'),
        const _Tip(Icons.flashlight_on_rounded, 'Torch on', 'The phone\'s light is on during the scan: even light that moves with the phone. Switch it off on the scan screen before the first photo if it glares.'),
      ]);

  Widget _stillStep(TextTheme t) => _step(t, 'HOW IT WORKS', 'Only the phone moves',
          'The arm and fingers stay completely still. You walk round the outside of the hand, from the START point '
          'in the picture, with the whole hand on screen.', [
        const Card(child: Padding(padding: EdgeInsets.all(12), child: Illustration(Scene.still, height: 170))),
        const SizedBox(height: 14),
        const _Tip(Icons.back_hand_rounded, '1. Point at the hand', 'The app finds the hand by itself.'),
        const _Tip(Icons.swap_vert_rounded, '2. Toward the hand and back',
            'Move the phone slowly toward the hand and back until the bar is full: this sets the size of the scan.'),
        const _Tip(Icons.radio_button_checked_rounded, '3. Walk from dot to dot',
            'Photos are automatic. A dot turns green when it has good photos; if one stays amber, the app sends you '
            'back to it. It finishes by itself when all dots are green.'),
        const _Tip(Icons.straighten_rounded, 'No card or markers', 'The phone measures its own movement in millimetres.'),
        const _Tip(Icons.replay_rounded, 'In doubt, scan once more',
            'One scan is the result. If a number looks off, "Scan the same arm again" on the home screen compares a '
            'second scan with the first.'),
      ]);
}

class _HandCard extends StatelessWidget {
  const _HandCard({required this.left, required this.selected, required this.onTap});
  final bool left;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme;
    return GestureDetector(
      onTap: onTap,
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 200),
        padding: const EdgeInsets.symmetric(vertical: 26, horizontal: 12),
        decoration: BoxDecoration(
          color: selected ? const Color(0xFF14254A) : C.surface,
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: selected ? C.primary : C.line, width: selected ? 2 : 1),
        ),
        child: Column(children: [
          // the palm as you see it, facing you: a right hand has its thumb on your right
          SizedBox(
            height: 96,
            child: StartHand(left: left, turn: 0, colour: selected ? C.skin : C.muted, fill: selected ? 0.35 : 0.1),
          ),
          const SizedBox(height: 10),
          Text(left ? 'Left hand' : 'Right hand', style: t.titleLarge),
          const SizedBox(height: 6),
          Icon(selected ? Icons.radio_button_checked_rounded : Icons.radio_button_off_rounded,
              color: selected ? C.primary : C.muted),
        ]),
      ),
    );
  }
}

class _Tip extends StatelessWidget {
  const _Tip(this.icon, this.title, this.text);
  final IconData icon;
  final String title;
  final String text;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.only(bottom: 14),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Container(
            width: 38,
            height: 38,
            decoration: BoxDecoration(color: C.primary.withValues(alpha: 0.12), borderRadius: BorderRadius.circular(12)),
            child: Icon(icon, color: C.primary, size: 20),
          ),
          const SizedBox(width: 12),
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
