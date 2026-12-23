import 'package:flutter/material.dart';

import '../api/limbscan_api.dart';
import '../config.dart';
import '../theme.dart';
import '../trace/trace.dart';
import '../widgets/ui.dart';

/// Everything here is kept as soon as it is changed.
class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key, required this.config});
  final AppConfig config;

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late final _server = TextEditingController(text: widget.config.serverUrl);
  (Mood, String)? _test;

  @override
  void dispose() {
    _server.dispose();
    super.dispose();
  }

  Future<void> _check() async {
    FocusScope.of(context).unfocus();
    setState(() => _test = (Mood.info, 'Checking…'));
    final ok = await LimbScanApi(_server.text.trim()).ping();
    if (ok) await widget.config.setServerUrl(_server.text);
    if (!mounted) return;
    setState(() => _test = ok ? (Mood.good, 'Connected and saved') : (Mood.bad, 'No answer from this address, not saved'));
  }

  Widget _switch(String title, String text, bool value, Future<void> Function(bool) set) => MergeSemantics(
        child: InkWell(
          onTap: () async {
            await set(!value);
            if (mounted) setState(() {});
          },
          child: Padding(
            padding: const EdgeInsets.fromLTRB(18, 14, 12, 14),
            child: Row(children: [
              Expanded(
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text(title, style: Theme.of(context).textTheme.titleMedium),
                  const SizedBox(height: 2),
                  Text(text, style: Theme.of(context).textTheme.bodyMedium),
                ]),
              ),
              const SizedBox(width: 12),
              Switch(
                value: value,
                onChanged: (v) async {
                  await set(v);
                  if (mounted) setState(() {});
                },
              ),
            ]),
          ),
        ),
      );

  Widget _group(String title, List<Widget> rows) => Padding(
        padding: const EdgeInsets.only(bottom: 26),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(6, 0, 6, 10),
            child: Text(title, style: Theme.of(context).textTheme.titleLarge),
          ),
          Panel(
            padding: EdgeInsets.zero,
            child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
              for (final (i, r) in rows.indexed) ...[
                if (i > 0) const Divider(height: 1, thickness: 1, color: C.line, indent: 18, endIndent: 18),
                r,
              ],
            ]),
          ),
        ]),
      );

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme;
    final c = widget.config;
    return Scaffold(
      appBar: AppBar(title: const Text('Settings')),
      body: ListView(padding: EdgeInsets.fromLTRB(16, 12, 16, 16 + MediaQuery.paddingOf(context).bottom), children: [
        _group('Scanning', [
          _switch('Voice guidance', 'Speaks the hints while you scan', c.voice, c.setVoice),
          _switch('Quick scan', 'Eight photos instead of about fifty. The full scan stays the more exact one.', c.quickScan,
              c.setQuickScan),
        ]),
        _group('Server', [
          Padding(
            padding: const EdgeInsets.all(18),
            child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
              TextField(
                controller: _server,
                keyboardType: TextInputType.url,
                autocorrect: false,
                style: t.bodyLarge,
                decoration: const InputDecoration(labelText: 'Address'),
                onSubmitted: (_) => _check(),
              ),
              const SizedBox(height: 12),
              OutlinedButton(onPressed: _check, child: const Text('Test and save')),
              if (_test case final (Mood, String) r) ...[
                const SizedBox(height: 12),
                Align(alignment: Alignment.centerLeft, child: Pill(r.$2, mood: r.$1)),
              ],
            ]),
          ),
        ]),
        _group('For testing', [
          _switch('Fixed focus', 'Holds the focus still during a scan. Photos get softer.', c.fixedFocus, c.setFixedFocus),
          if (traceBuild)
            _switch('Record walks', 'Sends what the tracking saw, without photos, so a walk can be replayed later', c.trace,
                c.setTrace),
        ]),
      ]),
    );
  }
}
