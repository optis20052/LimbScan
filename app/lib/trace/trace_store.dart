import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:path_provider/path_provider.dart';

/// Where recordings are kept on the phone and how they reach the server. Saved in the app's external files folder
/// (Android/data/<app>/files/traces, readable with `adb pull`); sent ones move to traces/sent; the newest [keep] sent
/// ones are kept. [send] uploads one file (the app's API); a failed one is tried again after the next recording.
class TraceStore {
  TraceStore({required this.send, this.keep = 40});

  final Future<void> Function(File gz) send;
  final int keep;
  Future<void>? _sending;

  Future<Directory> dir() async {
    final base = (Platform.isAndroid ? await getExternalStorageDirectory() : null) ?? await getApplicationDocumentsDirectory();
    return Directory('${base.path}/traces').create(recursive: true);
  }

  /// Sends every saved recording not sent yet (one run at a time).
  Future<void> sendPending() => _sending ??= _sendAll().whenComplete(() => _sending = null);

  Future<void> _sendAll() async {
    try {
      final d = await dir();
      final sent = await Directory('${d.path}/sent').create();
      final files = d.listSync().whereType<File>().where((f) => f.path.endsWith('.jsonl.gz')).toList();
      for (final f in files) {
        try {
          await send(f);
          await f.rename('${sent.path}/${f.uri.pathSegments.last}');
        } catch (e) {
          debugPrint('LimbScan trace: not sent yet (${f.uri.pathSegments.last}: $e)');
        }
      }
      final old = sent.listSync().whereType<File>().toList()..sort((a, b) => b.path.compareTo(a.path));
      for (final f in old.skip(keep)) {
        f.deleteSync();
      }
    } catch (e) {
      debugPrint('LimbScan trace: $e');
    }
  }
}
