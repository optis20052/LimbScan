// A recorded walk-around scan taken again in real time, sent with the app's own uploader (capture/walk_upload.dart), and how
// long the user would have waited after Done:
//   dart run tool/replay_walk.dart <the walk's folder> <server> [cancel | delete]
// cancel: left in the middle of the walk (nothing may stay on the server). delete: the scan is deleted again at the end.
import 'dart:convert';
import 'dart:io';

import 'package:limbscan/api/limbscan_api.dart';
import 'package:limbscan/capture/walk_upload.dart';

Future<void> main(List<String> args) async {
  final src = Directory(args[0]), api = LimbScanApi(args[1]);
  final how = args.length > 2 ? args[2] : '';
  final tmp = await Directory.systemTemp.createTemp('replay_walk');
  final dir = Directory('${tmp.path}/walk');
  await Directory('${dir.path}/input').create(recursive: true);
  await Directory('${dir.path}/frames').create();
  // when each file was written, on the motion sensors' clock (ns)
  final at = <(int, File)>[];
  for (final e in Directory('${src.path}/frames').listSync().whereType<File>()) {
    final m = RegExp(r'^f_(\d+)\.jpg$').firstMatch(e.uri.pathSegments.last);
    if (m != null) at.add((int.parse(m[1]!), e));
  }
  for (final e in Directory('${src.path}/input').listSync().whereType<File>()) {
    if (!e.path.endsWith('.jpg')) continue;
    final j = jsonDecode(File(e.path.replaceAll('.jpg', '.json')).readAsStringSync()) as Map;
    at.add(((j['t_ns'] as num).toInt() + 300000000, e)); // (a photo is ready ~0.3 s after it was taken)
  }
  at.sort((a, b) => a.$1.compareTo(b.$1));
  await File('${src.path}/frames/frames.json').copy('${dir.path}/frames/frames.json');
  final up = WalkUpload(dir, api)..begin();
  final w = Stopwatch()..start();
  for (final (t, f) in at) {
    final wait = (t - at.first.$1) ~/ 1000 - w.elapsedMicroseconds;
    if (wait > 0) await Future<void>.delayed(Duration(microseconds: wait));
    if (how == 'cancel' && w.elapsedMilliseconds > 12000) {
      up.cancel();
      await Future<void>.delayed(const Duration(seconds: 3));
      stdout.writeln('left after 12 s');
      await tmp.delete(recursive: true);
      exit(0);
    }
    final photo = f.parent.path.endsWith('input');
    await f.copy('${dir.path}/${photo ? 'input' : 'frames'}/${f.uri.pathSegments.last}');
    if (photo) {
      final j = f.path.replaceAll('.jpg', '.json');
      await File(j).copy('${dir.path}/input/${j.split('/').last}');
    }
  }
  final walk = w.elapsedMilliseconds;
  for (final n in ['frames/frames.csv', 'motion.csv.gz', 'meta.json']) {
    await File('${src.path}/$n').copy('${dir.path}/$n');
  }
  final done = Stopwatch()..start();
  final id = await up.finish((m) => stdout.writeln('  ${done.elapsedMilliseconds} ms: $m'));
  stdout.writeln('walk ${(walk / 1000).toStringAsFixed(1)} s, ${at.length} pictures; after Done ${done.elapsedMilliseconds} ms; scan $id');
  if (how == 'delete') await api.delete(id);
  await tmp.delete(recursive: true);
  exit(0);
}
