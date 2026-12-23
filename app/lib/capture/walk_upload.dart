import 'dart:async';
import 'dart:io';

import 'package:dio/dio.dart';

import '../api/limbscan_api.dart';

/// Sends a walk-around scan while it is being taken: the scan is made on the server as the walk starts, and once a second
/// the files written since then go up. At Done only the last second or so is left, instead of the whole scan (17-25 MB,
/// 4-8 s of waiting, until 22 Dec). [finish] sends that and starts the processing, once the server has every file whole.
///
/// Until the processing has started a note lies beside the scan's folder (`<time>.unsent`): when the app was closed or
/// the network gone, [resend] finishes the job the next time the app opens. No scan is lost, and none needs a button.
class WalkUpload {
  WalkUpload(this.dir, this.api, {this.group, String? scanId}) : _id = scanId;

  /// The scan's folder: input/ (photos, each with its .json), frames/ (the video frames), motion.csv.gz, meta.json.
  final Directory dir;
  final LimbScanApi api;

  /// An earlier scan of the same arm.
  final String? group;

  static const _pieceBytes = 3000000, _pieceFiles = 150;

  String? _id;
  Future<String>? _making;
  final Map<String, int> _sent = {}; // file name -> its size, as the server has it
  final Set<String> _busy = {}; // on their way
  final Set<Future<void>> _flights = {};
  Timer? _timer;
  bool _looking = false;
  bool _ended = false;

  File get _note => File('${dir.path}.unsent');

  /// The walk starts: sending begins. Nothing here can disturb the scan; what fails is sent again.
  void begin() {
    _make().ignore();
    _timer = Timer.periodic(const Duration(seconds: 1), (_) => _tick());
  }

  /// The scan was left before its end: its copy on the server goes too.
  void cancel() {
    if (_ended) return;
    _ended = true;
    _timer?.cancel();
    final making = _making;
    if (making != null) {
      Future.wait(_flights).then((_) => making).then(api.delete).ignore();
    }
  }

  /// Sends what is left and starts the processing. Returns the scan's id. Can be called again after a failure: it goes on
  /// where it stopped. [status] gets progress lines for the screen.
  Future<String> finish(void Function(String) status) async {
    _ended = true;
    _timer?.cancel();
    await _note.writeAsString(_id ?? '');
    for (var round = 0; round < 5; round++) {
      final id = await _again(_make);
      await _note.writeAsString(id);
      try {
        final first = await _left(done: true);
        final mb = first.fold(0, (s, f) => s + f.$3) / 1e6;
        status(mb < 0.05 ? 'Starting…' : 'Sending the last ${mb.toStringAsFixed(1)} MB…');
        // (the pieces already on their way have 3 s to land; one that hangs is sent again)
        await Future.wait([
          _sendAll(id, first),
          Future.wait(_flights.toList()).timeout(const Duration(seconds: 3), onTimeout: () => const []),
        ]);
        await _sendAll(id, await _left(done: true, busyToo: true));
        status('Starting…');
        final missing = await _again(() async => api.startWalk(id, {for (final f in await _files()) f.$1: f.$3}));
        if (missing.isEmpty) {
          _note.delete().ignore();
          return id;
        }
        missing.forEach(_sent.remove);
      } on DioException catch (e) {
        if (e.response?.statusCode != 404) rethrow;
        // the scan is gone from the server (deleted there): a new one
        _id = null;
        _making = null;
        _sent.clear();
      }
    }
    throw const HttpException('the server did not get every file');
  }

  /// Scans whose sending did not get through, sent now (the app calls this when it opens). Returns how many.
  static Future<int> resend(Directory walks, LimbScanApi api) async {
    if (!await walks.exists()) return 0;
    var n = 0;
    await for (final e in walks.list()) {
      if (e is! File || !e.path.endsWith('.unsent')) continue;
      final dir = Directory(e.path.substring(0, e.path.length - '.unsent'.length));
      if (!await File('${dir.path}/meta.json').exists()) continue;
      final id = (await e.readAsString()).trim();
      if (id.isNotEmpty && await _under(api, id)) {
        await e.delete(); // (it had started; only the answer did not arrive)
        continue;
      }
      await WalkUpload(dir, api, scanId: id.isEmpty ? null : id).finish((_) {});
      n++;
    }
    return n;
  }

  /// Whether the server is processing the scan [id] or has done so.
  static Future<bool> _under(LimbScanApi api, String id) async {
    try {
      return (await api.status(id)).stage != 'capturing';
    } on DioException catch (e) {
      if (e.response?.statusCode == 404) return false; // (gone: finish makes a new one)
      rethrow;
    }
  }

  Future<String> _make() {
    final id = _id;
    if (id != null) return Future.value(id);
    return _making ??= api
        .createScan('Walk-around scan ${DateTime.now().toString().substring(0, 16)}', group: group, walk: true)
        .then((id) => _id = id, onError: (Object e, StackTrace s) {
      _making = null; // the next call tries again
      Error.throwWithStackTrace(e, s);
    });
  }

  Future<void> _tick() async {
    if (_id == null) return _make().ignore();
    if (_looking || _flights.length >= 3) return;
    _looking = true;
    try {
      final left = await _left(done: false);
      if (!_ended) _pieces(left).take(3 - _flights.length).forEach((p) => _launch(_id!, p));
    } catch (_) {
      // (a file that went away or is not readable yet: next time)
    } finally {
      _looking = false;
    }
  }

  /// One piece sent in the background; what fails is simply not marked as sent.
  void _launch(String id, List<(String, File, int)> piece) {
    late final Future<void> f;
    f = _send(id, piece).catchError((Object _) {}).whenComplete(() => _flights.remove(f));
    _flights.add(f);
  }

  Future<void> _send(String id, List<(String, File, int)> piece) async {
    final names = [for (final f in piece) f.$1];
    _busy.addAll(names);
    try {
      await api.uploadPiece(id, [for (final f in piece) f.$2]);
      for (final f in piece) {
        _sent[f.$1] = f.$3;
      }
    } finally {
      _busy.removeAll(names);
    }
  }

  /// All of [files], three pieces at a time, each tried again after a network blip.
  Future<void> _sendAll(String id, List<(String, File, int)> files) async {
    final todo = _pieces(files).toList();
    Future<void> line() async {
      while (todo.isNotEmpty) {
        final p = todo.removeAt(0);
        await _again(() => _send(id, p));
      }
    }

    await Future.wait([line(), line(), line()]);
  }

  static Iterable<List<(String, File, int)>> _pieces(List<(String, File, int)> files) sync* {
    var p = <(String, File, int)>[];
    var bytes = 0;
    for (final f in files) {
      if (p.isNotEmpty && (bytes + f.$3 > _pieceBytes || p.length >= _pieceFiles)) {
        yield p;
        p = [];
        bytes = 0;
      }
      p.add(f);
      bytes += f.$3;
    }
    if (p.isNotEmpty) yield p;
  }

  /// Every file of the scan: name, file, size.
  Future<List<(String, File, int)>> _files() async => [
        await for (final e in dir.list(recursive: true))
          if (e is File) (e.uri.pathSegments.last, e, await e.length()),
      ];

  /// The files the server does not have yet. [done]: the recorders have stopped, everything counts; before that only what
  /// is surely written: photos that have their .json, and every video frame but the newest (one thread writes them in turn).
  Future<List<(String, File, int)>> _left({required bool done, bool busyToo = false}) async {
    var all = await _files();
    if (!done) {
      final names = {for (final f in all) f.$1};
      final frames = [for (final n in names) if (n.startsWith('f_')) n]..sort();
      all = [
        for (final f in all)
          if (f.$3 > 0 &&
              (f.$1 == 'frames.json' ||
                  (f.$1.startsWith('f_') && f.$1 != frames.last) ||
                  (f.$2.parent.path.endsWith('input') &&
                      names.contains(f.$1.replaceAll(RegExp(r'\.(jpe?g|json)$'), '.json')))))
            f,
      ];
    }
    return [for (final f in all) if (_sent[f.$1] != f.$3 && (busyToo || !_busy.contains(f.$1))) f];
  }

  /// [send], tried again after a network blip (about a minute in all); what the server refuses is not tried again.
  static Future<T> _again<T>(Future<T> Function() send) async {
    for (var attempt = 0;; attempt++) {
      try {
        return await send();
      } on DioException catch (e) {
        final code = e.response?.statusCode ?? 0;
        if (attempt >= 7 || (code >= 400 && code < 500)) rethrow;
        await Future<void>.delayed(Duration(milliseconds: const [300, 1000, 2000, 4000, 8000, 12000, 16000][attempt]));
      }
    }
  }
}
