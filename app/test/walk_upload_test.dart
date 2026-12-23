import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:limbscan/api/limbscan_api.dart';
import 'package:limbscan/capture/walk_upload.dart';

/// The scan server's part in it (backend server/app.py: create, piece, start, delete), which can be told to fail.
class _Server {
  _Server(this._s) {
    _s.listen(_answer);
  }

  static Future<_Server> start() async => _Server(await HttpServer.bind(InternetAddress.loopbackIPv4, 0));

  final HttpServer _s;
  final Map<String, Map<String, List<int>>> scans = {};
  final Set<String> started = {}, deleted = {};
  int pieces = 0;
  int refusePieces = 0; // the next n pieces fail (502, as the tunnel answers while the server is away)
  bool away = false; // everything fails
  String? loses; // a file that gets lost the first time it comes

  String get url => 'http://127.0.0.1:${_s.port}';
  Future<void> close() => _s.close(force: true);

  Future<void> _answer(HttpRequest q) async {
    final body = await q.fold<List<int>>([], (a, b) => a..addAll(b));
    void say(int code, Object what) {
      q.response
        ..statusCode = code
        ..headers.contentType = ContentType.json
        ..write(jsonEncode(what))
        ..close();
    }

    final p = q.uri.pathSegments; // api, scans, <id>, piece | start
    if (away) return say(502, {});
    if (q.method == 'POST' && p.length == 2) {
      final id = 'scan${scans.length + 1}';
      scans[id] = {};
      return say(200, {'id': id});
    }
    final files = scans[p[2]];
    if (files == null) return say(404, {});
    if (q.method == 'GET') {
      return say(200, {
        'status': {'stage': started.contains(p[2]) ? 'dense' : 'capturing'},
        'n_input': 0,
      });
    }
    if (q.method == 'DELETE') {
      scans.remove(p[2]);
      deleted.add(p[2]);
      return say(200, {'ok': true});
    }
    final parts = _parts(body, q.headers.contentType!.parameters['boundary']!);
    if (p[3] == 'piece') {
      pieces++;
      if (refusePieces > 0) {
        refusePieces--;
        return say(502, {});
      }
      for (final (head, data) in parts) {
        final name = RegExp('filename="([^"]+)"').firstMatch(head)![1]!;
        if (name == loses) {
          loses = null;
          continue;
        }
        files[name] = data;
      }
      return say(200, {'ok': true});
    }
    final want = (jsonDecode(utf8.decode(parts.single.$2)) as Map).cast<String, int>();
    final missing = [for (final e in want.entries) if (files[e.key]?.length != e.value) e.key];
    if (missing.isNotEmpty) return say(200, {'ok': false, 'missing': missing});
    started.add(p[2]);
    say(200, {'ok': true});
  }

  static List<(String, List<int>)> _parts(List<int> body, String boundary) {
    final text = latin1.decode(body), cut = '--$boundary';
    return [
      for (final x in text.split(cut))
        if (x.contains('\r\n\r\n'))
          (
            x.substring(0, x.indexOf('\r\n\r\n')),
            latin1.encode(x.substring(x.indexOf('\r\n\r\n') + 4, x.length - 2)),
          ),
    ];
  }
}

/// A walk as the phone writes it: a photo (with its .json) every so often, video frames in between.
class _Walk {
  _Walk(this.dir);
  final Directory dir;
  final _r = Random(1);
  int _t = 1000000;

  List<int> _bytes(int n) => [for (var i = 0; i < n; i++) _r.nextInt(256)];

  Future<void> begin() async {
    await Directory('${dir.path}/input').create(recursive: true);
    await Directory('${dir.path}/frames').create();
    await File('${dir.path}/frames/frames.json').writeAsString('{"w":960}');
    await File('${dir.path}/frames/frames.csv').writeAsString('t_ns\n');
  }

  Future<void> photo() async {
    final n = '${dir.path}/input/frame_${_t++}';
    await File('$n.jpg').writeAsBytes(_bytes(30000));
    await File('$n.json').writeAsString('{"t":$_t}');
  }

  Future<void> frame() => File('${dir.path}/frames/f_${_t++}.jpg').writeAsBytes(_bytes(4000));

  Future<void> end() async {
    await File('${dir.path}/frames/frames.csv').writeAsString('t_ns\n1\n2\n');
    await File('${dir.path}/motion.csv.gz').writeAsBytes(_bytes(20000));
    await File('${dir.path}/meta.json').writeAsString('{"mode":"walk"}');
  }

  Future<Map<String, List<int>>> files() async => {
        await for (final e in dir.list(recursive: true))
          if (e is File) e.uri.pathSegments.last: await e.readAsBytes(),
      };
}

void main() {
  late _Server server;
  late Directory base;
  late _Walk walk;
  late WalkUpload up;

  setUp(() async {
    server = await _Server.start();
    base = await Directory.systemTemp.createTemp('walk_upload');
    walk = _Walk(Directory('${base.path}/walk/20261222-120000'));
    await walk.begin();
    up = WalkUpload(walk.dir, LimbScanApi(server.url));
  });
  tearDown(() async {
    await server.close();
    await base.delete(recursive: true);
  });

  Future<void> record(int tenths) async {
    for (var k = 0; k < tenths; k++) {
      await walk.frame();
      if (k % 5 == 0) await walk.photo();
      await Future<void>.delayed(const Duration(milliseconds: 100));
    }
  }

  test('most of the scan is sent during the walk, and all of it is there at the end', () async {
    up.begin();
    await record(35);
    await walk.end();
    final before = server.scans['scan1']!.length, all = await walk.files();
    expect(before, greaterThan(all.length ~/ 2));
    expect(await up.finish((_) {}), 'scan1');
    expect(server.started, {'scan1'});
    expect(server.scans['scan1'], all);
    expect(await File('${walk.dir.path}.unsent').exists(), isFalse);
  });

  test('refused pieces and a lost file are sent again', () async {
    server
      ..refusePieces = 2
      ..loses = 'motion.csv.gz';
    up.begin();
    await record(15);
    await walk.end();
    await up.finish((_) {});
    expect(server.started, {'scan1'});
    expect(server.scans['scan1'], await walk.files());
  });

  test('a scan left in the middle leaves nothing on the server', () async {
    up.begin();
    await record(15);
    up.cancel();
    await Future<void>.delayed(const Duration(milliseconds: 500));
    expect(server.deleted, {'scan1'});
    expect(server.scans, isEmpty);
  });

  test('without the server during the walk, the scan goes up when the app opens again', () async {
    server.away = true;
    up.begin();
    await record(12);
    await walk.end();
    unawaited(up.finish((_) {}).then((_) {}, onError: (Object _) {})); // (left behind: its server never comes back)
    await Future<void>.delayed(const Duration(milliseconds: 300));
    expect(await File('${walk.dir.path}.unsent').exists(), isTrue);
    // a second folder without its end (left in the middle) is not sent
    await Directory('${base.path}/walk/20261222-110000/input').create(recursive: true);
    await File('${base.path}/walk/20261222-110000.unsent').writeAsString('');
    final back = await _Server.start();
    addTearDown(back.close);
    final walks = Directory('${base.path}/walk'), api = LimbScanApi(back.url);
    expect(await WalkUpload.resend(walks, api), 1);
    expect(back.started, {'scan1'});
    expect(back.scans['scan1'], await walk.files());
    // the app closed between the start and its answer: not sent again
    await File('${walk.dir.path}.unsent').writeAsString('scan1');
    expect(await WalkUpload.resend(walks, api), 0);
    expect(back.scans, hasLength(1));
  });

  test('deleted on the server meanwhile: sent as a new scan', () async {
    up.begin();
    await record(15);
    await walk.end();
    server.scans.remove('scan1');
    final id = await up.finish((_) {});
    expect(server.started, {id});
    expect(server.scans[id], await walk.files());
  });
}
