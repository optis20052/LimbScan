import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';

class ScanSummary {
  ScanSummary(this.id, this.name, this.stage, this.created, this.summary, {String? group, this.agreed, this.warning})
      : group = group ?? id;

  factory ScanSummary.fromJson(Map<String, dynamic> j) => ScanSummary(
        j['id'] as String,
        (j['name'] ?? j['id']) as String,
        (j['stage'] ?? 'capturing') as String,
        DateTime.fromMillisecondsSinceEpoch(((j['created'] as num?) ?? 0).toInt() * 1000),
        j['summary'] as Map<String, dynamic>?,
        group: j['group'] as String?,
        agreed: j['agreed'] as Map<String, dynamic>?,
        warning: j['warning'] as Map<String, dynamic>?,
      );

  final String id;
  final String name;
  final String stage;
  final DateTime created;
  final Map<String, dynamic>? summary;

  /// The scans of one arm share a group; the server compares their sizes (see [Agreed]).
  final String group;
  final Map<String, dynamic>? agreed;

  /// Set when the size of this scan cannot be relied on: {kind: tracking, shift_mm} (the phone's tracking lost its
  /// place during the scan).
  final Map<String, dynamic>? warning;

  double? get wristGirth => (summary?['wrist_girth_mm'] as num?)?.toDouble();
}

class ScanStatus {
  ScanStatus(this.stage, this.progress, this.error, this.photos, {this.summary, this.measurements, this.agreed, this.group, this.warning});

  final String stage;
  final double progress;
  final String? error;
  final int photos;
  final Map<String, dynamic>? summary;
  final Map<String, dynamic>? measurements;

  /// The size the scans of this arm agree on: {state: agreed | more | disagree, scans, agreeing, want, factor (this
  /// scan's size over the agreed one), agrees, girths: {wrist: {scan_mm, agreed_mm}, ...}}; null until processed.
  final Map<String, dynamic>? agreed;
  final String? group;
  final Map<String, dynamic>? warning; // see ScanSummary.warning

  double? value(String k) => (summary?[k] as num?)?.toDouble();

  bool get done => stage == 'done';
  bool get failed => stage == 'failed';
}

/// Client for the LimbScan server REST API (the same API the web app uses).
class LimbScanApi {
  LimbScanApi(String baseUrl)
      : _dio = Dio(BaseOptions(baseUrl: baseUrl, connectTimeout: const Duration(seconds: 10),
            receiveTimeout: const Duration(seconds: 60), sendTimeout: const Duration(seconds: 120)));

  final Dio _dio;

  Future<bool> ping() async {
    try {
      final r = await _dio.get('/api/scans');
      return r.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  /// [group]: the group of an earlier scan of the same arm ("Scan the same arm again"); the server then settles one
  /// size from the scans that agree.
  /// [walk]: a walk-around scan (its files then go up with [uploadPiece]).
  Future<String> createScan(String name, {String? group, bool quick = false, bool walk = false}) async {
    final r = await _dio.post('/api/scans',
        data: FormData.fromMap({'name': name, 'group': ?group, if (quick) 'quick': '1', if (walk) 'mode': 'walk'}));
    return r.data['id'] as String;
  }

  /// Files of a walk-around scan sent while it is being taken (capture/walk_upload.dart); the server knows each one's
  /// place by its name, and one sent again replaces itself.
  Future<void> uploadPiece(String scanId, List<File> files) async {
    final form = FormData();
    for (final f in files) {
      form.files.add(MapEntry('files', await MultipartFile.fromFile(f.path, filename: f.uri.pathSegments.last)));
    }
    await _dio.post('/api/scans/$scanId/piece',
        data: form, options: Options(sendTimeout: const Duration(seconds: 40), receiveTimeout: const Duration(seconds: 20)));
  }

  /// Process a walk-around scan sent in pieces. [files]: every file the phone has and its size. Returns the names of those
  /// the server does not have whole; it has started only when there are none.
  Future<List<String>> startWalk(String scanId, Map<String, int> files) async {
    final r = await _dio.post('/api/scans/$scanId/start', data: FormData.fromMap({'files': jsonEncode(files)}));
    return [for (final n in (r.data['missing'] as List?) ?? const []) '$n'];
  }

  /// Upload one photo with its AR metadata (pose + intrinsics). Retries on network errors.
  /// A photo is ~0.7 MB: if a request has not finished in 25 s it is hung (tunnel hiccup), not slow. Give up on
  /// that attempt quickly and retry, instead of waiting minutes. The server overwrites a re-sent photo.
  Future<void> uploadFrame(String scanId, File jpeg, Map<String, Object> meta, {int retries = 5}) async {
    for (var attempt = 0;; attempt++) {
      try {
        await _dio.post('/api/scans/$scanId/files',
            data: FormData.fromMap({
              'files': await MultipartFile.fromFile(jpeg.path, filename: jpeg.uri.pathSegments.last),
              'meta': jsonEncode(meta),
            }),
            options: Options(sendTimeout: const Duration(seconds: 25), receiveTimeout: const Duration(seconds: 25)));
        return;
      } on DioException {
        if (attempt >= retries) rethrow;
        await Future<void>.delayed(Duration(milliseconds: 500 * (attempt + 1)));
      }
    }
  }

  /// The phone's log for a scan session (replaces what was sent before for the same [session]).
  Future<void> sendLog(String session, String text) =>
      _dio.post('/api/log', data: FormData.fromMap({'session': session, 'text': text}));

  /// The phone's raw motion during the scan: the server checks the model's size against it.
  Future<void> uploadMotion(String scanId, String path) async => _dio.post('/api/scans/$scanId/motion',
      data: FormData.fromMap({'file': await MultipartFile.fromFile(path, filename: 'motion.csv.gz')}));

  /// A scan session's recording (see lib/trace): kept on the server under its file name, for replaying the walk.
  Future<void> uploadTrace(String path, String name) async => _dio.post('/api/traces',
      data: FormData.fromMap({'file': await MultipartFile.fromFile(path, filename: name)}));

  Future<void> reportCrash(String text) => _dio.post('/api/crash', data: FormData.fromMap({'text': text}));

  /// Process the scan. [arm]: the arm cylinder as finally placed ({a, b, r}, AR world metres): the server cuts every
  /// photo out with it.
  Future<void> start(String scanId, {Map<String, Object>? arm}) => _dio.post('/api/scans/$scanId/start',
      data: arm == null ? null : FormData.fromMap({'arm': jsonEncode(arm)}));

  Future<void> delete(String scanId) => _dio.delete('/api/scans/$scanId');

  Future<List<ScanSummary>> listScans() async {
    final r = await _dio.get('/api/scans');
    return (r.data as List).map((e) => ScanSummary.fromJson(e as Map<String, dynamic>)).toList();
  }

  Future<ScanStatus> status(String scanId) async {
    // (a short wait: the result screen asks every half second, one question at a time)
    final r = await _dio.get('/api/scans/$scanId', options: Options(receiveTimeout: const Duration(seconds: 8)));
    final s = r.data['status'] as Map<String, dynamic>;
    return ScanStatus(s['stage'] as String, ((s['progress'] as num?) ?? 0).toDouble(), s['error'] as String?,
        (r.data['n_input'] as num?)?.toInt() ?? 0,
        summary: s['summary'] as Map<String, dynamic>?, measurements: r.data['measurements'] as Map<String, dynamic>?,
        agreed: r.data['agreed'] as Map<String, dynamic>?, group: r.data['group'] as String?,
        warning: r.data['warning'] as Map<String, dynamic>?);
  }

  /// The finished model (a GLB file) for drawing it in the app.
  Future<Uint8List> model(String scanId) async {
    final r = await _dio.get<List<int>>('/api/scans/$scanId/file/result/limb.glb',
        options: Options(responseType: ResponseType.bytes, receiveTimeout: const Duration(seconds: 120)));
    return Uint8List.fromList(r.data!);
  }

  String fileUrl(String scanId, String name) => '${_dio.options.baseUrl}/api/scans/$scanId/file/result/$name';

  String get baseUrl => _dio.options.baseUrl;

  String resultPageUrl(String scanId) => '${_dio.options.baseUrl}/#/scan/$scanId';
}
