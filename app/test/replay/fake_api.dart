import 'dart:async';
import 'dart:io';

import 'package:limbscan/api/limbscan_api.dart';

/// The server for a replay: takes everything, keeps count, never processes (start never answers, so the scan
/// screen stays where a real one would hand over to the result page).
class FakeApi extends LimbScanApi {
  FakeApi() : super('http://replay.invalid');

  int frames = 0;
  bool started = false, deleted = false;

  @override
  Future<String> createScan(String name, {String? group, bool quick = false, bool walk = false}) async => 'replay';
  @override
  Future<void> uploadFrame(String scanId, File jpeg, Map<String, Object> meta, {int retries = 5}) async => frames++;
  @override
  Future<void> sendLog(String session, String text) async {}
  @override
  Future<void> uploadMotion(String scanId, String path) async {}
  @override
  Future<void> uploadTrace(String path, String name) async {}
  @override
  Future<void> delete(String scanId) async => deleted = true;
  @override
  Future<void> start(String scanId, {Map<String, Object>? arm}) {
    started = true;
    return Completer<void>().future;
  }
}
