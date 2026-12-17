/// The scan "flight recorder": what the app saw (camera tracking, hands, its calls to the native side) and what it did
/// (stages, hints, speech, photos), frame by frame, so a real walk can be replayed through the app's logic later
/// (test/replay). Optional at two levels:
///  * build: `--dart-define=LIMBSCAN_TRACE=false` leaves it out of a production build ([traceBuild]);
///  * run: the "Record walks" switch in Settings (AppConfig.trace).
/// The rest of the app only knows [Trace]: with recording off it gets [NoTrace], which does nothing.
library;

/// Recording can exist in this build at all.
const traceBuild = bool.fromEnvironment('LIMBSCAN_TRACE', defaultValue: true);

/// One recording session (one scan screen).
abstract class Trace {
  /// Something the app decided or did: [kind] e.g. 'stage', 'hint', 'say', 'shot', 'plan'; [data] JSON-able.
  void mark(String kind, [Map<String, Object?> data = const {}]);

  /// Keeps a copy of a file with the recording (e.g. a photo the app refused), named [name]; the original is the
  /// caller's.
  Future<void> attach(String path, String name);

  /// The end of the session: [outcome] 'finished', 'cancelled' or 'left'. Saves the recording and sends it on.
  Future<void> close({required String outcome, String? scanId});
}

/// Recording off.
class NoTrace implements Trace {
  const NoTrace();
  @override
  void mark(String kind, [Map<String, Object?> data = const {}]) {}
  @override
  Future<void> attach(String path, String name) async {}
  @override
  Future<void> close({required String outcome, String? scanId}) async {}
}
