import 'package:shared_preferences/shared_preferences.dart';

/// App settings (persisted). The server is the LimbScan reconstruction server (fixed Cloudflare tunnel address).
class AppConfig {
  AppConfig._(this._prefs);

  static const defaultServer = 'https://limbscan.yori.to';
  final SharedPreferences _prefs;

  static Future<AppConfig> load() async => AppConfig._(await SharedPreferences.getInstance());

  String get serverUrl {
    final saved = _prefs.getString('server');
    // temporary quick-tunnel links (and the old PC address) are replaced by the fixed address
    final stale = saved == null || saved.contains('trycloudflare.com') || saved.contains('192.168.50.223');
    return (stale ? defaultServer : saved).replaceAll(RegExp(r'/+$'), '');
  }

  Future<void> setServerUrl(String v) => _prefs.setString('server', v.trim());

  String get pose => _prefs.getString('pose') ?? 'upright';
  Future<void> setPose(String v) => _prefs.setString('pose', v);

  /// The hand being scanned, 'left' or 'right' (the setup picture and the start point are drawn for it).
  String? get hand => _prefs.getString('hand');
  Future<void> setHand(String v) => _prefs.setString('hand', v);

  /// Scan a test object (e.g. a 3D-printed hand) instead of a person: the app follows the colour you tap.

  /// Record each scan session for replay (lib/trace); on while the app is being tuned.
  bool get trace => _prefs.getBool('trace') ?? true;
  Future<void> setTrace(bool v) => _prefs.setBool('trace', v);

  /// Test switch: the camera's focus held fixed during a scan instead of following the arm (softer photos; to see
  /// whether the phone tracks its own movement, and so the model's size, more steadily that way).
  bool get fixedFocus => _prefs.getBool('fixedFocus') ?? false;
  Future<void> setFixedFocus(bool v) => _prefs.setBool('fixedFocus', v);

  /// Quick scan: one photo at each of 8 places round the hand instead of 50+; the server fills in the shape with a
  /// network trained on full scans (backend limbscan/fvrun.py).
  bool get quickScan => _prefs.getBool('quickScan') ?? false;
  Future<void> setQuickScan(bool v) => _prefs.setBool('quickScan', v);

  /// The way of scanning chosen on the home screen last: 'walk' (walk-around, the standard since 22 Dec: a new key, so that
  /// phones that had 'guided' stored from before start with it too) or 'guided' (dots round the hand, AR).
  String get scanMode => _prefs.getString('scanWay') ?? 'walk';
  Future<void> setScanMode(String v) => _prefs.setString('scanWay', v);

  bool get voice => _prefs.getBool('voice') ?? true;
  Future<void> setVoice(bool v) => _prefs.setBool('voice', v);
}
