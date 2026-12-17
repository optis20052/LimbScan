import 'package:clock/clock.dart';

/// The app's "now" in milliseconds. Through package:clock, so a test or a replay can run the app on its own time
/// (flutter_test's fake time drives it); in the app it is the wall clock.
int nowMs() => clock.now().millisecondsSinceEpoch;
