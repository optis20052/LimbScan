import 'package:limb_capture/limb_capture.dart';

bool _installAsked = false;

const _cannotScan = 'This device cannot scan: it does not support ARCore (Google Play Services for AR), '
    'which only installs on devices Google has certified.';

/// Null when AR is ready to scan, else what to tell the user.
///
/// A device ARCore does not support can still answer `install_required`: the Play Store then opens and says the
/// device isn't compatible (Honor MagicPad, 12 Nov). So the first time the install is offered; when it is still
/// missing on the next try, the device is called unsupported.
Future<String?> arBlocker() async {
  var ar = await LimbCapture.checkAvailability();
  if (ar == 'install_required') {
    if (_installAsked) return _cannotScan;
    _installAsked = true;
    try {
      if (await LimbCapture.requestInstall()) ar = await LimbCapture.checkAvailability();
    } catch (_) {
      return _cannotScan; // ARCore itself refused the install: device not compatible
    }
    if (ar == 'install_required') {
      return 'Install Google Play Services for AR from the Play Store, then try again. '
          "If the Play Store says this device isn't compatible, it cannot scan.";
    }
  }
  if (ar == 'supported') return null;
  if (ar == 'unsupported') return _cannotScan;
  return 'AR is still being checked. Try again in a moment.';
}
