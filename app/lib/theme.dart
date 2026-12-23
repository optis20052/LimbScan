import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

/// Spentys brand colours (the variables of spentys.com), light paper with navy text and pink for the one thing to press.
class C {
  static const bg = Color(0xFFFAFBFC); // neutral 10
  static const surface = Colors.white;
  static const line = Color(0xFFD8E5EF); // neutral 20
  static const text = Color(0xFF223750); // neutral 100
  static const muted = Color(0xFF40546C); // neutral 80
  static const faint = Color(0xFF6883A5); // neutral 60
  static const deep = Color(0xFF172A41); // neutral 120: the dark panels, the camera screens

  static const primary = Color(0xFFE6337C);
  static const rose = Color(0xFFF2649E); // the pink on dark panels
  static const blush = Color(0xFFFFF5F9);
  static const blue = Color(0xFF6194BC);
  static const sky = Color(0xFF8CB8DA);
  static const ice = Color(0xFFACCEE9);
  static const frost = Color(0xFFEFF5FA); // tiles on white

  // states: the plain colour on dark and over the camera, the Text one on light surfaces
  static const good = Color(0xFF45D09E), goodText = Color(0xFF027A48), goodSoft = Color(0xFFE8FFF7);
  static const amber = Color(0xFFFFB938), amberText = Color(0xFF8A5500), amberSoft = Color(0xFFFFF5DF);
  static const red = Color(0xFFE95267), redText = Color(0xFFB42318), redSoft = Color(0xFFFEF3F2);

  // the drawn limbs
  static const limb = Color(0xFFCFE2F2), limbLine = Color(0xFF6194BC);
}

/// The website's two typefaces: Clash Grotesk for headings and numbers, General Sans for everything read.
const kDisplay = 'ClashGrotesk', kText = 'GeneralSans';

TextStyle display(double size, {FontWeight weight = FontWeight.w500, Color color = C.text, double height = 1.1}) =>
    TextStyle(fontFamily: kDisplay, fontSize: size, fontWeight: weight, color: color, height: height, letterSpacing: -0.01 * size);

ThemeData buildTheme() {
  final scheme = ColorScheme.fromSeed(
    seedColor: C.primary,
    primary: C.primary,
    onPrimary: Colors.white,
    secondary: C.blue,
    surface: C.surface,
    onSurface: C.text,
    outline: C.line,
    error: C.redText,
  );
  final button = RoundedRectangleBorder(borderRadius: BorderRadius.circular(18));
  const buttonText = TextStyle(fontFamily: kDisplay, fontSize: 18, fontWeight: FontWeight.w500, letterSpacing: 0.1);
  final field = OutlineInputBorder(borderRadius: BorderRadius.circular(16), borderSide: const BorderSide(color: C.line));
  return ThemeData(
    useMaterial3: true,
    colorScheme: scheme,
    fontFamily: kText,
    scaffoldBackgroundColor: C.bg,
    splashFactory: InkSparkle.splashFactory,
    appBarTheme: AppBarTheme(
      backgroundColor: C.bg,
      foregroundColor: C.text,
      elevation: 0,
      scrolledUnderElevation: 0,
      centerTitle: false,
      titleTextStyle: display(22),
      systemOverlayStyle: kLightBars,
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(
        minimumSize: const Size.fromHeight(58),
        backgroundColor: C.primary,
        foregroundColor: Colors.white,
        disabledBackgroundColor: C.line,
        disabledForegroundColor: C.faint,
        shape: button,
        textStyle: buttonText,
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(
        minimumSize: const Size.fromHeight(54),
        foregroundColor: C.text,
        side: const BorderSide(color: C.sky),
        shape: button,
        textStyle: buttonText.copyWith(fontSize: 17),
      ),
    ),
    textButtonTheme: TextButtonThemeData(
      style: TextButton.styleFrom(
        foregroundColor: C.muted,
        minimumSize: const Size(48, 48),
        textStyle: const TextStyle(fontFamily: kText, fontSize: 15, fontWeight: FontWeight.w600),
      ),
    ),
    dialogTheme: DialogThemeData(
      backgroundColor: C.surface,
      surfaceTintColor: Colors.transparent,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(28)),
      titleTextStyle: display(23),
      contentTextStyle: const TextStyle(fontFamily: kText, fontSize: 15.5, height: 1.45, color: C.muted),
      actionsPadding: const EdgeInsets.fromLTRB(20, 4, 20, 18),
    ),
    snackBarTheme: SnackBarThemeData(
      backgroundColor: C.deep,
      behavior: SnackBarBehavior.floating,
      contentTextStyle: const TextStyle(fontFamily: kText, fontSize: 15, color: Colors.white),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
    ),
    switchTheme: SwitchThemeData(
      thumbColor: const WidgetStatePropertyAll(Colors.white),
      trackColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? C.primary : const Color(0xFFB9CBDB)),
      trackOutlineColor: const WidgetStatePropertyAll(Colors.transparent),
    ),
    progressIndicatorTheme: const ProgressIndicatorThemeData(color: C.primary),
    textTheme: TextTheme(
      headlineLarge: display(34, height: 1.05),
      headlineMedium: display(28),
      headlineSmall: display(24, height: 1.15),
      titleLarge: display(20, height: 1.2),
      titleMedium: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600, color: C.text, height: 1.3),
      bodyLarge: const TextStyle(fontSize: 16, height: 1.45, color: C.text),
      bodyMedium: const TextStyle(fontSize: 14.5, height: 1.45, color: C.muted),
      bodySmall: const TextStyle(fontSize: 13, height: 1.4, color: C.muted),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: C.bg,
      border: field,
      enabledBorder: field,
      focusedBorder: field.copyWith(borderSide: const BorderSide(color: C.primary, width: 2)),
    ),
  );
}

/// Status and navigation bars: dark icons on the paper, light ones over the camera.
const kLightBars = SystemUiOverlayStyle(
  statusBarColor: Colors.transparent,
  statusBarIconBrightness: Brightness.dark,
  statusBarBrightness: Brightness.light,
  systemNavigationBarColor: C.bg,
  systemNavigationBarIconBrightness: Brightness.dark,
);
const kDarkBars = SystemUiOverlayStyle(
  statusBarColor: Colors.transparent,
  statusBarIconBrightness: Brightness.light,
  statusBarBrightness: Brightness.dark,
  systemNavigationBarColor: C.deep,
  systemNavigationBarIconBrightness: Brightness.light,
);
