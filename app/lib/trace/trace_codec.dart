import 'dart:convert';
import 'dart:typed_data';

/// JSON for what crosses the native boundary: byte arrays as base64, non-finite numbers as strings (JSON has neither),
/// map keys as strings. [traceDecode] turns them back.
Object? traceEncode(Object? v) {
  if (v == null || v is bool || v is String || v is int) return v;
  if (v is double) return v.isFinite ? v : {'__num': v.toString()};
  if (v is Uint8List) return {'__b64': base64Encode(v)};
  if (v is Float32List || v is Float64List || v is Int32List || v is Int64List) {
    return [for (final x in v as List) traceEncode(x)];
  }
  if (v is Map) return {for (final e in v.entries) '${e.key}': traceEncode(e.value)};
  if (v is Iterable) return [for (final x in v) traceEncode(x)];
  return '$v';
}

Object? traceDecode(Object? v) {
  if (v is Map) {
    if (v.length == 1 && v['__b64'] is String) return base64Decode(v['__b64'] as String);
    if (v.length == 1 && v['__num'] is String) return double.parse(v['__num'] as String);
    return <Object?, Object?>{for (final e in v.entries) e.key: traceDecode(e.value)};
  }
  if (v is List) return [for (final x in v) traceDecode(x)];
  return v;
}
