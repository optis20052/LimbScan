import 'dart:convert';
import 'dart:io';

/// A recording (lib/trace) read back: one JSON object a line, gzipped or not.
class TraceFile {
  TraceFile(this.name, this.lines);

  final String name;
  final List<Map<String, dynamic>> lines;

  static TraceFile load(String path) {
    List<int> bytes = File(path).readAsBytesSync();
    if (path.endsWith('.gz')) bytes = gzip.decode(bytes);
    return TraceFile(path.split('/').last, [
      for (final l in const LineSplitter().convert(utf8.decode(bytes)))
        if (l.trim().isNotEmpty) jsonDecode(l) as Map<String, dynamic>,
    ]);
  }

  Map<String, dynamic> get head => lines.firstWhere((l) => l['k'] == 'head');
  Map<String, dynamic> get meta => Map<String, dynamic>.from(head['meta'] as Map? ?? const {});
  int get t0 => head['w'] as int;
  Iterable<Map<String, dynamic>> of(String k) => lines.where((l) => l['k'] == k);
  Map<String, dynamic>? get end {
    for (final l in lines.reversed) {
      if (l['k'] == 'end') return l;
    }
    return null;
  }

  int get lastW => lines.isEmpty ? t0 : lines.map((l) => l['w'] as int? ?? t0).reduce((a, b) => a > b ? a : b);

  void save(String path) {
    final text = lines.map(jsonEncode).join('\n');
    File(path).writeAsBytesSync(path.endsWith('.gz') ? gzip.encode(utf8.encode(text)) : utf8.encode(text));
  }
}
