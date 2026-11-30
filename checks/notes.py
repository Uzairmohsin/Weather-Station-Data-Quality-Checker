"""Read maintenance note lines that name a station."""
import re


def maintenance_lines(folder, stations):
    """Note lines mentioning a station ID or name, as 'file:line: text'."""
    out = {s: [] for s in stations}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        for number, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for sid, info in stations.items():
                keys = [sid, str(info["meta"].get("name", ""))]
                if any(k and re.search(rf"(?<!\w){re.escape(k)}(?!\w)", line, re.I)
                       for k in keys):
                    out[sid].append(f"{path.name}:{number}: {line.strip()}")
    return out
