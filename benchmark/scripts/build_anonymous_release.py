from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
from pathlib import Path


EXCLUDE = {
    "local_artifacts",
    "private_actions",
    "__pycache__",
    ".pytest_cache",
    "build",
    "mlat_bench.egg-info",
    "release",
    "revalidation",
    "anonymous_release",
    "anonymous_release_final",
    "dist",
}
EXCLUDE_FILES = {
    "aiops_paper_acceptance_reference.py",
    "aiops_paper_legacy_reference.py",
    "gaia_paper_legacy_reference.py",
    "gaia_paper_metric_correction_reference.py",
}
FORBIDDEN = [
    base64.b64decode(value).decode("utf-8")
    for value in [
        "aGFpdGhhbQ==", "YWwtc2F0YWk=", "cmFpbmVlbg==",
        "bGl0ZXJhdHVyZV9yZXZpZXdfcmVzZWFjaF9wcm9ncmVzc19uZXh0X2NoYXQ=",
    ]
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an identity-clean MLAT-Bench review archive")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    args = parser.parse_args()
    source = args.source.resolve()
    if not (source / "pyproject.toml").exists():
        raise SystemExit("--source must point to an MLAT-Bench source checkout")
    target = args.output / "mlat-bench-anonymous"
    if target.exists(): shutil.rmtree(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(*EXCLUDE, *EXCLUDE_FILES, "*.pyc", "*.zip"))
    (target / "CITATION.cff").write_text(
        'cff-version: 1.2.0\nmessage: "Citation withheld for double-anonymous review."\n'
        'title: "MLAT-Bench: Multi-Level Adaptive Tracing Benchmark"\ntype: software\n'
        'version: 0.3.0-rc3\nauthors:\n  - name: "Anonymous Authors"\nlicense: MIT\n', encoding="utf-8")
    license_path = target / "LICENSE"
    identity = FORBIDDEN[0].title() + " " + FORBIDDEN[1].title()
    license_path.write_text(license_path.read_text(encoding="utf-8").replace("Copyright (c) 2026 " + identity, "Copyright (c) 2026 Anonymous Authors"), encoding="utf-8")
    violations = []
    manifest = []
    for path in sorted(p for p in target.rglob("*") if p.is_file()):
        relative = path.relative_to(target).as_posix()
        data = path.read_bytes()
        if path.suffix.lower() in {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".csv", ".cff"} or path.name == "LICENSE":
            text = data.decode("utf-8", errors="ignore").lower()
            for token in FORBIDDEN:
                if token in text: violations.append(f"{relative}:{token}")
        manifest.append({"path": relative, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    if violations:
        raise SystemExit("anonymous release contains identity/path tokens: " + ", ".join(violations))
    (target / "ANONYMOUS_RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    archive = shutil.make_archive(str(args.output / "mlat-bench-v0.3.0-rc3-anonymous"), "zip", target)
    print(archive)


if __name__ == "__main__":
    main()
