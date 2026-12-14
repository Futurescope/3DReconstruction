"""Distribute a reconstruction project and monitor a Windows run via OpenSSH."""

import argparse
import base64
import hashlib
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]


def powershell(target, script):
    script = (
        "$ErrorActionPreference = 'Stop'\n"
        "$ProgressPreference = 'SilentlyContinue'\n"
        "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)\n" + script
    )
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    return subprocess.check_output(
        ["ssh", *SSH, target, "powershell -NoProfile -NonInteractive -EncodedCommand " + encoded],
        encoding="utf-8",
        timeout=180,
    ).strip()


def package(archive, with_engine):
    files = [
        ROOT / name
        for name in ("README.md", "THIRD_PARTY_NOTICES.md", "pyproject.toml", "requirements.lock")
    ]
    files.extend((ROOT / "src/reconstruction").rglob("*.py"))
    files.extend(ROOT / "scripts" / name for name in ("setup.ps1", "reconstruct.ps1"))
    if with_engine:
        engine = ROOT / ".tools/openmvs-v2.4.0-cpu"
        if not (engine / "installation.json").is_file():
            raise FileNotFoundError(f"Install the CPU engine first: {engine}")
        files.extend(p for p in engine.rglob("*") if p.is_file() and p.suffix != ".log")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as packed:
        for path in sorted(files):
            packed.write(path, path.relative_to(ROOT).as_posix())
    with archive.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def deploy(target, directory, with_engine):
    with TemporaryDirectory() as folder:
        archive = Path(folder) / "project.zip"
        digest = package(archive, with_engine)
        powershell(target, f"New-Item -ItemType Directory -Path '{directory}' | Out-Null")
        subprocess.run(
            ["scp", *SSH, str(archive), f"{target}:{directory}/project.zip"],
            check=True,
            timeout=600,
        )
        powershell(
            target,
            f"""
            $zip = '{directory}/project.zip'
            if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne '{digest}') {{
                throw 'Archive checksum mismatch'
            }}
            Expand-Archive -LiteralPath $zip -DestinationPath '{directory}/project'
        """,
        )
    print(f"Deployed {directory}/project (SHA-256 {digest})")


def status(target, directory, tail):
    return json.loads(
        powershell(
            target,
            f"""
        $root = '{directory}'
        $report = Join-Path $root 'report.json'
        $log = Join-Path $root 'pipeline.log'
        $value = Get-Content -LiteralPath $report -Raw -Encoding UTF8 | ConvertFrom-Json
        $lines = @()
        if (Test-Path -LiteralPath $log) {{
            $lines = @(Get-Content -LiteralPath $log -Tail {tail} -Encoding UTF8 |
                ForEach-Object {{ $_.ToString() }})
        }}
        @{{status=$value.status; outputs=$value.outputs; error=$value.error; log=$lines}} |
            ConvertTo-Json -Compress -Depth 4
    """,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    send = commands.add_parser("deploy", help="Upload into a new Windows directory")
    send.add_argument("--with-cpu-engine", action="store_true")
    query = commands.add_parser("status", help="Read a reconstruction output directory")
    query.add_argument("--tail", type=int, default=10)
    query.add_argument("--watch", type=int, metavar="SECONDS", help="Poll until complete or failed")
    for command in (send, query):
        command.add_argument("target", help="SSH host or user@host")
        command.add_argument("directory", type=PureWindowsPath, help="Absolute remote path")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.][\w.@-]*", args.target):
        parser.error("Expected an SSH host or user@host")
    directory = args.directory.as_posix()
    if not re.fullmatch(r"[A-Za-z]:/[^'\r\n*?\[\]]+", directory) or ".." in args.directory.parts:
        parser.error("Use a Windows drive path such as E:/reconstruction/job")
    if args.command == "deploy":
        deploy(args.target, directory, args.with_cpu_engine)
        return 0
    if args.tail < 1 or (args.watch is not None and args.watch < 1):
        parser.error("--tail and --watch require positive integers")
    while True:
        info = status(args.target, directory, args.tail)
        print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
        if info["status"] == "failed":
            return 1
        if args.watch is None or info["status"] == "complete":
            return 0
        time.sleep(args.watch)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        sys.exit(str(error))
