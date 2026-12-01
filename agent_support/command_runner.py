"""Bound the lifetime of an agent command inside its long-running container."""

import argparse
import os
import signal
import subprocess
import sys


def run_command(command: list[str], payload: str, timeout: float) -> int:
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(payload, timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()
        print("Agent command exceeded its timeout or was interrupted", file=sys.stderr)
        return 124
    sys.stdout.write(stdout)
    sys.stderr.write(stderr)
    return process.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.timeout <= 0:
        parser.error("A command and positive timeout are required")
    sys.exit(run_command(args.command, sys.stdin.read(), args.timeout))


if __name__ == "__main__":
    main()
