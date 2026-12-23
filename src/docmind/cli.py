"""The `docmind` command. It has one subcommand: create-user (ADR-0002).

    docmind create-user alice                      # asks for the password, no echo
    printf '%s\n' "$PW" | docmind create-user alice --password-stdin

It never imports `docmind.app`, so it does not boot the API.
"""

import argparse
import getpass
import sys

from docmind.config import Settings
from docmind.users import UserError, UserStore, users_db_path


def _read_password(from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\r\n")
    first = getpass.getpass("Password: ")
    if getpass.getpass("Repeat password: ") != first:
        raise UserError("the two passwords differ")
    return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docmind")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-user", help="add a user who can log in")
    create.add_argument("username")
    create.add_argument(
        "--password-stdin",
        action="store_true",
        help="read the password from the first line of stdin (for scripts)",
    )
    create.add_argument(
        "--db",
        help="SQLite file (default: docmind.db in the folder that holds the "
        "upload folder, DOCMIND_UPLOAD_DIR)",
    )
    args = parser.parse_args(argv)

    try:
        path = args.db or users_db_path(Settings().upload_dir)
        name = UserStore(path).create(
            args.username, _read_password(args.password_stdin)
        )
    except UserError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    sys.stdout.write(f"created user {name} in {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
