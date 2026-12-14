#!/usr/bin/env python3
"""Manage RAPHI sign-in users. Each user gets their own access code.

  python scripts/raphi_user.py add alice@fund.com --role analyst
  python scripts/raphi_user.py add boss@fund.com --role admin --tenant local --tenant research
  python scripts/raphi_user.py reset alice@fund.com      # new code, old one stops working
  python scripts/raphi_user.py remove alice@fund.com
  python scripts/raphi_user.py list

The code is printed once. Only its scrypt hash is stored, in RAPHI_USERS_FILE
(default .secrets/raphi_users.json, mode 0600). Existing session tokens stay
valid until they expire; rotate the P-384 key to sign everyone out at once.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import user_store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("add", "reset"):
        p = sub.add_parser(name)
        p.add_argument("email")
        p.add_argument("--role", default=None, choices=sorted(user_store.VALID_ROLES))
        p.add_argument("--tenant", action="append", default=None)
    sub.add_parser("remove").add_argument("email")
    sub.add_parser("list")
    a = ap.parse_args()

    if a.cmd == "list":
        for email, rec in sorted(user_store.load_users().items()):
            print(f"{email}\t{rec.get('role')}\t{','.join(rec.get('tenants', []))}")
        return 0
    if a.cmd == "remove":
        ok = user_store.remove_user(a.email)
        print("removed" if ok else "no such user")
        return 0 if ok else 1

    existing = user_store.load_users().get(a.email.strip().lower(), {})
    if a.cmd == "reset" and not existing:
        print("no such user", file=sys.stderr)
        return 1
    code = user_store.upsert_user(
        a.email,
        role=a.role or existing.get("role", "analyst"),
        tenants=a.tenant or existing.get("tenants") or ["local"],
    )
    print(f"Access code for {a.email.strip().lower()} (shown once):\n\n  {code}\n")
    print(f"Stored hash in {user_store.users_path()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
