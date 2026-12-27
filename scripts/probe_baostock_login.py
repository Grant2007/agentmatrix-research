# -*- coding: utf-8 -*-
"""One-shot baostock login probe — exit 0 if the account can still log in.

Why: when baostock answers `10001011 黑名单用户`, the fetch script would burn
~100 login attempts per round (3 tries x 5 relogins per code) and keep the ban
alive. The loop runner calls this first and just sleeps instead.
"""
from __future__ import annotations

import sys


def main() -> int:
    import baostock as bs

    r = bs.login()
    ok = getattr(r, "error_code", "1") == "0"
    print(f"login_ok={int(ok)} error_code={getattr(r, 'error_code', '')} "
          f"error_msg={getattr(r, 'error_msg', '')}")
    if ok:
        bs.logout()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
