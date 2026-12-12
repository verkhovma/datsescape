"""Entry point: python run_bot.py [--env test|prod] [--max-turns N] [--dry-run]

The team token is read from --token, the DATS_TOKEN environment variable,
or a local ``.env`` file next to this script (see ``.env.example``).
Never commit a real token to the repository, and never paste it into chat.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from datsescape_bot.client import GameClient
from datsescape_bot.runner import Runner
from datsescape_bot.strategy import Strategy

BASE_URLS = {
    "test": "https://games-test.datsteam.dev",
    "prod": "https://games.datsteam.dev",
}

_PLACEHOLDER_TOKENS = {"", "ВСТАВЬ_ТОКЕН_СЮДА", "your_token_here", "xxx", "..."}


def load_dotenv(path: str = ".env") -> None:
    """Load KEY=value pairs from a local .env file into os.environ.

    Existing environment variables win.  This is a tiny stdlib parser for
    the single-token use case, not a general dotenv implementation.
    """
    if not os.path.isfile(path):
        return
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DatsEscape contest bot")
    parser.add_argument("--env", choices=sorted(BASE_URLS), default="test",
                        help="which server to play on (default: test)")
    parser.add_argument("--base-url", default=None,
                        help="explicit base URL, overrides --env "
                             "(e.g. http://games-test.datsteam.dev)")
    parser.add_argument("--token", default=None,
                        help="team token (default: $DATS_TOKEN)")
    parser.add_argument("--max-turns", type=int, default=None,
                        help="stop after N turns (default: run forever)")
    parser.add_argument("--dry-run", action="store_true",
                        help="plan and log moves, but do not POST them")
    parser.add_argument("--no-wait", action="store_true",
                        help="do not politely wait for the next round start "
                             "(retry arena every second instead)")
    parser.add_argument("--viz", action="store_true",
                        help="write viz_state.json for viz.html every --viz-every turns")
    parser.add_argument("--viz-every", type=int, default=5,
                        help="viz snapshot period in turns (default: 5)")
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("run_bot")

    load_dotenv()
    token = args.token or os.environ.get("DATS_TOKEN") or os.environ.get("TOKEN") or ""
    if token.strip() in _PLACEHOLDER_TOKENS:
        log.error("токен не задан: впиши настоящий токен команды в файл .env "
                  "рядом с run_bot.py (строка DATS_TOKEN=..., образец в .env.example) "
                  "или задай переменную окружения DATS_TOKEN. "
                  "Если токена ещё нет — его выдаёт конкурсный бот @DatsHackathonsBot "
                  "при регистрации команды.")
        return 2

    base_url = args.base_url or BASE_URLS[args.env]
    log.info("connecting to %s (dry_run=%s, max_turns=%s)",
             base_url, args.dry_run, args.max_turns)

    client = GameClient(base_url, token, timeout=args.timeout)
    try:
        rounds = client.get_rounds()
        log.info("rounds: %s", rounds)
    except Exception as exc:
        log.warning("could not fetch /api/rounds at startup: %r "
                    "(continuing; the main loop will resync)", exc)

    runner = Runner(client, Strategy(), dry_run=args.dry_run,
                    max_turns=args.max_turns,
                    wait_for_round=not args.no_wait,
                    viz_path="viz_state.json" if args.viz else None,
                    viz_every=args.viz_every)
    turns = runner.run()
    log.info("finished after %d turns", turns)
    return 0


if __name__ == "__main__":
    sys.exit(main())
