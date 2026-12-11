"""The entry point."""

from __future__ import annotations

from qlab.cli.args import parser
from qlab.cli.run import cmd_experiment
from qlab.cli.status import cmd_status


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "status":
        return cmd_status(args)
    args.experiment = args.command
    return cmd_experiment(args)
