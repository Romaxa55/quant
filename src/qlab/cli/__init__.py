"""qlab command line."""

from __future__ import annotations

# ruff: noqa: F401

from qlab.cli.app import (
    main,
)
from qlab.cli.args import (
    parser,
)

from qlab.cli.build import (
    DEFAULT_WINDOW,
    _build,
    _decoder,
    _ints,
    _preps,
    _utc_seconds,
    _window,
)
from qlab.cli.offline import (
    _clock_from_run,
    _fdnc_from_run,
    _fdnc_stim,
    _ladder_from_run,
    _listen_from_run,
    _phone_from_run,
    _whisper_from_run,
)
from qlab.cli.run import (
    _resume_qi,
    cmd_experiment,
)
from qlab.cli.runs import (
    _finite,
    _save,
    _shots_record,
    _write_json,
    runs_dir,
)
from qlab.cli.status import (
    cmd_status,
)
