# SPDX-FileCopyrightText: Copyright (c) 2026 SpaceAI
# SPDX-License-Identifier: Apache-2.0
import math
import pathlib
import re
import subprocess
import sys

import pytest

EXAMPLES_DIR = pathlib.Path(__file__).resolve().parent.parent / "examples"
EXAMPLES = sorted(EXAMPLES_DIR.glob("*.py"))
_STRESS_LINE_RE = re.compile(
    r"^(?P<label>[^:]+?)\s*:\s*(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+Pa$"
)
_EXPECTED_LAWS = ("Yeoh", "Mooney-Rivlin", "Ogden")


def test_examples_exist():
    assert len(EXAMPLES) > 0


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.name)
def test_example_runs(script):
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    if script.name == "constitutive_law.py":
        output_val = float(result.stdout.strip())
        assert 1.3e5 <= output_val <= 1.5e5
    elif script.name == "compare_constitutive_laws.py":
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        seen: dict[str, float] = {}
        duplicates: list[str] = []
        for line in lines:
            match = _STRESS_LINE_RE.match(line)
            assert match is not None, f"Unexpected output line: {line!r}"
            label = match.group("label").strip()
            value = float(match.group("value"))
            if label in seen:
                duplicates.append(label)
            seen[label] = value
        assert not duplicates, f"Duplicate law entries: {duplicates}"
        assert set(seen) == set(_EXPECTED_LAWS), f"Got laws: {list(seen)}"
        for label, value in seen.items():
            assert math.isfinite(value) and value > 0, (
                f"{label} stress must be finite and positive, got {value!r}"
            )
