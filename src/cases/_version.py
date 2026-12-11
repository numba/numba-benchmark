"""Numba version parsing and specifier matching.

Stdlib only: the registry and the tests must import without numpy or numba.
"""

import re
import subprocess

_VERSION = re.compile(r"^\s*(\d+(?:\.\d+)*)")
_CLAUSE = re.compile(r"^(==|!=|<=|>=|<|>)\s*(\d+(?:\.\d+)*)$")


def parse_version(version):
    """Return the numeric prefix of *version* as an integer tuple.

    ``0.62.0dev0``, ``0.62.0rc1``, ``0.62.0.post1`` and ``0.62.0+local`` all
    parse as ``(0, 62, 0)``. A version without a numeric prefix raises.
    """
    if not isinstance(version, str):
        raise TypeError(f"numba version must be a string, got {version!r}")
    match = _VERSION.match(version)
    if match is None:
        raise ValueError(f"cannot parse a numeric prefix from numba {version!r}")
    return tuple(int(part) for part in match.group(1).split("."))


def parse_spec(spec):
    """Parse ``">=0.55,<0.60"`` into ``[(op, version_tuple), ...]``."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(
            f"numba version specifier must be a non-empty string, got {spec!r}"
        )
    clauses = []
    for part in spec.split(","):
        match = _CLAUSE.match(part.strip())
        if match is None:
            raise ValueError(
                f"malformed numba version specifier {spec!r}: {part.strip()!r}"
            )
        version = tuple(int(piece) for piece in match.group(2).split("."))
        clauses.append((match.group(1), version))
    return clauses


def compare(left, right):
    """Compare two integer tuples, zero-padding the shorter one."""
    width = max(len(left), len(right))
    left = left + (0,) * (width - len(left))
    right = right + (0,) * (width - len(right))
    return (left > right) - (left < right)


def _holds(operator, installed, wanted):
    result = compare(installed, wanted)
    if operator == "==":
        return result == 0
    if operator == "!=":
        return result != 0
    if operator == "<=":
        return result <= 0
    if operator == ">=":
        return result >= 0
    if operator == "<":
        return result < 0
    return result > 0


def matches(spec, version):
    """Return whether *version* satisfies every clause in *spec*."""
    installed = parse_version(version)
    return all(_holds(op, installed, wanted) for op, wanted in parse_spec(spec))


_POST_TAG = re.compile(r"^\d+(?:\.\d+)*(?:[a-z]+\d*)?\+(\d+)\.g([0-9a-f]{7,})")


def git_revision(version):
    """Return the commit hash of a ``<base>+N.g<hash>`` version, else ``None``."""
    match = _POST_TAG.match(version)
    return match.group(2) if match else None


def resolve_version(version, source_dir):
    """Return the true release version for *version* in *source_dir*.

    A checkout built without its tag metadata makes versioneer emit
    ``<fallback-base>+N.g<hash>`` (e.g. ``0.54.0dev0+9358.g380b899bb``); the
    base then names a stale release series and version gates such as
    ``>=0.67`` wrongly skip newer cases. When *source_dir* is a git checkout
    containing *version*'s commit, ``git describe`` recovers the real series
    (e.g. ``0.69.0dev1-207-g380b899bb``). Otherwise *version* is returned
    unchanged.
    """
    revision = git_revision(version)
    if revision is None:
        return version
    try:
        described = subprocess.run(
            ["git", "-C", str(source_dir), "describe", "--tags", "--match", "0.*", revision],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return version
    described = re.sub(r"-\d+-g[0-9a-f]+(-dirty)?$", "", described)
    return described if _VERSION.match(described) else version

