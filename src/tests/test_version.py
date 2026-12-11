"""Tests for version gating; run with ``python -m unittest discover src``."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cases._version import git_revision, matches, resolve_version  # noqa: E402


class MatchesTest(unittest.TestCase):
    def test_release_semantics(self):
        self.assertTrue(matches(">=0.67", "0.67.0dev0"))
        self.assertTrue(matches(">=0.67", "0.69.0dev1"))
        self.assertFalse(matches(">=0.67", "0.66.0"))
        self.assertTrue(matches(">=0.55,<0.60", "0.58.0"))

    def test_stale_base_skips(self):
        stale = "0.54.0dev0+9358.g380b899bb"
        self.assertFalse(matches(">=0.67", stale))


class ResolveVersionTest(unittest.TestCase):
    def test_git_revision(self):
        self.assertEqual(
            git_revision("0.54.0dev0+9358.g380b899bb"), "380b899bb"
        )
        self.assertIsNone(git_revision("0.69.0dev1"))

    def test_plain_versions_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(resolve_version("0.68.1", directory), "0.68.1")

    def test_missing_checkout_falls_back(self):
        stale = "0.54.0dev0+9358.g380b899bb"
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(resolve_version(stale, directory), stale)

    def test_recovers_from_git(self):
        repo = os.path.join(os.path.dirname(__file__), "..", "..", "..", "numba")
        if not os.path.isdir(os.path.join(repo, ".git")):
            self.skipTest(f"no numba git checkout at {repo}")
        stale = "0.54.0dev0+207.g380b899bb"
        resolved = resolve_version(stale, repo)
        if resolved == stale:
            self.skipTest("commit not present in local numba checkout")
        self.assertTrue(matches(">=0.67", resolved))


if __name__ == "__main__":
    unittest.main()
