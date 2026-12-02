"""Concurrent full-store saves must each publish their own complete file."""

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from web import provider_config


class ProviderStoreAtomicityTests(unittest.TestCase):
    def test_concurrent_saves_use_independent_staging_files(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "providers.json"
            barrier = threading.Barrier(2)
            original_replace = Path.replace

            def replace_after_both_writes(source, destination):
                barrier.wait(timeout=5)
                return original_replace(source, destination)

            with mock.patch.object(Path, "replace", replace_after_both_writes):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [
                        pool.submit(provider_config.save_store, target,
                                    [{"name": name}], actor=name)
                        for name in ("first", "second")
                    ]
                    saved = [future.result(timeout=10) for future in futures]

            self.assertEqual([s["updated_by"] for s in saved], ["first", "second"])
            self.assertIn(provider_config.load_store(target), saved)
            self.assertEqual(list(Path(directory).iterdir()), [target])
            self.assertEqual(target.stat().st_mode & 0o777, 0o640)

    def test_failed_publication_preserves_store_and_removes_staging_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "providers.json"
            original = provider_config.save_store(target, [{"name": "old"}], actor="old")
            with mock.patch.object(Path, "replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    provider_config.save_store(target, [{"name": "new"}], actor="new")
            self.assertEqual(provider_config.load_store(target), original)
            self.assertEqual(list(Path(directory).iterdir()), [target])
