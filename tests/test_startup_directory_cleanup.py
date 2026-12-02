"""The singleton lock must be released if startup cannot create its directories."""
import unittest
from unittest import mock

import main


class StartupDirectoryCleanupTests(unittest.TestCase):
    def test_each_directory_failure_releases_process_lock(self):
        for failing_name in ("WORKSPACE_DIR", "PDF_CACHE_DIR", "IDEA_WORKSPACE_DIR"):
            with self.subTest(directory=failing_name):
                directories = {name: mock.Mock() for name in ("WORKSPACE_DIR", "PDF_CACHE_DIR", "IDEA_WORKSPACE_DIR")}
                directories[failing_name].mkdir.side_effect = PermissionError("read-only destination")
                with (
                    mock.patch.multiple(main, **directories),
                    mock.patch.object(main, "_try_acquire_process_lock", return_value=True),
                    mock.patch.object(main, "_release_process_lock") as release,
                    mock.patch.object(main, "init_db") as init_db,
                    mock.patch.object(main, "_serve_http") as serve,
                    self.assertRaisesRegex(PermissionError, "read-only destination"),
                ):
                    main.main()
                release.assert_called_once()
                init_db.assert_not_called()
                serve.assert_not_called()
