import os
import unittest
from unittest.mock import patch

from result import check, verified


class PhysicalMacResult(unittest.TestCase):
    def test_require_current_owner_result(self):
        success = dict(context="Velashot / physical Mac", creator={"login": "owner"},
                       state="success", description="this tree")
        other = dict(success, context="unrelated")
        self.assertTrue(verified([other, success], "owner", "this tree"))
        for statuses in ([], [other], [dict(success, creator=None)],
                         [dict(success, creator={"login": "someone"})],
                         [dict(success, description="previous tree")],
                         [dict(success, state="failure"), success]):
            self.assertFalse(verified(statuses, "owner", "this tree"))

    @patch.dict(os.environ, GITHUB_SHA="pushed", GITHUB_REPOSITORY="owner/repo")
    @patch("result.subprocess.check_output", return_value="other")
    def test_wrong_checkout(self, command):
        with self.assertRaises(SystemExit):
            check("this tree")
        command.assert_called_once_with(["git", "rev-parse", "HEAD"], text=True)

    @patch.dict(os.environ, GITHUB_SHA="pushed", GITHUB_REPOSITORY="owner/repo")
    @patch("result.time.sleep")
    @patch("result.subprocess.check_output", side_effect=["pushed"] + ["[]"] * 4)
    def test_fall_back_to_hosted_mac(self, command, sleep):
        self.assertFalse(check("this tree"))
        self.assertEqual(sleep.call_count, 4)
        command.assert_called_with(["gh", "api", "repos/owner/repo/commits/pushed/statuses?per_page=100"])


if __name__ == "__main__":
    unittest.main()
