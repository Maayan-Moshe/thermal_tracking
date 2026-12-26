"""Exercise label validation and evaluation rules without a tracker."""

import unittest

from tracking.review import Observation, get_observation, get_summary


class ReviewTester(unittest.TestCase):
    """Check reference eligibility and shot boundaries."""

    def test_review_coverage(self) -> None:
        """Count reference frames even without any model predictions."""
        labels = [
            Observation(1, "visible", (0, 0, 8, 6)),
            Observation(1, "visible", reason="blur"),
            Observation(1, "partly_visible", (3, 2, 1, 1)),
            Observation(1, "fully_hidden"),
            Observation(1, "out_of_view"),
            Observation(1, "indeterminate"),
            Observation(),
        ]
        summary = get_summary(labels)
        self.assertFalse(summary["review_complete"])
        self.assertEqual(summary["localization_frames"], 2)
        self.assertEqual(summary["excluded_frames"], 5)
        self.assertEqual(summary["exclusion_reasons"], {
            "blur": 1, "fully_hidden": 1, "out_of_view": 1,
            "indeterminate": 1, "unreviewed": 1,
        })
        self.assertEqual(summary["intervals"][0], {
            "start": 0, "end": 1, "shot": 1, "visibility": "visible",
        })

    def test_only_within_shot_reappearance_counts(self) -> None:
        """Reject cuts, off-screen gaps and ambiguous returns."""
        seen = Observation(1, "visible", (0, 0, 2, 2))
        hidden = Observation(1, "fully_hidden")
        other = Observation(2, "partly_visible", (1, 1, 1, 1))
        labels = [seen, hidden, hidden, seen, Observation(1, "out_of_view"),
                  seen, hidden, other, Observation(2, "indeterminate"), other]
        self.assertEqual(get_summary(labels)["reappearance_frames"], [3])

    def test_reused_shot_number(self) -> None:
        """Disallow resuming a shot after a confirmed cut."""
        labels = [Observation(i, "out_of_view") for i in (1, 2, 1)]
        with self.assertRaisesRegex(ValueError, "frame 2"):
            get_summary(labels)

    def test_invalid_reference(self) -> None:
        """Reject guesses, incomplete boxes and invalid source pixels."""
        row = dict(shot="1", visibility="visible", x="1", y="0",
                   width="9", height="10", reason="")
        self.assertEqual(get_observation(row, (10, 10)).box, (1, 0, 9, 10))
        for change in [
            {"x": "-1"}, {"width": "10"}, {"height": "0"}, {"x": ""},
            {"visibility": "fully_hidden"}, {"visibility": "unreviewed"},
            {"visibility": "unknown"}, {"reason": "blur"},
            dict(x="", y="", width="", height=""),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                get_observation(row | change, (10, 10))
