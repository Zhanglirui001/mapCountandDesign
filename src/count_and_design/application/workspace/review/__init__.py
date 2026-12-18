"""Review core: validated corrections, verification and the review service.

The package is Qt-free and transport-free; adapters (the workspace gateway)
construct ReviewService with a RecognitionPort and an optional ReviewStore.
"""

from .corrections import correct_result, pixel_box
from .service import ReviewService
from .stage import StageReview
from .verification import current_issues, issue_changes, result_checks

__all__ = [
    "ReviewService",
    "StageReview",
    "correct_result",
    "current_issues",
    "issue_changes",
    "pixel_box",
    "result_checks",
]
