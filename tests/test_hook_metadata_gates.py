import numpy as np

from shorts.boundary import check_hook, detect_hook_evidence
from shorts.metadata_quality import title_from_transcript, title_is_generic
from shorts.packaging import build_packaging
from shorts.utils import STEP


def test_visual_motion_counts_only_inside_the_opening_window():
    visual = np.zeros(80, dtype=np.float32)
    visual[int(10 / STEP) + 2] = 0.8

    assert check_hook(10.0, [], None, visual_signal=visual, visual_threshold=0.7)
    assert detect_hook_evidence(10.0, [], None, visual_signal=visual) == "visual motion"

    late_visual = np.zeros(80, dtype=np.float32)
    late_visual[int(12 / STEP) + 1] = 0.9
    assert not check_hook(10.0, [], None, visual_signal=late_visual, visual_threshold=0.7)


def test_title_fallback_requires_specific_transcript_copy():
    assert title_is_generic("Gameplay short")
    assert title_is_generic("GTA 6 gameplay")
    assert not title_is_generic("I escaped the police after the crash")
    assert title_from_transcript("Gameplay short") == ""
    assert title_from_transcript("I escaped the police after the crash!") == (
        "I escaped the police after the crash"
    )

    package = build_packaging(
        {"transcript_snippet": "(no speech)"},
        "GTA 6 Walkthrough: The Full Story",
    )
    assert package["title"] == ""
    assert package["caption"] == ""
    assert "specific title" in package["generation_note"]
