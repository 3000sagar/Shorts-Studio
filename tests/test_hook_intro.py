import numpy as np

from gameclip import (
    align_hook_boundaries_to_words,
    hook_reorder_filters,
    reorder_words_for_hook,
)
from shorts.hooks import select_hook_segment


def test_select_hook_uses_strongest_window_inside_selected_cut():
    signal = np.zeros(80, dtype=np.float32)
    signal[44:49] = 0.95  # 22.0–24.5s in the source

    hook = select_hook_segment(10.0, 30.0, signal, [], duration=2.5)

    assert hook is not None
    assert hook["start"] == 22.0
    assert hook["end"] == 24.5
    assert hook["offset_start"] == 12.0
    assert hook["offset_end"] == 14.5


def test_hook_first_timeline_remaps_audio_video_and_caption_timing():
    total_duration, hook_start, hook_end = 20.0, 12.0, 14.5
    words = [
        {"raw": "setup", "s": 0.5, "e": 1.0},
        {"raw": "cross-start", "s": 11.8, "e": 12.2},
        {"raw": "hook", "s": 12.3, "e": 12.8},
        {"raw": "cross-end", "s": 14.3, "e": 14.7},
        {"raw": "payoff", "s": 15.0, "e": 15.5},
    ]

    hook_start, hook_end = align_hook_boundaries_to_words(
        words, hook_start, hook_end, total_duration,
    )
    mapped = reorder_words_for_hook(words, total_duration, hook_start, hook_end)
    filters, audio_map = hook_reorder_filters(hook_start, hook_end, total_duration, True)
    graph = ";".join(filters)
    expected_segments = (hook_end - hook_start) + hook_start + (total_duration - hook_end)

    assert (hook_start, hook_end) == (11.8, 14.7)
    assert expected_segments == total_duration
    assert [word["raw"] for word in mapped] == [
        "cross-start", "hook", "cross-end", "setup", "payoff",
    ]
    assert [(word["s"], word["e"]) for word in mapped] == [
        (0.0, 0.4), (0.5, 1.0), (2.5, 2.9), (3.4, 3.9), (15.0, 15.5),
    ]
    assert "trim=start=11.8000:end=14.7000" in graph
    assert graph.index("trim=start=11.8000") < graph.index("trim=start=0.0000")
    assert "concat=n=3:v=1:a=0[vhook]" in graph
    assert "concat=n=3:v=0:a=1[ahook]" in graph
    assert audio_map == "[ahook]"


def test_non_split_hook_reorder_does_not_leave_camera_split_output_unconnected():
    filters, _ = hook_reorder_filters(
        4.0, 6.0, 12.0, has_audio=False, split_for_composition=False,
    )

    graph = ";".join(filters)
    assert "[vhook]split=2[gsrc][csrc]" not in graph
    assert "[vhook]" in graph
