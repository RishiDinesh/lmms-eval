from unittest.mock import mock_open, patch

from lmms_eval.tasks.videomme import utils as videomme_utils

DOC = {
    "question": "What happens next?",
    "options": ["A. First", "B. Second", "C. Third", "D. Fourth"],
    "videoID": "demo_video",
}


def test_videomme_prompt_without_subtitles_mentions_only_video():
    prompt = videomme_utils.videomme_doc_to_text(
        DOC,
        {"post_prompt": "The best answer is:"},
    )

    assert "based on the video." in prompt
    assert "subtitles" not in prompt.lower()


def test_videomme_subtitle_prompt_still_mentions_subtitles():
    subtitle_data = "1\n00:00:00,000 --> 00:00:01,000\n<font color=\"white\" size=\".72c\">Hello there</font>\n"

    with (
        patch("lmms_eval.tasks.videomme.utils.os.path.exists", return_value=True),
        patch("builtins.open", mock_open(read_data=subtitle_data)),
    ):
        prompt = videomme_utils.videomme_doc_to_text_subtitle(
            DOC,
            {"gemini_api_flag": "full subtitle"},
        )

    assert "subtitles" in prompt.lower()
    assert "Hello there" in prompt
