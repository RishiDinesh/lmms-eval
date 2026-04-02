from pathlib import Path

from lmms_eval.models.model_utils.duo_attention_eval import compute_video_sampling_plan, extract_experiment_name, normalize_attention_dir


def test_attention_path_normalization_accepts_directory_and_pattern_file(tmp_path):
    exp_dir = tmp_path / "demo_exp"
    exp_dir.mkdir()
    (exp_dir / "full_attention_heads.tsv").write_text("0.0\t1.0\n")
    (exp_dir / "config.json").write_text('{"sink_size": 64, "recent_size": 256}')

    normalized_from_dir = normalize_attention_dir(exp_dir)
    normalized_from_file = normalize_attention_dir(exp_dir / "full_attention_heads.tsv")

    assert normalized_from_dir == exp_dir.resolve()
    assert normalized_from_file == exp_dir.resolve()
    assert extract_experiment_name(exp_dir) == "demo_exp"
    assert extract_experiment_name(exp_dir / "full_attention_heads.tsv") == "demo_exp"


def test_auto_fps_sampling_boundary_matches_streamingtom_policy():
    short_plan = compute_video_sampling_plan(
        total_frames=100000,
        duration_seconds=1800,
        fps="auto",
        max_frames_num=32,
    )
    long_plan = compute_video_sampling_plan(
        total_frames=100000,
        duration_seconds=1800.1,
        fps="auto",
        max_frames_num=32,
    )

    assert short_plan.actual_fps == 0.5
    assert short_plan.target_frames == 900
    assert long_plan.actual_fps == 0.2
    assert long_plan.target_frames == 361


def test_auto_fps_sampling_can_optionally_apply_frame_cap():
    short_plan = compute_video_sampling_plan(
        total_frames=100000,
        duration_seconds=1800,
        fps="auto",
        max_frames_num=32,
        cap_fps_sampling=True,
    )
    long_plan = compute_video_sampling_plan(
        total_frames=100000,
        duration_seconds=1800.1,
        fps="auto",
        max_frames_num=32,
        cap_fps_sampling=True,
    )

    assert short_plan.target_frames == 32
    assert long_plan.target_frames == 32
