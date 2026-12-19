"""
AnonymizerConfig ``__post_init__`` normalization.

OpenCV Gaussian kernels must be odd and ≥15; batch/thread sizes must be ≥1;
``device="auto"`` picks CUDA when available and toggles FP16 accordingly.
"""

from visionguard.core.anonymization.config import AnonymizerConfig


def test_blur_intensity_forced_odd_and_min_15() -> None:
    """Values below 15 clamp up; even values become the next odd integer."""
    cfg = AnonymizerConfig(device="cpu", blur_intensity=14)
    assert cfg.blur_intensity >= 15
    assert cfg.blur_intensity % 2 == 1

    # 40 | 1 → 41 (bitwise OR forces odd without floating math)
    cfg_even = AnonymizerConfig(device="cpu", blur_intensity=40)
    assert cfg_even.blur_intensity == 41


def test_batch_and_thread_sizes_clamped() -> None:
    """Zero / negative pool sizes would crash the executor — clamp to 1."""
    cfg = AnonymizerConfig(device="cpu", batch_size=0, num_save_threads=-3)
    assert cfg.batch_size == 1
    assert cfg.num_save_threads == 1


def test_device_auto_resolves_and_sets_use_half() -> None:
    """
    ``auto`` resolves to cpu or cuda; FP16 is CUDA-only.

    Explicit ``cpu`` must keep ``use_half=False`` even if a GPU is present.
    """
    cfg = AnonymizerConfig(device="auto")
    assert cfg.device in {"cpu", "cuda"}
    assert cfg.use_half is (cfg.device == "cuda")

    cfg_cpu = AnonymizerConfig(device="cpu")
    assert cfg_cpu.use_half is False
