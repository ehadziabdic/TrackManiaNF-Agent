"""Red-green gate for the isolated v2 evaluation config.

The v5 deliverable config must stay untouched, so evaluation uses a separate
module selected by telemetry_driver --config config_v2_eval.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_v2_eval_config_module_exists():
    from config_files import config_v2_eval as cfg  # noqa: F401

    assert True


def test_v2_eval_config_knobs():
    from config_files import config_v2_eval as cfg

    assert cfg.run_name == "a13_iqn_v2"
    assert cfg.cutoff_rollout_if_no_vcp_passed_within_duration_ms == 2_000
    assert cfg.final_zone_no_vcp_cutoff_ms == 5_000
    assert cfg.launch_assist_max_actions == 40
    assert cfg.curriculum_max_states == 320
    assert "cl_ext3" in str(cfg.map_cycle)


def test_v2_eval_compatibility_fixes():
    from config_files import config_v2_eval as cfg

    assert cfg.first_action_perturbation_probability == 0.0
    assert cfg.takeoff_shaping_enabled is False
    assert cfg.engineered_airborne_tunnel_lo == 4800
    assert cfg.engineered_lateral_penalty_schedule[0][1] == 0.0


def test_telemetry_driver_accepts_config_flag():
    src = (ROOT / "scripts" / "telemetry_driver.py").read_text(encoding="utf-8")
    assert '"--config"' in src
    assert "cfg." in src and "config_copy." not in src.split("def main")[1]


def test_v5_deliverable_config_untouched():
    import hashlib

    p = ROOT / "config_files" / "config_v5_finetune.py"
    h = hashlib.sha256(p.read_bytes()).hexdigest().upper()
    assert h == "05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB"


if __name__ == "__main__":
    failures = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"v2 eval config test: {len(tests) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
