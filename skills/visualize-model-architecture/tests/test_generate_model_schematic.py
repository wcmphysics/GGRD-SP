"""Unit tests for skills/visualize-model-architecture/scripts/generate_model_schematic.py."""

import ast
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "generate_model_schematic.py"
_TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "assets" / "model_schematic_template.html"
_DATA_SCRIPT_RE = re.compile(
    r'<script id="model-schematic-data" type="application/json">(.*?)</script>',
    re.DOTALL,
)
_EXTERNAL_URL_RE = re.compile(r"(?:https?://|//)[A-Za-z0-9.-]+")


def _load_generator_module() -> Any:
    """Import generate_model_schematic.py dynamically as a standalone module."""
    spec = importlib.util.spec_from_file_location("generate_model_schematic_module", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_model_spec_keys_from_source(specs_path: Path) -> set[str]:
    """Read MODEL_SPECS keys directly via AST without importing schemas."""
    tree = ast.parse(specs_path.read_text(encoding="utf-8"), filename=str(specs_path))
    for stmt in tree.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "MODEL_SPECS":
            assert isinstance(stmt.value, ast.Dict)
            return {str(key.value) for key in stmt.value.keys if isinstance(key, ast.Constant)}
    raise AssertionError(f"MODEL_SPECS dict assignment not found in {specs_path}.")


_GENERATOR = _load_generator_module()


class TestGenerateModelSchematic(unittest.TestCase):
    """Verify MODEL_SPECS sync, default merging, presets, CLI guards, and offline HTML."""

    def test_model_specs_sync_and_capabilities(self) -> None:
        """Payload covers every MODEL_SPECS architecture 1-to-1 with accurate flags."""
        expected_keys = _parse_model_spec_keys_from_source(_REPO_ROOT / "schemas" / "model_specs.py")
        payload = _GENERATOR.build_schematic_payload(_REPO_ROOT)

        self.assertEqual(set(payload["models"].keys()), expected_keys)
        self.assertEqual(set(payload["model_order"]), expected_keys)
        self.assertEqual(len(payload["models"]), len(expected_keys))

        self.assertTrue(payload["models"]["resnet"]["spec"]["supports_sliding_window"])
        self.assertFalse(payload["models"]["resnet_1homo"]["spec"]["supports_energy_input_channels"])
        self.assertTrue(payload["models"]["resnet_1homo"]["spec"]["is_1homo"])
        self.assertFalse(payload["models"]["aspp_with_transformer"]["spec"]["supports_sliding_window"])
        self.assertTrue(payload["models"]["1homo"]["spec"]["is_1homo"])
        self.assertTrue(payload["models"]["mlp"]["spec"]["requires_fixed_input_length"])
        self.assertTrue(payload["models"]["basis_mlp_1homo"]["spec"]["is_1homo"])

    def test_defaults_and_extends_inheritance(self) -> None:
        """Model YAML defaults and extends: chains resolve into clean initial states."""
        payload = _GENERATOR.build_schematic_payload(_REPO_ROOT)
        models = payload["models"]

        resnet_train_cfg = models["resnet"]["defaults"]["train_config"]
        self.assertEqual(resnet_train_cfg["num_layers"], 3)
        self.assertEqual(resnet_train_cfg["kernel_size"], 9)
        self.assertEqual(resnet_train_cfg["resnet_channel"], 32)

        # resnet_1homo extends resnet.yaml while enforcing 1-homogeneity overrides.
        resnet_one_homo = models["resnet_1homo"]["defaults"]
        self.assertEqual(resnet_one_homo["train_config"]["num_layers"], 3)
        self.assertEqual(resnet_one_homo["train_config"]["resnet_channel"], 32)
        self.assertFalse(resnet_one_homo["train_config"]["use_batch_norm"])
        self.assertFalse(resnet_one_homo["film"]["encode_flux"])
        self.assertFalse(resnet_one_homo["film"]["encode_relative_intensity"])
        self.assertFalse(resnet_one_homo["film"]["encode_chemical_composition"])
        self.assertFalse(resnet_one_homo["film"]["encode_peak_positions"])
        self.assertFalse(resnet_one_homo["film"]["encode_t7_elapsed_time"])
        self.assertEqual(resnet_one_homo["film"]["t7_elapsed_time_scale_hours"], 24.0)

        unet_train_cfg = models["unet"]["defaults"]["train_config"]
        self.assertEqual(unet_train_cfg["depth"], 3)
        self.assertEqual(unet_train_cfg["unet_channel"], 16)

        aspp_transformer = models["aspp_with_transformer"]["defaults"]
        self.assertFalse(aspp_transformer["global"]["use_sliding_window"])
        self.assertFalse(aspp_transformer["global"]["use_energy_input_channels"])
        self.assertFalse(aspp_transformer["train_config"]["use_energy_input_channels"])
        self.assertEqual(aspp_transformer["train_config"]["energy_transformer_layers"], 2)

        homo_defaults = models["1homo"]["defaults"]
        self.assertFalse(homo_defaults["train_config"]["use_batch_norm"])
        self.assertFalse(homo_defaults["film"]["encode_flux"])
        self.assertTrue(homo_defaults["train_config"]["shortcut"])
        self.assertFalse(homo_defaults["train_config"]["film_shortcut"])

        self.assertEqual(models["mlp"]["defaults"]["dataset"]["window_size"], 41)

    def test_experiment_preset_and_invalid_model_cli(self) -> None:
        """--experiment loads overrides cleanly (including global.* flags); unknown --model fails fast."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            exp_path = tmp / "custom_resnet.yaml"
            exp_path.write_text(
                "\n".join(
                    [
                        "global:",
                        "  model_type: resnet",
                        "  use_sliding_window: true",
                        "  use_energy_input_channels: true",
                        "training:",
                        "  train_config:",
                        "    num_layers: 5",
                        "    resnet_channel: 64",
                        "    use_film: true",
                    ]
                ),
                encoding="utf-8",
            )
            json_out = tmp / "schematic.json"
            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                exit_code = _GENERATOR.main(
                    [
                        "--root",
                        str(_REPO_ROOT),
                        "--experiment",
                        str(exp_path),
                        "--json",
                        str(json_out),
                        "--no-html",
                    ]
                )
            self.assertEqual(exit_code, 0)
            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(parsed["initial_model"], "resnet")
            self.assertEqual(parsed["initial_preset"], "experiment")
            exp_state = parsed["experiment_preset"]["state"]
            self.assertTrue(exp_state["global"]["use_sliding_window"])
            self.assertTrue(exp_state["global"]["use_energy_input_channels"])
            self.assertTrue(exp_state["train_config"]["use_energy_input_channels"])
            self.assertEqual(exp_state["train_config"]["num_layers"], 5)
            self.assertEqual(exp_state["train_config"]["resnet_channel"], 64)
            self.assertTrue(exp_state["train_config"]["use_film"])

            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                bad_exit_code = _GENERATOR.main(["--root", str(_REPO_ROOT), "--model", "does_not_exist", "--no-html"])
            self.assertEqual(bad_exit_code, 1)
            self.assertIn("does_not_exist", stderr_buf.getvalue())

    def test_html_output_overwrite_guard_and_zero_cdn(self) -> None:
        """HTML output embeds valid JSON, stays 100% offline, and validates targets atomically."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            html_out = tmp / "model_schematic.html"
            json_out = tmp / "model_schematic.json"
            with redirect_stdout(io.StringIO()):
                first_exit_code = _GENERATOR.main(
                    [
                        "--root",
                        str(_REPO_ROOT),
                        "--template",
                        str(_TEMPLATE_PATH),
                        "--html",
                        str(html_out),
                    ]
                )
            self.assertEqual(first_exit_code, 0)
            html_text = html_out.read_text(encoding="utf-8")
            self.assertNotIn("__MODEL_SCHEMATIC_JSON__", html_text)
            self.assertIsNone(_EXTERNAL_URL_RE.search(html_text))

            match = _DATA_SCRIPT_RE.search(html_text)
            self.assertIsNotNone(match)
            assert match is not None
            embedded = json.loads(match.group(1))
            expected_keys = _parse_model_spec_keys_from_source(_REPO_ROOT / "schemas" / "model_specs.py")
            self.assertEqual(set(embedded["models"].keys()), expected_keys)

            # Second run without --overwrite must fail without writing --json or clobbering --html.
            sentinel = "KEEP_EXISTING"
            html_out.write_text(sentinel, encoding="utf-8")
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                blocked_exit_code = _GENERATOR.main(
                    [
                        "--root",
                        str(_REPO_ROOT),
                        "--template",
                        str(_TEMPLATE_PATH),
                        "--html",
                        str(html_out),
                        "--json",
                        str(json_out),
                    ]
                )
            self.assertEqual(blocked_exit_code, 1)
            self.assertIn("--overwrite", stderr_buf.getvalue())
            self.assertEqual(html_out.read_text(encoding="utf-8"), sentinel)
            self.assertFalse(json_out.exists())

            # With --overwrite it succeeds and restores the full schematic HTML.
            with redirect_stdout(io.StringIO()):
                overwrite_exit_code = _GENERATOR.main(
                    [
                        "--root",
                        str(_REPO_ROOT),
                        "--template",
                        str(_TEMPLATE_PATH),
                        "--html",
                        str(html_out),
                        "--overwrite",
                    ]
                )
            self.assertEqual(overwrite_exit_code, 0)
            self.assertIn("model-schematic-data", html_out.read_text(encoding="utf-8"))

    def test_circular_extends_and_missing_placeholder(self) -> None:
        """Circular YAML extends chains and templates missing the placeholder fail loudly."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            yaml_a = tmp / "a.yaml"
            yaml_b = tmp / "b.yaml"
            yaml_a.write_text("extends: b.yaml\n", encoding="utf-8")
            yaml_b.write_text("extends: a.yaml\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Circular 'extends'"):
                _GENERATOR._load_model_yaml_with_extends(yaml_a)

            bad_template = tmp / "bad.html"
            bad_template.write_text("<html><body>missing</body></html>", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "__MODEL_SCHEMATIC_JSON__"):
                _GENERATOR._load_html_template(bad_template)

    def test_second_stage_film_parity_and_html_controls(self) -> None:
        """Payload and HTML template expose all 14 Stage 11 FiLM encode_* flags."""
        payload = _GENERATOR.build_schematic_payload(_REPO_ROOT)
        resnet_defaults = payload["models"]["resnet"]["defaults"]
        primary_encode_keys = {k for k in resnet_defaults["film"] if k.startswith("encode_")}
        sec_film_defaults = resnet_defaults["second_stage"]["film"]
        sec_encode_keys = {k for k in sec_film_defaults if k.startswith("encode_")}
        self.assertGreater(len(primary_encode_keys), 0)
        self.assertEqual(sec_encode_keys, primary_encode_keys)
        self.assertTrue(sec_film_defaults["encode_thickness"])
        self.assertTrue(sec_film_defaults["encode_temperature"])
        for key in sec_encode_keys - {"encode_thickness", "encode_temperature"}:
            self.assertFalse(sec_film_defaults[key])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            exp_path = tmp / "s11_film_override.yaml"
            exp_path.write_text(
                "\n".join(
                    [
                        "global:",
                        "  model_type: resnet",
                        "second_stage:",
                        "  enabled: true",
                        "  film:",
                        "    encode_flux: true",
                        "    encode_peak_positions: true",
                        "    hidden_dim: 24",
                    ]
                ),
                encoding="utf-8",
            )
            html_out = tmp / "schematic.html"
            with redirect_stdout(io.StringIO()):
                exit_code = _GENERATOR.main(
                    [
                        "--root",
                        str(_REPO_ROOT),
                        "--template",
                        str(_TEMPLATE_PATH),
                        "--experiment",
                        str(exp_path),
                        "--html",
                        str(html_out),
                    ]
                )
            self.assertEqual(exit_code, 0)
            html_text = html_out.read_text(encoding="utf-8")
            self.assertIsNone(_EXTERNAL_URL_RE.search(html_text))
            self.assertIn("Stage 11 FiLM", html_text)
            self.assertIn("secondStageFilmFlagsOpen", html_text)
            self.assertIn("Die (x, y, z)", html_text)
            match = _DATA_SCRIPT_RE.search(html_text)
            assert match is not None
            embedded = json.loads(match.group(1))
            exp_sec_film = embedded["experiment_preset"]["state"]["second_stage"]["film"]
            self.assertTrue(exp_sec_film["encode_flux"])
            self.assertTrue(exp_sec_film["encode_peak_positions"])
            self.assertEqual(exp_sec_film["hidden_dim"], 24)


if __name__ == "__main__":
    unittest.main()
