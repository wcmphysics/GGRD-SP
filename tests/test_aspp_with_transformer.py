"""Unit and integration tests for ASPPWithTransformer1D."""

import unittest

import torch

from models.aspp_transformer import (
    ASPPBranches1D,
    ASPPWithTransformer1D,
    ChannelAttentionGate1D,
    CrossFOVTransformerFusion1D,
    MacroEnergyPositionalEncoding1D,
    PreNormTransformerBlock,
    RotaryPositionEmbedding1D,
    RotarySelfAttention1D,
    SinusoidalPositionalEncoding1D,
)
from models.layers import build_energy_stem_input


def _make_film_config_and_cond(
    batch_size: int = 2,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    """Create minimal valid FiLM model config and conditioning tensor dict."""
    cfg: dict[str, object] = {
        "use_film": True,
        "encode_die": True,
        "encode_tool": True,
        "encode_flux": True,
        "encode_time": True,
        "encode_energy": True,
        "encode_region": True,
        "encode_relative_intensity": True,
        "encode_elements": False,
        "num_dies": 3,
        "num_tools": 2,
        "num_regions": 4,
        "num_elements": 2,
        "hidden_dim": 16,
        "aspp_backbone_channel": 8,
        "aspp_channel": 8,
        "transformer_heads": 2,
        "fov_transformer_layers": 1,
        "energy_transformer_layers": 1,
        "transformer_dropout": 0.0,
        "dropout": 0.0,
    }
    cond = {
        "die_one_hot": torch.eye(3)[:batch_size],
        "source_tool_one_hot": torch.tensor([[1.0, 0.0]] * batch_size),
        "target_tool_one_hot": torch.tensor([[0.0, 1.0]] * batch_size),
        "time_standardized": torch.linspace(-0.5, 0.5, batch_size).unsqueeze(-1),
        "total_flux_single_die_standardized": torch.linspace(
            0.1, 0.9, batch_size
        ).unsqueeze(-1),
        "region_one_hot": torch.eye(4)[:batch_size],
        "relative_intensity_single_region": torch.full((batch_size, 1), 0.75),
        "energy_bounds": torch.tensor([[0.45, 0.47]] * batch_size),
    }
    return cfg, cond


def _make_energy(
    batch_size: int,
    seq_len: int,
    low_ev: float = 452.0,
    high_ev: float = 470.0,
) -> torch.Tensor:
    """Create a (batch_size, 1, seq_len) binding-energy tensor in eV."""
    grid = torch.linspace(low_ev, high_ev, steps=seq_len, dtype=torch.float32)
    return grid.view(1, 1, seq_len).expand(batch_size, 1, seq_len).clone()


class TestASPPWithTransformerArchitecture(unittest.TestCase):
    """Unique transformer, RoPE, cross-FOV pooling, and attention gate tests."""

    def test_cross_fov_pooling_starts_uniform_and_adapts(self) -> None:
        """Verify softmax pooling starts at 1/5 and adapts after updates."""
        torch.manual_seed(11)
        fusion = CrossFOVTransformerFusion1D(
            num_branches=5,
            channels=8,
            config={
                "fov_transformer_layers": 1,
                "transformer_heads": 2,
                "transformer_feedforward_multiplier": 2,
                "transformer_dropout": 0.0,
            },
        )
        branch_feats = torch.randn(2, 5, 8, 16)
        _, weights_init = fusion._encode_fov_tokens(branch_feats)
        expected_uniform = torch.full_like(weights_init, 0.2)
        self.assertTrue(torch.allclose(weights_init, expected_uniform, atol=1e-6))

        optimizer = torch.optim.Adam(fusion.parameters(), lr=1e-2)
        target = torch.randn(2, 8, 16)
        for _ in range(3):
            optimizer.zero_grad()
            loss = torch.mean((fusion(branch_feats) - target) ** 2)
            loss.backward()
            optimizer.step()

        _, weights_after = fusion._encode_fov_tokens(branch_feats)
        self.assertFalse(
            torch.allclose(weights_after, expected_uniform, atol=1e-4)
        )

    def test_sinusoidal_positional_encoding_handles_arbitrary_length(self) -> None:
        """Verify continuous sinusoidal PE handles odd/even dims and lengths."""
        for d_model in (7, 8):
            pe_mod = SinusoidalPositionalEncoding1D(d_model=d_model)
            for seq_len in (1, 15, 100):
                out = pe_mod(seq_len, torch.device("cpu"), torch.float32)
                self.assertEqual(out.shape, (1, seq_len, d_model))
                self.assertTrue(torch.isfinite(out).all())

    def test_rope_exact_shift_invariance_and_step_sensitivity(self) -> None:
        """Verify 1D RoPE attention is invariant to constant eV shift."""
        torch.manual_seed(13)
        attn = RotarySelfAttention1D(
            d_model=8,
            num_heads=2,
            dropout=0.0,
            wavelength_bounds_ev=(0.2, 50.0),
        )
        attn.eval()
        tokens = torch.randn(2, 20, 8)
        e_base = torch.linspace(452.0, 468.0, 20).unsqueeze(0).expand(2, 20)
        e_shifted = e_base + 2.5
        e_stretched = e_base * 2.0

        with torch.no_grad():
            out_base = attn(tokens, e_base)
            out_shifted = attn(tokens, e_shifted)
            out_stretched = attn(tokens, e_stretched)

        self.assertTrue(torch.allclose(out_base, out_shifted, atol=1e-5))
        self.assertFalse(torch.allclose(out_base, out_stretched, atol=1e-4))

    def test_region_disambiguation_without_film(self) -> None:
        """Verify energy-aware modes distinguish regions without FiLM."""
        x = torch.randn(1, 1, 24)
        e_hf = _make_energy(1, 24, 14.0, 22.0)
        e_ti = _make_energy(1, 24, 452.0, 468.0)
        e_o = _make_energy(1, 24, 528.0, 538.0)

        modes = (
            (False, "rope_and_macro", True),
            (True, "grid", True),
            (True, "rope_and_macro", True),
            (False, "grid", False),
        )
        for use_ch, pos_mode, expect_distinct in modes:
            with self.subTest(use_energy_input_channels=use_ch, mode=pos_mode):
                torch.manual_seed(29)
                model = ASPPWithTransformer1D(
                    n_points=24,
                    config={
                        "aspp_backbone_channel": 8,
                        "aspp_channel": 8,
                        "transformer_heads": 2,
                        "use_energy_input_channels": use_ch,
                        "energy_pos_encoding_mode": pos_mode,
                        "dropout": 0.0,
                        "transformer_dropout": 0.0,
                    },
                )
                model.eval()
                with torch.no_grad():
                    y_hf = model(x, energy=e_hf)
                    y_ti = model(x, energy=e_ti)
                    y_o = model(x, energy=e_o)
                if expect_distinct:
                    self.assertFalse(torch.allclose(y_hf, y_ti, atol=1e-5))
                    self.assertFalse(torch.allclose(y_ti, y_o, atol=1e-5))
                else:
                    self.assertTrue(torch.allclose(y_hf, y_ti, atol=1e-6))
                    self.assertTrue(torch.allclose(y_ti, y_o, atol=1e-6))

    def test_energy_stem_input_channels_and_single_point(self) -> None:
        """Verify 3-channel stem [x, E/scale, dE] and L=1 edge case."""
        x = torch.ones(2, 1, 5)
        e = torch.linspace(100.0, 100.4, 5).unsqueeze(0).expand(2, 5)
        stem = build_energy_stem_input(x, e, energy_scale_ev=1000.0)
        self.assertEqual(stem.shape, (2, 3, 5))
        self.assertTrue(torch.allclose(stem[:, 0], x[:, 0]))
        self.assertTrue(torch.allclose(stem[:, 1], e / 1000.0, atol=1e-6))
        self.assertTrue(
            torch.allclose(stem[:, 2], torch.full((2, 5), 0.1), atol=1e-5)
        )

        # Single-point sequence must produce zero step size without error.
        stem_1 = build_energy_stem_input(
            torch.ones(2, 1, 1), torch.full((2, 1), 458.0), 1000.0
        )
        self.assertEqual(stem_1.shape, (2, 3, 1))
        self.assertTrue(torch.allclose(stem_1[:, 2], torch.zeros(2, 1)))

        # Macro PE must handle odd and even d_model cleanly.
        for d_model in (7, 8):
            macro = MacroEnergyPositionalEncoding1D(d_model=d_model)
            out = macro(e)
            self.assertEqual(out.shape, (2, 5, d_model))
            self.assertTrue(torch.isfinite(out).all())

    def test_energy_validation_guards(self) -> None:
        """Verify strict energy, RoPE head_dim, and wavelength guards."""
        model = ASPPWithTransformer1D(
            n_points=16,
            config={
                "aspp_backbone_channel": 8,
                "aspp_channel": 8,
                "transformer_heads": 2,
            },
        )
        x = torch.randn(2, 1, 16)
        with self.assertRaisesRegex(ValueError, "requires binding-energy"):
            model(x)
        with self.assertRaisesRegex(ValueError, "must have shape"):
            model(x, energy=torch.randn(2, 2, 16))
        with self.assertRaisesRegex(ValueError, "must have shape"):
            model(x, energy=torch.randn(2, 15))
        bad_e = _make_energy(2, 16)
        bad_e[0, 0, 3] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            model(x, energy=bad_e)

        # Legacy grid mode without energy channels allows energy=None.
        legacy_model = ASPPWithTransformer1D(
            n_points=16,
            config={
                "aspp_backbone_channel": 8,
                "aspp_channel": 8,
                "transformer_heads": 2,
                "use_energy_input_channels": False,
                "energy_pos_encoding_mode": "grid",
            },
        )
        self.assertEqual(legacy_model(x).shape, (2, 1, 16))

        # RoPE requires even per-head dimension (6 // 2 = 3 -> ValueError).
        with self.assertRaisesRegex(ValueError, "even per-head dimension"):
            ASPPWithTransformer1D(
                16,
                config={
                    "aspp_channel": 6,
                    "transformer_heads": 2,
                    "energy_pos_encoding_mode": "rope_and_macro",
                },
            )
        with self.assertRaisesRegex(ValueError, "even head_dim"):
            RotaryPositionEmbedding1D(head_dim=3)
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(
                16, config={"energy_pos_encoding_mode": "invalid_mode"}
            )
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(
                16, config={"rope_wavelength_bounds_ev": [50.0, 0.2]}
            )
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(
                16, config={"macro_wavelength_bounds_ev": [-1.0, 100.0]}
            )
        for bad_scale in (0.0, -10.0, float("nan"), True):
            with self.subTest(energy_scale_ev=bad_scale):
                with self.assertRaisesRegex(ValueError, "energy_scale_ev"):
                    ASPPWithTransformer1D(
                        16, config={"energy_scale_ev": bad_scale}
                    )

    def test_validation_guards(self) -> None:
        """Verify divisibility, dropout, and type guards."""
        with self.assertRaisesRegex(ValueError, "divisible by transformer_heads"):
            ASPPWithTransformer1D(
                30,
                config={
                    "aspp_channel": 10,
                    "transformer_heads": 4,
                },
            )
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(True, config={"kernel_size": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(30, config={"kernel_size": 4})
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(30, config={"dropout": -0.1})
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(30, config={"transformer_dropout": float("nan")})
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(30, config={"multi_grid": [True]})
        with self.assertRaises(ValueError):
            ASPPBranches1D(8, 8, config={"aspp_rates": (2, 4)})
        with self.assertRaises(ValueError):
            PreNormTransformerBlock(d_model=10, num_heads=4, dim_feedforward=20)
        with self.assertRaises(ValueError):
            PreNormTransformerBlock(d_model=8, num_heads=0, dim_feedforward=16)

    def test_channel_attention_gate_identity_init_and_grad(self) -> None:
        """Verify ChannelAttentionGate1D identity init, clamping, and grads."""
        gate = ChannelAttentionGate1D(channels=8, reduction=4)
        for seq_len in (16, 64):
            x = torch.randn(3, 8, seq_len)
            out = gate(x)
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(torch.allclose(out, x, atol=1e-6))

        # Clamp hidden dim to 1 when channels < reduction.
        small_gate = ChannelAttentionGate1D(channels=2, reduction=4)
        self.assertEqual(small_gate.fc1.out_features, 1)

        # Two optimizer steps verify fc2 updates first, then fc1 gets grads.
        opt = torch.optim.SGD(gate.parameters(), lr=0.1)
        x_train = torch.randn(4, 8, 24)
        target = torch.randn(4, 8, 24)
        for _ in range(2):
            opt.zero_grad()
            loss = ((gate(x_train) - target) ** 2).mean()
            loss.backward()
            opt.step()

        self.assertIsNotNone(gate.fc1.weight.grad)
        self.assertGreater(gate.fc1.weight.grad.abs().sum().item(), 0.0)
        self.assertFalse(torch.allclose(gate(x_train), x_train, atol=1e-5))

        with self.assertRaises(ValueError):
            ChannelAttentionGate1D(channels=0, reduction=4)
        with self.assertRaises(ValueError):
            ChannelAttentionGate1D(channels=8, reduction=0)
        with self.assertRaises(ValueError):
            ChannelAttentionGate1D(channels=8, reduction=True)
        with self.assertRaises(ValueError):
            gate(torch.randn(2, 8))
        with self.assertRaises(ValueError):
            gate(torch.randn(2, 4, 16))

    def test_model_channel_attention_toggle_film_and_l2(self) -> None:
        """Verify use_channel_attention switch, FiLM combo, and L2 exclusion."""
        base_cfg: dict[str, object] = {
            "aspp_backbone_channel": 8,
            "aspp_channel": 8,
            "transformer_heads": 2,
            "fov_transformer_layers": 1,
            "energy_transformer_layers": 1,
        }
        model_off = ASPPWithTransformer1D(n_points=32, config=base_cfg)
        self.assertFalse(model_off.use_channel_attention)
        self.assertIsNone(model_off.channel_attn)

        film_cfg, cond = _make_film_config_and_cond(batch_size=2)
        film_cfg["use_channel_attention"] = True
        film_cfg["channel_attention_reduction"] = 2
        model_on = ASPPWithTransformer1D(n_points=32, config=film_cfg)
        self.assertTrue(model_on.use_channel_attention)
        self.assertIsInstance(model_on.channel_attn, ChannelAttentionGate1D)

        x = torch.randn(2, 1, 32)
        energy = _make_energy(2, 32)
        out = model_on(x, cond=cond, energy=energy)
        self.assertEqual(out.shape, (2, 1, 32))
        out.sum().backward()
        self.assertIsNotNone(model_on.channel_attn.fc2.weight.grad)

        # L2 regularization must not depend on channel_attn weights.
        l2_before = model_on.get_l2_regularization().item()
        with torch.no_grad():
            model_on.channel_attn.fc1.weight.fill_(10.0)
            model_on.channel_attn.fc2.weight.fill_(10.0)
        l2_after = model_on.get_l2_regularization().item()
        self.assertAlmostEqual(l2_before, l2_after, places=6)

        for bad_cfg in (
            {**base_cfg, "use_channel_attention": "yes"},
            {**base_cfg, "channel_attention_reduction": 0},
            {**base_cfg, "channel_attention_reduction": True},
        ):
            with self.assertRaises(ValueError):
                ASPPWithTransformer1D(n_points=32, config=bad_cfg)

    def test_shared_rope_matches_per_layer_rope(self) -> None:
        """Shared RoPE (cos, sin) matches per-layer RoPE computation."""
        cfg: dict[str, object] = {
            "aspp_backbone_channel": 8,
            "aspp_channel": 8,
            "transformer_heads": 2,
            "fov_transformer_layers": 1,
            "energy_transformer_layers": 3,
            "transformer_dropout": 0.0,
            "dropout": 0.0,
        }
        model = ASPPWithTransformer1D(n_points=32, config=cfg).eval()
        x = torch.randn(2, 1, 32)
        energy = _make_energy(2, 32)
        energy_2d = energy.squeeze(1) if energy.dim() == 3 else energy
        with torch.no_grad():
            out_shared = model(x, energy=energy)
            fused = model.fov_fusion(
                model.aspp_branches(
                    model.backbone(
                        torch.cat(
                            [
                                x,
                                (energy_2d / model.energy_scale_ev).unsqueeze(1),
                                torch.gradient(energy_2d, dim=-1)[0].unsqueeze(1),
                            ],
                            dim=1,
                        )
                    )
                )
            )
            tokens = fused.transpose(1, 2) + model.pos_encoding(energy_2d)
            for layer in model.energy_layers:
                tokens = layer(tokens, energy_2d=energy_2d)
            delta = model.head(model.energy_norm(tokens).transpose(1, 2))
            out_ref = x + delta
        torch.testing.assert_close(out_shared, out_ref, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
