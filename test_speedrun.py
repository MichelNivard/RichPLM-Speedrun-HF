"""Offline checks for the eight-loss training changes."""

import copy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import speedrun
from model import FlankMemory, Preset, ProteinTransformer, load_checkpoint_model
from objectives import step_loss
from protocol import FOLDCOMP_WIDTHS
from speed_model import Flash, Packed
from speed_muon import Hybrid, polar


def segmented(q, k, v, cu, dropout):
    result = []
    for lo, hi in zip(cu[:-1], cu[1:]):
        args = [x[lo:hi].transpose(0, 1) for x in (q, k, v)]
        result.append(
            F.scaled_dot_product_attention(*args, dropout_p=dropout).transpose(0, 1)
        )
    return torch.cat(result)


class SpeedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = Packed(
            Preset(32, 2, 4, 128, 8),
            foldcomp_heads=tuple(FOLDCOMP_WIDTHS),
            bond_mean=[1, 2, 3],
            bond_std=[2, 3, 4],
        )
        self.model.setup(0, compile_block=False)
        self.aa = torch.randint(0, 20, (4, 40))
        self.valid = torch.arange(40) < torch.tensor([40, 35, 18, 30])[:, None]
        self.aa[~self.valid] = 21
        self.model.layout = (
            self.valid.flatten().nonzero().flatten(),
            F.pad(self.valid.sum(1).cumsum(0), (1, 0)).int(),
        )

    def test_packed_matches_reference(self):
        reference = copy.deepcopy(self.model)
        reference.dense_pairs = False
        reference.encode = ProteinTransformer.encode.__get__(reference)
        xyz = torch.randn(4, 40, 3)
        xyz[1] = torch.nan
        xyz[2, 1:] = torch.nan
        ss = self.aa.masked_fill(~self.valid, -100)
        angles = {k: torch.randn(4, 40, n) for k, n in FOLDCOMP_WIDTHS.items()}
        angles["bond_angle"][:, 0] = torch.nan
        batch = self.aa, self.valid, ss, xyz, torch.full_like(ss, -100), None, angles
        with patch.object(Flash, "apply", segmented):
            a, p = step_loss(self.model, batch, "joint", 7, 42, 256, mlm_weight=0.2)
            b, q = step_loss(reference, batch, "joint", 7, 42, 256, mlm_weight=0.2)
            torch.testing.assert_close(p, q, atol=1e-5, rtol=1e-5)
            a.backward()
            b.backward()
            for u, v in zip(
                self.model.parameters(), reference.parameters(), strict=True
            ):
                torch.testing.assert_close(u.grad, v.grad, atol=2e-6, rtol=2e-5)

    def test_no_cross_chain_attention(self):
        with patch.object(Flash, "apply", segmented):
            a = self.model.encode(self.aa, self.valid)
            self.aa[0] = 5
            b = self.model.encode(self.aa, self.valid)
        torch.testing.assert_close(a[1:], b[1:], atol=0, rtol=0)

    def test_flank_keys(self):
        ids = torch.tensor([[1, 2, 22, 3, 4], [5, 6, 21, 21, 21]])
        valid = ids != 21
        near, wide = FlankMemory.keys(ids, valid)
        self.assertEqual(near[0, 2], 2 * 22 + 3)
        self.assertEqual(wide[0, 2], ((1 * 22 + 2) * 22 + 3) * 22 + 4)
        self.assertEqual(near[0, 1], 1 * 22 + 21)
        self.assertEqual(near[1, 0], 20 * 22 + 6)
        ids[0, 2] = 9
        ids[1, 2:] = 7
        for a, b in zip((near, wide), FlankMemory.keys(ids, valid)):
            self.assertEqual(a[0, 2], b[0, 2])
            self.assertTrue(torch.equal(a[1], b[1]))
        ids[0, 3] = 8
        self.assertNotEqual(FlankMemory.keys(ids, valid)[1][0, 2], wide[0, 2])

    def test_flank_roundtrip(self):
        self.model.engram = FlankMemory(32)
        self.aa[0, 1] = 22
        with patch.object(Flash, "apply", segmented):
            y = self.model.encode(self.aa, self.valid)
        with tempfile.TemporaryFile() as f:
            torch.save(
                dict(
                    architecture=self.model.preset.to_dict(),
                    model_state_dict=self.model.state_dict(),
                ),
                f,
            )
            f.seek(0)
            loaded, _ = load_checkpoint_model(f, "cpu")
        torch.testing.assert_close(
            y[self.valid],
            loaded.encode(self.aa, self.valid)[self.valid],
            atol=1e-5,
            rtol=1e-5,
        )

    def test_groups_and_tail(self):
        from speed_train import TailAverage

        model = self.model
        opt = Hybrid(model, 0.012, grouped=True)
        scales = {id(p): g["lr_scale"] for g in opt.param_groups for p in g["params"]}
        self.assertEqual(scales[id(model.aa.weight)], 3)
        self.assertEqual(scales[id(model.token_emb.weight)], 10)
        self.assertEqual(scales[id(model.norm.weight)], 1)
        self.assertNotIn(id(model.encoder.layers[0].linear1.weight), scales)
        mean = TailAverage()
        start = model.aa.weight.detach().clone()
        mean.observe(model)
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        expected = (start + model.aa.weight.detach()) / 2
        mean.observe(model)
        mean.apply(model)
        torch.testing.assert_close(model.aa.weight, expected)

    def test_streams(self):
        preset = Preset(32, 3, 4, 128, 8)
        torch.manual_seed(7)
        control = ProteinTransformer(preset).eval()
        torch.manual_seed(7)
        model = ProteinTransformer(preset, two_streams=True).eval()
        ref = control.encode(self.aa, self.valid)
        result = model.encode(self.aa, self.valid)
        torch.testing.assert_close(result[self.valid], ref[self.valid])
        result[:, :, 0].sum().backward()
        self.assertGreater(model.streams.gates[1].weight.grad.abs().max().item(), 0)
        with torch.no_grad():
            for gate in model.streams.gates:
                gate.weight.normal_(0, 0.07)
        x, y, a, b = torch.randn(4, 2, 4, 32)
        m, d = (x + y) / 2, (x - y) / 2
        read, (k, w) = model.streams.read(0, m, d)
        r = model.streams.gates[0](F.layer_norm(m, (32,))).tanh()[..., :1]
        torch.testing.assert_close(read, (x * (1 + r) + y * (1 - r)) / 2)
        new, delta = model.streams.write(m, d, (k, w), a, b)
        torch.testing.assert_close(
            new + delta, (x * (1 + k) + y * (1 - k)) / 2 + (a + b) * (1 + w)
        )
        torch.testing.assert_close(
            new - delta, (y * (1 + k) + x * (1 - k)) / 2 + (a + b) * (1 - w)
        )
        with tempfile.TemporaryFile() as f:
            torch.save(
                dict(
                    architecture=preset.to_dict(), model_state_dict=model.state_dict()
                ),
                f,
            )
            f.seek(0)
            loaded, _ = load_checkpoint_model(f, "cpu")
        torch.testing.assert_close(
            loaded.encode(self.aa, self.valid), model.encode(self.aa, self.valid)
        )

    def test_paired_qk(self):
        from speed_muon import paired_qk

        x = torch.randn(6, 32, 32)
        y = paired_qk(x, 8).reshape(2, 3, 32, 32)
        for i in range(2):
            for j in range(3):
                w = 16 if j < 2 else 32
                expected = polar(x[i * 3 + j].reshape(-1, w, 32), express=True)
                torch.testing.assert_close(y[i, j], expected.view(32, 32))
        self.assertTrue(polar(torch.zeros_like(x), express=True).eq(0).all())
        opt = Hybrid(self.model, 0.012, express=True, paired=True, grouped=True)
        for p in self.model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in self.model.parameters()))
        with self.assertRaises(ValueError):
            Hybrid(self.model, 0.012).load_state_dict(opt.state_dict())

    def test_gated_skip(self):
        preset = Preset(32, 8, 4, 128, 8)
        m = ProteinTransformer(preset, gated_skip=True).eval()
        y = m.encode(self.aa, self.valid)
        y[..., 0].sum().backward()
        self.assertGreater(m.skip_gate.weight.grad.abs().max().item(), 0)
        with tempfile.TemporaryFile() as f:
            torch.save(
                dict(architecture=preset.to_dict(), model_state_dict=m.state_dict()), f
            )
            f.seek(0)
            loaded, _ = load_checkpoint_model(f, "cpu")
        torch.testing.assert_close(y, loaded.encode(self.aa, self.valid))
        aa = self.aa.masked_fill(~self.valid, 4)
        torch.testing.assert_close(y[self.valid], m.encode(aa, self.valid)[self.valid])

    def test_muon_restart(self):
        model = self.model
        opt = Hybrid(model, 0.006)
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        second = copy.deepcopy(model)
        other = Hybrid(second, 0.006)
        other.load_state_dict(copy.deepcopy(opt.state_dict()))
        for p, q in zip(model.parameters(), second.parameters(), strict=True):
            p.grad = q.grad = torch.randn_like(p)
        opt.step()
        other.step()
        for p, q in zip(model.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.isfinite(p).all())
            self.assertTrue(torch.equal(p, q))
        self.assertTrue(polar(torch.zeros(2, 3, 4)).eq(0).all())

    def test_reservations(self):
        def job(rows, minutes):
            env = dict(
                SPEEDRUN=speedrun.TAG, TRAIN_ROWS=str(rows), TIME_LIMIT_MIN=str(minutes)
            )
            return SimpleNamespace(environment=env, flavor="h200")

        jobs = [job(1_000_000, 25), job(5_000_000, 85), job(1_000_000, 25)]
        self.assertEqual(speedrun.reserve(jobs, 1_000_000), 54)
        self.assertEqual(speedrun.reserve(jobs, 5_000_000), 87)

        jobs[0].durations = SimpleNamespace(running_secs=601)
        jobs[0].status = SimpleNamespace(stage="ERROR")
        self.assertEqual(speedrun.reserve(jobs, 1_000_000), 54)
        jobs[0].status.stage = "COMPLETED"
        self.assertEqual(speedrun.reserve(jobs, 1_000_000), 40)

        jobs[0].status.stage = "CANCELED"
        self.assertEqual(speedrun.reserve(jobs, 1_000_000), 40)

    def test_time_to_target(self):
        from speed_report import AUX, GEO, MASK, PACK, verify

        sig = dict(
            arm="joint",
            preset=Preset().to_dict(),
            losses=8,
            mlm_weight=0.2,
            seed=7,
            batch=98304,
            loss_version=9,
            distance_mode="full",
            pack=PACK,
            geo=GEO,
            proteins=5000000,
            recipe="muon12-mixed",
            foldcomp_heads=list(AUX[2:5]),
            stop_at_target=True,
            tokens=1419835055,
        )
        end = dict(step=167, proteins=52032, tokens=14248502)
        summary = dict(
            signature=sig,
            step=167,
            seen=52032,
            residues=14248502,
            mask_hash=MASK,
            stopped_at_target=True,
            nll=2.49,
        )
        points = [
            dict(step=0, tokens=0, proteins=0, masked_nll=3.0),
            dict(**end, masked_nll=2.49, target_reached=True),
        ]
        curve = dict(
            signature=sig,
            mask_hash=MASK,
            masked_by_protein=[43] * 4270 + [42] * 730,
            points=points,
        )
        records = [
            dict(step=i, total_loss=1.0, mlm=1.0, **{k: 1.0 for k in AUX})
            for i in [1, 50, 100, 150, 167]
        ]
        records[-1].update(end)
        args = summary, curve, records, 5000000, "muon12-mixed"
        self.assertEqual(verify(*args), points)
        points[0]["masked_nll"] = 2.48
        with self.assertRaises(ValueError):
            verify(*args)
        points[0]["masked_nll"] = 3.0
        summary["stopped_at_target"] = False
        with self.assertRaises(ValueError):
            verify(*args)

    def test_long_schedule(self):
        from speed_report import AUX, EXTRA_GEO, EXTRA_PACK, GEO, MASK, PACK, verify
        from validation import PERCENT

        recipe = "engram-groups-mixed"
        rows = 15000000
        sig = dict(
            arm="joint",
            preset=Preset().to_dict(),
            losses=8,
            mlm_weight=0.2,
            seed=7,
            batch=98304,
            loss_version=9,
            distance_mode="full",
            pack=PACK,
            geo=GEO,
            proteins=rows,
            recipe=recipe,
            foldcomp_heads=list(AUX[2:5]),
            stop_at_target=False,
            tokens=4174211648,
            engram=True,
            extra_pack=EXTRA_PACK,
            extra_geo=EXTRA_GEO,
            fresh=True,
            muon_peak=0.012,
        )
        points = [
            dict(
                step=48522 * i // 100,
                tokens=(sig["tokens"] * i + 99) // 100,
                proteins=rows * i // 100,
                masked_nll=2.4,
            )
            for i in PERCENT
        ]
        milestone = dict(
            step=16478, tokens=1419835055, proteins=5000000, masked_nll=2.45
        )
        points.insert(PERCENT.index(35), milestone)
        curve = dict(
            signature=sig,
            mask_hash=MASK,
            masked_by_protein=[43] * 4270 + [42] * 730,
            points=points,
        )
        records = [
            dict(step=i, total_loss=1.0, mlm=1.0, **{k: 1.0 for k in AUX})
            for i in [1, *range(50, 48522, 50), 48522]
        ]
        records[-1].update(points[-1])
        summary = dict(
            signature=sig,
            mask_hash=MASK,
            step=48522,
            nll=2.4,
            seen=rows,
            residues=sig["tokens"],
        )
        args = summary, curve, records, rows, recipe
        self.assertEqual(len(verify(*args)), 24)
        for obj, key in [
            (milestone, "tokens"),
            (sig, "extra_geo"),
            (sig, "extra_pack"),
            (sig, "fresh"),
            (sig, "muon_peak"),
        ]:
            with patch.dict(obj, {key: None}), self.assertRaises(ValueError):
                verify(*args)

    def test_screen_before_promotion(self):
        from unittest.mock import Mock

        api = Mock()

        def job(recipe, stage="COMPLETED", rows=1000000):
            return SimpleNamespace(
                status=SimpleNamespace(stage=stage),
                environment=dict(
                    SPEEDRUN=speedrun.TAG, RECIPE=recipe, TRAIN_ROWS=str(rows)
                ),
            )

        api.list_jobs.return_value = [
            job("muon", "RUNNING"),
            job("muon", "CANCELED"),
            job("muon", rows=5000000),
            job("packed"),
        ]
        with patch("speed_report.read_job", return_value=({"nll": 2.5}, [])) as read:
            self.assertIsNone(speedrun.completed_screen(api, "me", "muon"))
            read.assert_not_called()
            api.list_jobs.return_value.append(job("muon"))
            self.assertEqual(speedrun.completed_screen(api, "me", "muon"), {"nll": 2.5})
            read.assert_called_once()

    def test_selective_precision(self):
        from speed_te import precision_ranges

        for frac, active in (
            (0, 0),
            (0.02999, 0),
            (0.03, 12),
            (0.79, 12),
            (0.80, 0),
            (1, 0),
        ):
            ranges = precision_ranges("mixed", frac, 16)
            flags = [enabled for a, b, enabled in ranges for i in range(a, b)]
            self.assertEqual(len(flags), 16)
            self.assertEqual(sum(flags), active)
            self.assertFalse(any(flags[:2] + flags[-2:]))
            self.assertEqual(precision_ranges("fused", frac, 16), [(0, 16, False)])

    def test_limits_before_submission(self):
        import io
        import sys
        from contextlib import redirect_stderr

        with patch.object(speedrun, "HfApi") as create, redirect_stderr(io.StringIO()):
            api = create.return_value
            api.whoami.return_value = {"name": "me"}
            env = dict(SPEEDRUN=speedrun.TAG, TRAIN_ROWS="5000000", TIME_LIMIT_MIN="98")
            api.list_jobs.return_value = [
                SimpleNamespace(environment=env, flavor="h200")
            ] * 3
            for recipe in ("muon-mixed", "fp8", "muon-fp8"):
                with (
                    patch.object(
                        sys,
                        "argv",
                        ["speedrun.py", "5m", recipe, "--repo", "me/out", "--execute"],
                    ),
                    self.assertRaises(SystemExit),
                ):
                    speedrun.main()
            for extra in (["--minutes", "180"], ["--stop-at-target"], []):
                env.update(TRAIN_ROWS="15000000")
                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "speedrun.py",
                            "15m",
                            "engram-groups-mixed",
                            "--repo",
                            "me/out",
                            "--execute",
                            *extra,
                        ],
                    ),
                    self.assertRaises(SystemExit),
                ):
                    speedrun.main()
            api.create_repo.assert_not_called()
            api.run_job.assert_not_called()

    def test_normuon_scale(self):
        from speed_muon import normalize_update

        for rows, cols in [(16, 32), (32, 16), (16, 16)]:
            x = torch.randn(4, rows, cols)
            x[0].zero_()
            v = torch.zeros(4, rows, 1) if rows >= cols else torch.zeros(4, 1, cols)
            y = normalize_update(x, v)
            torch.testing.assert_close(x.norm(dim=(1, 2)), y.norm(dim=(1, 2)))
        opt = Hybrid(self.model, 0.006, normalize=True)
        for p in self.model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        self.assertTrue(all(x.isfinite().all() for x in opt.variance))
