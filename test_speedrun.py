"""Offline checks for the eight-loss training changes."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import speedrun
from model import Preset, ProteinTransformer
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
