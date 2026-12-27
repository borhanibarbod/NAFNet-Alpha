import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from src.experiment import Pairs, evaluate, objective
from src.model import NAFNetAlpha, run_model, resize_for_inference
from src.weights import load_model, verify


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cls.model = NAFNetAlpha(width=4, enc_blks=(1,)*4, middle_blk=1, dec_blks=(1,)*4).eval()

    def test_sizes(self):
        for size in [(1, 1), (8, 8), (8, 32), (17, 47), (97, 61)]:
            self.assertEqual(run_model(self.model, Image.new("L", size)).size, size)

    def test_resize(self):
        img = Image.new("RGB", (3200, 80))
        self.assertEqual(resize_for_inference(img).size, (1600, 40))
        self.assertEqual(resize_for_inference(img, 0).size, img.size)
        self.assertEqual(resize_for_inference(img, 1).size, (1, 1))

    def test_invalid_alpha(self):
        for a in [-1, 1.01, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                run_model(self.model, Image.new("RGB", (16, 16)), a)

    def test_invalid_weights(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "empty.pth"
            torch.save({"model_state": {}}, path)
            with self.assertRaises(RuntimeError):
                load_model(path)
            with self.assertRaises(ValueError):
                verify(path)

    def test_validation_alignment(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for sub in ["input", "target"]:
                (root / sub).mkdir()
                np.save(root / sub / "1.npy", np.arange(256*256*3, dtype=np.uint8).reshape(256,256,3))
            pairs = Pairs(root)
            self.assertTrue(torch.equal(pairs[0][0], pairs[0][1]))
            (root / "target/1.npy").rename(root / "target/2.npy")
            with self.assertRaises(ValueError):
                Pairs(root)

    def test_all_batches(self):
        x = torch.ones(1, 3, 2, 2)
        scores = evaluate(Echo(), [(x, x/2)]*125, "cpu")
        for v in scores.values():
            self.assertEqual(len(v), 125)
            self.assertAlmostEqual(v[0], 6.0206, places=4)

    def test_loss_gradients(self):
        import copy
        teacher = copy.deepcopy(self.model)
        x = torch.rand(1, 3, 32, 32)
        loss = objective(self.model, teacher, x, x/2, .45)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(self.model.intro.weight.grad)
        self.assertIsNone(teacher.intro.weight.grad)

    @unittest.skipUnless(os.getenv("NAF_WEIGHTS"), "optional release test")
    def test_release(self):
        path = os.environ["NAF_WEIGHTS"]
        verify(path)
        model = load_model(path)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 20379939)
        x = torch.rand(1, 3, 32, 32)
        with torch.no_grad():
            a, b = [model(x, torch.tensor([[v]])) for v in (0., 1.)]
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
        self.assertFalse(torch.equal(a, b))


class Echo(torch.nn.Module):
    def forward(self, x, alpha):
        return x
