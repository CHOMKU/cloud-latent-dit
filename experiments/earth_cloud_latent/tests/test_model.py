import unittest
import torch
from earthcloud.model import Autoencoder, SplitAutoencoder, latent_support
from earthcloud.losses import masked_huber, reference_alignment, separation


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(9)

    def test_shapes_and_both_branches_receive_gradients(self):
        teacher = Autoencoder()
        model = SplitAutoencoder.from_teacher(teacher)
        x = torch.randn(2, 2, 71, 117)
        mask = torch.ones_like(x, dtype=torch.bool)
        result = model(x, mask, torch.zeros(2, 6))
        self.assertEqual(result['reconstruction'].shape, x.shape)
        self.assertEqual(result['earth'].shape, (2, 64, 9, 15))
        loss = (result['reconstruction'] - x).square().mean()
        loss.backward()
        for head in [model.earth_head, model.cloud_head]:
            self.assertGreater(float(head.weight.grad.abs().sum()), 0)
        for a, b in zip(teacher.encoder.parameters(), model.encoder.parameters()):
            torch.testing.assert_close(a, b)

    def test_receptive_field_support_rejects_invalid_and_padding(self):
        valid = torch.ones(1, 1, 32, 32, dtype=torch.bool)
        support = latent_support(valid)
        self.assertFalse(support[0, 0, 0, 0])
        self.assertTrue(support[0, 0, 2, 2])
        valid[:, :, 11, 11] = False
        self.assertFalse(latent_support(valid)[0, 0, 2, 2])
        self.assertTrue(latent_support(valid)[0, 0, 3, 3])

    def test_invalid_values_do_not_pollute_loss_or_gradient(self):
        p = torch.tensor([1., 9.], requires_grad=True)
        y = torch.tensor([2., float('nan')])
        loss = masked_huber(p, y, torch.tensor([True, False]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(p.grad[1].item(), 0.)
        empty = masked_huber(p, y, torch.zeros(2, dtype=torch.bool))
        self.assertEqual(empty.item(), 0.)

    def test_reference_geography_and_stop_gradient(self):
        student = torch.randn(2, 64, 9, 15, requires_grad=True)
        target = torch.randn(1, 64, 9, 15, requires_grad=True)
        support = torch.ones(2, 1, 9, 15, dtype=torch.bool)
        off = reference_alignment(student, target, support, aligned=False)
        self.assertEqual(off.item(), 0.)
        on = reference_alignment(student, target, support, aligned=True)
        on.backward()
        self.assertGreater(student.grad.abs().sum().item(), 0)
        self.assertIsNone(target.grad)
        constant = torch.zeros_like(student, requires_grad=True)
        self.assertGreater(reference_alignment(constant, target, support, aligned=True).item(), .1)

    def test_separation_is_bounded_and_scale_invariant(self):
        a, b = torch.randn(2, 64, 8, 8), torch.randn(2, 64, 8, 8)
        mask = torch.ones(2, 1, 8, 8, dtype=torch.bool)
        l1 = separation(a, b, mask)
        l2 = separation(a * 100, b * 100, mask)
        torch.testing.assert_close(l1, l2, atol=1e-6, rtol=1e-5)
        self.assertGreaterEqual(l1.item(), 0)
        self.assertLessEqual(l1.item(), 1)
        self.assertEqual(separation(a, torch.zeros_like(b), mask).item(), 0.)


if __name__ == '__main__':
    unittest.main()
