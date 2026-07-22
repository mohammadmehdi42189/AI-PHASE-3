import unittest


class ModelTests(unittest.TestCase):
    def test_residual_model_output_shape(self):
        try:
            import torch
            from sign_language.model import ResidualSignLanguageModel
        except ImportError:
            self.skipTest("PyTorch is not installed")
        model = ResidualSignLanguageModel(29).eval()
        with torch.inference_mode():
            output = model(torch.zeros(2, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (2, 29))

    def test_mobile_model_output_shape(self):
        try:
            import torch
            from sign_language.model import MobileSignLanguageModel
        except ImportError:
            self.skipTest("PyTorch is not installed")
        model = MobileSignLanguageModel(29).eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (1, 29))


if __name__ == "__main__":
    unittest.main()
