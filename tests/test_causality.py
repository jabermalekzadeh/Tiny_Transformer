import unittest

import torch

from experiments import MODEL_TYPES, build_model


class CausalityTest(unittest.TestCase):
    @torch.inference_mode()
    def test_future_tokens_do_not_change_prefix_logits(self):
        torch.manual_seed(39)
        config = {
            "vocab_size": 97,
            "block_size": 8,
            "d_mdl": 12,
            "ffn_size": 48,
            "num_heads": 1,
            "n_layer": 1,
            "dropout": 0.1,
        }
        inputs = torch.randint(config["vocab_size"], (2, config["block_size"]))
        for name in MODEL_TYPES:
            model = build_model(name, config).eval()
            original = model(inputs)
            for prefix_length in (1, 4, 7):
                with self.subTest(model=name, prefix_length=prefix_length):
                    changed_inputs = inputs.clone()
                    suffix = changed_inputs[:, prefix_length:]
                    suffix.add_(1).remainder_(config["vocab_size"])
                    changed = model(changed_inputs)
                    torch.testing.assert_close(
                        original[:, :prefix_length],
                        changed[:, :prefix_length],
                        atol=1e-5,
                        rtol=1e-4,
                    )


if __name__ == "__main__":
    unittest.main()
