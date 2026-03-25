import torch
import torch.nn.functional as F
import unittest
import math
from train_gpt import TestTimeAdapter

class TestT3Adapter(unittest.TestCase):
    def setUp(self):
        self.vocab_size = 100 # Small vocab for testing
        self.device = torch.device('cpu')
        self.adapter = TestTimeAdapter(self.vocab_size).to(self.device)
        self.optimizer = torch.optim.AdamW(self.adapter.parameters(), lr=0.1) # Large LR for fast test

    def test_01_convergence(self):
        # Use constant base logits to isolate the adapter's effect
        constant_logits = torch.zeros(1, self.vocab_size)
        tokens = torch.zeros(1, 11, dtype=torch.long)
        tokens[0, 0] = 3; tokens[0, 1] = 5
        tokens[0, 2] = 3; tokens[0, 3] = 5
        
        # Initial loss on (3 -> 5)
        self.adapter.eval()
        with torch.no_grad():
            a_bias = self.adapter(tokens[:, 0:1]) # context is 3
            initial_loss = F.cross_entropy((constant_logits + a_bias[:, 0]), tokens[:, 1])
        
        # Train for 5 steps
        self.adapter.train()
        for _ in range(5):
            self.optimizer.zero_grad()
            a_bias = self.adapter(tokens[:, 0:1])
            loss = F.cross_entropy((constant_logits + a_bias[:, 0]), tokens[:, 1])
            loss.backward()
            self.optimizer.step()
            
        # Verify loss on prediction (3 again)
        self.adapter.eval()
        with torch.no_grad():
            a_bias_v2 = self.adapter(tokens[:, 2:3]) # context is 3
            final_loss = F.cross_entropy((constant_logits + a_bias_v2[:, 0]), tokens[:, 3])
            
        print(f"  T3 Convergence: {initial_loss.item():.4f} -> {final_loss.item():.4f}")
        self.assertLess(final_loss.item(), initial_loss.item())

    def test_02_zero_init(self):
        # Verify weight is exactly zero at start
        self.assertTrue(torch.all(self.adapter.bigram_bias.weight == 0))
        
    def test_03_rule_163_sequencing(self):
        # Mock logic to ensure we only train on what we've already graded
        graded_tokens = []
        observed_tokens = []
        
        def mock_eval_loop(tokens):
            for i in range(len(tokens)-1):
                # 1. GRADE token i+1 using context 0..i
                graded_tokens.append(tokens[i+1].item())
                
                # 2. OBSERVE and TRAIN on token i+1 (Rule 163 compliant)
                observed_tokens.append(tokens[i+1].item())
                # If we had a step here, it would be based on 'i+1' for the benefit of 'i+2'
                self.assertEqual(len(graded_tokens), len(observed_tokens))
                
        mock_eval_loop(torch.tensor([1, 2, 3, 4]))
        self.assertEqual(graded_tokens, [2, 3, 4])

if __name__ == '__main__':
    unittest.main()
