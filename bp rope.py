import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt

# ==========================================
# 1. Core RoPE Math Helpers
# ==========================================
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

# ==========================================
# 2. Your Bit-Packed Prime RoPE Module
# ==========================================
class BitPackedPrimeLlamaRoPE(nn.Module):
    def __init__(self, dim, device=None):
        super().__init__()
        primes = self._generate_primes_bitpacked(dim // 2)
        inv_freq = 1.0 / torch.tensor(primes, dtype=torch.float32, device=device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _generate_primes_bitpacked(self, n):
        if n < 5: return [2, 3, 5, 7, 11][:n]
        
        # Cipolla Estimator
        ln_n = math.log(n)
        ln_ln_n = math.log(ln_n)
        r_prime = (ln_ln_n - 2) / ln_n
        limit = int(n * (ln_n + ln_ln_n - 1 + r_prime) * 1.05) + 100 
        
        # Bit-Packed Sieve Setup
        lanes = [1, 7, 11, 13, 17, 19, 23, 29]
        lane_map = {val: i for i, val in enumerate(lanes)}
        num_bytes = (limit // 30) + 1
        sieve = bytearray([0xFF]) * num_bytes
        sieve[0] &= 0xFE 
        
        limit_sqrt = int(limit**0.5)
        
        # Sieving
        for i in range(num_bytes * 8):
            byte_idx = i // 8
            bit_idx = i % 8
            if (sieve[byte_idx] >> bit_idx) & 1:
                p = 30 * byte_idx + lanes[bit_idx]
                if p == 1: continue
                if p > limit_sqrt: break
                
                curr = p * p
                while curr <= limit:
                    m_block = curr // 30
                    m_rem = curr % 30
                    if m_rem in lane_map:
                        m_byte = m_block
                        m_bit = lane_map[m_rem]
                        if m_byte < num_bytes:
                            sieve[m_byte] &= ~(1 << m_bit)
                    curr += 2 * p 

        # Extraction
        primes = [2, 3, 5]
        for i in range(num_bytes * 8):
            byte_idx = i // 8
            bit_idx = i % 8
            if (sieve[byte_idx] >> bit_idx) & 1:
                val = 30 * byte_idx + lanes[bit_idx]
                if val > 5: primes.append(val)
                if len(primes) == n: break
        return primes

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

# ==========================================
# 3. LLaMA Attention Block (Memory Optimized)
# ==========================================
class DummyLlamaAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, rope_module):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rope = rope_module

    def forward(self, hidden_states):
        bsz, q_len, _ = hidden_states.size()
        
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(q_len, hidden_states.device)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # MEMORY FIX: Slice the query so we only calculate attention for the LAST token
        query_states = query_states[:, :, -1:, :] 

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        return torch.softmax(attn_weights, dim=-1)

# ==========================================
# 4. Execution & Testing
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on device: {device}")

    # Model parameters
    hidden_size = 4096 
    num_heads = 32
    head_dim = hidden_size // num_heads 
    long_seq = 25000 # 25k tokens

    print("\n1. Initializing Bit-Packed Prime RoPE...")
    prime_rope = BitPackedPrimeLlamaRoPE(head_dim, device=device)
    
    print("2. Building Attention Block...")
    attn_prime = DummyLlamaAttention(hidden_size, num_heads, prime_rope).to(device)

    print(f"3. Running Forward Pass (Context = {long_seq} tokens)...")
    # Dummy input of ones (to isolate the positional effect)
    dummy_input = torch.ones(1, long_seq, hidden_size, device=device)

    with torch.no_grad():
        attn_map_prime = attn_prime(dummy_input)

    print("4. Forward pass successful! No OOM errors.")

    # Extract the attention scores of the last token looking backwards
    last_token_prime = attn_map_prime[0, 0, 0, :].cpu().numpy()

    # Plotting
    print("5. Generating plot...")
    plt.figure(figsize=(12, 5))
    start_plot = 100 # Skip local context
    
    plt.plot(last_token_prime[start_plot:], label="Bit-Packed Prime (Orthogonal)", color='green')
    plt.title(f"Prime RoPE Attention: Token {long_seq} looking back")
    plt.xlabel("Past Token Position")
    plt.ylabel("Attention Score")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('prime_rope_only_test.png')
    
    print("Done! Saved plot as 'prime_rope_only_test.png'.")