# LLM Decoding Techniques, Word-Constrained Decoding, and Medusa Multi-Head Decoding

This repository contains our implementation for **CS726: Programming Assignment 3** covering:

- **Standard Decoding Techniques** for LLMs (Greedy, Sampling, Top-k, Nucleus)
- **Word-Constrained Decoding**
- **Medusa Multi-Head Decoding**

---

## Overview

We explore and implement multiple decoding strategies for **Llama-2** on the **IN22-Gen** Hindi → English translation dataset.  
Our work is divided into three main tasks:

1. **Task 0 — Standard LLM Decoding Techniques**

   - Greedy Decoding
   - Random Sampling with Temperature Scaling
   - Top-k Sampling
   - Nucleus Sampling
   - Evaluation using **BLEU** and **ROUGE** scores

2. **Task 1 — Word-Constrained Decoding**

   - Greedy decoding with oracle-provided word list constraints
   - Handles multi-token words using **Trie**-based matching
   - Evaluated against baseline decoding methods from Task 0

3. **Task 2 — Medusa Multi-Head Decoding**
   - Implementation of **Single-Head** (standard LM head) and **Multi-Head** decoding
   - Parallel token generation using Medusa heads
   - Beam search across multiple heads for faster decoding
   - Evaluation on:
     - **BLEU** and **ROUGE**
     - **Real Time Factor (RTF)** for different beam widths (`W`) and head counts (`S`)

---

## Features Implemented

### 🔹 Task 0: Decoding Techniques

- **Greedy Decoding** — Always pick the highest-probability token
- **Random Sampling (Temperature)** — Controlled randomness in token selection
- **Top-k Sampling** — Restrict sampling to `k` most probable tokens
- **Nucleus Sampling** — Dynamically choose smallest set covering probability mass `p`
- Experiments with:
  - `τ` = 0.5, 0.9
  - `k` = 5, 10
  - `p` = 0.5, 0.9

### Task 1: Word-Constrained Decoding

- Oracle word list provided per test example
- Greedy decoding with constraint enforcement
- Supports tokenized words via **Trie-based word matching**

### Task 2: Medusa Multi-Head Decoding

- **Single-Head Decoding** — Standard step-by-step LM head decoding
- **Multi-Head Decoding** — Predict multiple future tokens at once
- **Beam Search** across LM and Medusa heads
- Configurable:
  - Beam width `W` ∈ {2, 5, 10}
  - Number of heads used `S` ∈ {2, 5}

---

## Results

| Method                        | BLEU  | ROUGE-1 | ROUGE-2 | ROUGE-LCS |
| ----------------------------- | ----- | ------- | ------- | --------- |
| Greedy                        | 30.97 | 35.37   | 12.97   | 27.04     |
| Sampling (τ = 0.5)            | 28.56 | 29.28   | 11.12   | 23.86     |
| Sampling (τ = 0.9)            | 19.96 | 17.90   | 10.99   | 14.77     |
| Top-k (k = 5)                 | 23.66 | 22.66   | 11.17   | 17.37     |
| Top-k (k = 10)                | 21.99 | 22.03   | 10.12   | 16.83     |
| Nucleus (p = 0.5)             | 27.06 | 25.53   | 12.58   | 19.72     |
| Nucleus (p = 0.9)             | 19.28 | 19.22   | 09.62   | 15.50     |
| Word-Constrained Decoding     | 51.15 | 53.06   | 32.05   | 46.75     |
| Medusa Multi-Head (S=2, W=10) | 26.44 | 34.37   | 12.93   | 27.05     |
| Medusa Multi-Head (S=5, W=10) | 09.57 | 11.69   | 04.65   | 0.982     |
