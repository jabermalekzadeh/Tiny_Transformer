# Testing Causal FFT Convolution in a Tiny Language Model

*Jaber Malekzadeh*

I built Tiny Transformer to explore whether causal convolution could replace self-attention in a language model. My motivation was speed on long token sequences. At a fixed model width, dense self-attention does work proportional to the square of the sequence length. An FFT can compute a 1D convolution over that sequence in roughly `O(T log T)` time per channel. My experiments used 32-token contexts and measured next-token prediction quality. The speed advantage at longer contexts was the motivation for the design and remains an open measurement for this implementation. [Model overview](../README.md#what-changed-inside-the-model)

## From a token sequence to a filter

In the 1D version, I treated each embedding channel as a sequence and applied the same learned filter across channels. Each coefficient corresponds to a token lag. For a sequence of length `T` and a `T`-tap filter, the code pads both to `2T`, multiplies their Fourier transforms, and keeps the first `T` positions after the inverse transform. Padding prevents circular wraparound. Keeping that first segment gives a causal output at each position. [1D FFT implementation](../models/transformer_myAtten_27.py#L23-L44)

The later 2D version extends the convolution across both tokens and embedding features. Its kernel is the outer product of a 32-value token filter and a 192-value feature filter. Hyena is related prior work on replacing attention with FFT-based temporal convolution. Hyena generates its long filters from a learned function of token lag and combines them with input-dependent gates. [2D FFT implementation](../models/transformer_myAtten_35.py#L7-L55) · [Hyena Hierarchy, ICML 2023](https://proceedings.mlr.press/v202/poli23a.html)

## What the saved checkpoints showed

These scores come from the same **431,168 validation tokens** from the local TinyStories 30k split. Each row represents one saved run, and the models differ slightly in parameter count and block design. Lower perplexity is better. [Checkpoint metrics and run histories](../results/archived_validation.json)

| Model | Parameters | Validation perplexity | Top-1 token accuracy |
|---|---:|---:|---:|
| Standard causal attention | 20.24M | **14.11** | **45.49%** |
| Masked linear mixer | 20.02M | 14.86 | 44.52% |
| Causal 2D FFT convolution | 19.95M | 15.17 | 44.25% |

The 2D FFT model learned to predict the next token, with about **7.5% higher perplexity** than the attention baseline in this comparison.

## Why I check causality before comparing scores

An earlier 2D FFT implementation used inconsistent padding and transform sizes. Changing only later input tokens changed the model’s predictions at earlier positions. This matters because the target for each position is the next token, which is already present one position to the right for most of a training block. Future-token leakage can therefore make validation perplexity look artificially low. This run was excluded from the comparison. [Early implementation](../models/transformer_myAtten_30.py#L22-L41) · [Evaluation notes](../README.md#data-and-evaluation-checks)

The corrected version pads each axis for linear convolution and crops from the start of the token axis. The repository test guards against this bug by keeping the input prefix fixed, changing the suffix, and checking that the prefix logits agree within floating-point tolerance. [Corrected implementation](../models/transformer_myAtten_35.py#L34-L53) · [Causality test](../tests/test_causality.py)
