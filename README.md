# Tiny Transformer

Tiny Transformer is a PyTorch study of alternative ways to mix past tokens in an autoregressive language model. It began with a next-word predictor trained on 11 sentences and grew into a comparison of standard self-attention, learned causal matrices, complex-valued mixing, and FFT convolution on TinyStories.

[Technical note on causal FFT convolution](docs/causal-fft-convolution.md)

## Results

On the 10k TinyStories subset, the complex-valued mixer improved validation perplexity from **25.17 to 24.49** at a similar parameter count. On the 30k subset, standard attention scored **14.11**, followed by masked linear mixing at **14.86** and 2D FFT convolution at **15.17**.

| Validation split | Model | Parameters | Perplexity ↓ | Top-1 accuracy ↑ |
|---|---|---:|---:|---:|
| TinyStories 10k | Standard attention · Method 21 | 19.80M | 25.17 | 38.30% |
| TinyStories 10k | Complex-valued mixer · Method 24 | 20.09M | **24.49** | **38.80%** |
| TinyStories 30k | Two-block standard attention · Method 53 | 20.24M | **14.11** | **45.49%** |
| TinyStories 30k | Masked linear mixer · Method 52 | 20.02M | 14.86 | 44.52% |
| TinyStories 30k | Separable 2D FFT mixer · October 14 run | 19.95M | 15.17 | 44.25% |

The table uses token-weighted metrics from five saved checkpoints, evaluated on 374,272 tokens for the 10k split and 431,168 for the 30k split. The chart shows historical per-epoch logs. The archived training loop averaged batch losses, and some final checkpoint files contain weights restored from earlier epochs. [Metrics, histories, and corpus hashes](results/archived_validation.json)

![Two panels of logged validation perplexity over 30 epochs. The complex mixer finishes slightly below standard attention on TinyStories 10k. Standard attention finishes below the masked linear and 2D FFT mixers on TinyStories 30k.](results/validation_curves.png)

## What changed inside the model

All variants predict the next token at each position. The main runs used a 32-token context, 192-wide embeddings, and a 768-wide feed-forward network. The models were trained from scratch with the GPT‑2 tokenizer and vocabulary. The token embedding and vocabulary projection account for most of the roughly 20M parameters.

| Variant | How it combines token information |
|---|---|
| [Standard attention](models/transformer_myAtten.py) | Computes input-dependent weights over the current and earlier positions using masked query–key scores. |
| [Masked linear mixer](models/transformer_myAtten_22.py) | Learns a lower-triangular matrix over token positions and reuses it across examples. |
| [Complex-valued mixer](models/transformer_Frequency_24.py) | Uses a running average of past keys and complex-valued gates. Its Fourier transforms operate along each token’s feature axis. |
| [1D FFT mixer](models/transformer_myAtten_27.py) | Applies a learned causal convolution along token positions with a filter shared across channels. |
| [Separable 2D FFT mixer](models/transformer_myAtten_35.py) | Forms a 2D kernel from a 32-value token filter and a 192-value feature filter. Zero-padding and cropping keep the token axis causal. |

The archive also explores distance-based attention, parallel memory branches, and a WikiText-2 pilot. The pilot used a local validation split taken from the training file. The main results above describe single runs at a fixed context length, with differences in model depth and parameter count.

## Run locally

From the project directory, set up Python 3.12 and run the original demo or the causality test. Both commands use local inputs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

Train a new model from a UTF-8 text file. Set `--validation-lines` to a number smaller than the file’s nonempty line count. Each split needs at least one full context plus its next token after cleaning. The first tokenizer load downloads the GPT‑2 vocabulary.

```bash
python experiments.py train --model attention --text path/to/stories.txt \
  --validation-lines 20 --context 16 --width 32 --epochs 1 --output runs/demo.pt
```

Score that checkpoint, or supply an archived checkpoint and its matching corpus. The archived TinyStories runs used `--validation-lines 10000`. The table’s model names map to the tags in the [result data](results/archived_validation.json).

```bash
python experiments.py evaluate --model attention --text path/to/stories.txt \
  --validation-lines 20 --checkpoint runs/demo.pt
```

## Data and evaluation checks

- **Dataset split.** The 10k and 30k files are local TinyStories subsets. The historical export notebook references a [dataset mirror](https://huggingface.co/datasets/nilq/baby-python-and-tiny-stories), and the underlying stories come from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). The reader reserves the last 10,000 nonempty lines of each local file, then builds shifted blocks by concatenating tokens within each split. Use the corpus hashes in the [result data](results/archived_validation.json) to identify the original files.
- **Future-token leakage.** An early 2D FFT run changed earlier predictions when later tokens were altered. Another run’s value projection placed its strongest weight one token ahead in all 31 applicable rows. Both runs are excluded from the comparison. The [causality test](tests/test_causality.py) changes suffix tokens and checks that prefix logits stay stable for the five supported models.
- **Prompt overlap.** The 10k file is a prefix of the 30k file. An old side-by-side generation comparison fed 10k validation prompts to the two 30k models, whose training text contained those prompts. The 30k scores above use the 30k validation tail.

The repository includes model source, the early prototypes, the runnable experiment entry point, and compact result summaries. Corpora, checkpoints, and raw run outputs stay local.

## License

[GNU Affero General Public License v3.0](LICENSE).
