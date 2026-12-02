# NLP

Study material and implementations for transformer language models.

## Contents

### [Build Your GPT](Build_your_GPT)

An educational implementation of the components of a GPT-style model in PyTorch, written while studying Sebastian Raschka's *Build a Large Language Model (From Scratch)*.

| File | Topic |
|---|---|
| `understand_tokenization.ipynb` | Regex, NLTK and `tiktoken` tokenization; building a text dataset |
| `understand_Self_Attention.ipynb` | Dot-product, causal and multi-head self-attention |
| `understand_make_GPT.ipynb` | Transformer block and GPT module assembly |
| `Train_GPT.ipynb` | A small training loop |
| `src/` | `multiattention.py`, `transformerblock.py`, `gpt.py` |

## Status and known limitations

This is learning material, not a trained model.

- `src/transformerblock.py` does not pass the attention mask to the attention layer, so the assembled model is not yet causally masked during training. This needs to be fixed before the training results mean anything.
- The training notebook runs one short CPU epoch on a very small text file. No trained weights, generated samples or perplexity figures are provided.
- There is no requirements file yet. The notebooks use `torch`, `tiktoken`, `nltk`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm` and `pyyaml`.

## Reference

Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024.
