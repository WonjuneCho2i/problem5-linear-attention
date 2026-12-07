# Softmax versus linear attention

Course code for a comparison of full softmax attention and ELU+1 linear attention.
The script does not use built-in attention or Transformer modules.

```bash
python problem5_linear_attention.py --check-only
python problem5_linear_attention.py
python problem5_linear_attention.py --plot results/problem5_results.json
```

Training uses CUDA when it is available.
The numbers in the accompanying report were measured on a Colab Tesla T4.
