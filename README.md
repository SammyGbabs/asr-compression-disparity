# When Large Is Made Smaller: Compression Disparity in Multilingual ASR for African Languages

Compression (quantization and pruning) is how speech recognition gets onto phones and edge devices. It is usually reported as nearly lossless, but mostly on English or other high-resource languages. This project tests whether that holds for African languages, which make up only a small fraction of the training data of large multilingual ASR models such as Whisper.

Prior work found that compressing a *small* model trained only on African languages is mostly safe, though some languages degrade more than others (Awobade et al., *What Happens When Small Is Made Smaller?*, AfricaNLP 2024). Here we study the opposite setting: a *large* multilingual model in which African languages are a minority.

## Research questions
1. **Disparity:** does int8 or 4-bit quantization raise error rates more for African languages than for English and French? Is the damage larger for languages with fewer training hours?
2. **Fixed memory budget:** at the same model size, is it better to use a small model at full precision or a large model compressed? Does the answer depend on the language?
3. **Breaking points:** at what pruning sparsity does each language break?
4. **Where it breaks:** does compressing the encoder (audio) or the decoder (text) cause most of the loss?

## Setup
| | |
|---|---|
| Models | Whisper tiny, base, small, medium, large-v3 |
| Compression | fp16 (baseline); int8 via CTranslate2 and bitsandbytes (LLM.int8); 4-bit NF4 (full, encoder-only, decoder-only); unstructured magnitude pruning at 10–90% |
| Data | FLEURS test set, the same 300 fixed clips per language |
| Languages | English, French (controls); Afrikaans, Swahili, Hausa, Yoruba, Somali, Shona, Amharic, Lingala |
| Metrics | CER (primary), WER, CER without diacritics (tone marks), hallucination rate, memory, real-time factor |
| Statistics | Paired bootstrap 95% CIs (1,000 resamples) for every change against the full-precision baseline |

Decoding is identical across all runs (greedy, temperature 0, forced language, no timestamps or previous-text conditioning), so differences come from compression alone.

## Repository
```
run_grid.py          prepare data and run the experiment grid (resumable)
analyze.py           tables, confidence intervals and figures
kaggle_runner.ipynb  CTranslate2 grid on Kaggle (GPU T4 x2)
colab_runner.ipynb   bitsandbytes grid and pruning sweep on Colab
requirements.txt
```

## Usage
Requires a CUDA GPU.
```
pip install -r requirements.txt

# 1. Cache the fixed FLEURS subsets
python run_grid.py prepare --max_utts 300

# 2. Quantization grid: CTranslate2 (deployment format)
python run_grid.py run --backend ct2 --models tiny,base,small,medium,large-v3 \
  --quants float16,int8_float16,int8

# 3. Quantization grid: bitsandbytes (4-bit, encoder/decoder ablation)
python run_grid.py run --backend hf --models small,medium,large-v3 \
  --quants fp16,int8,nf4,nf4_enc,nf4_dec

# 4. Pruning sweep
python run_grid.py run --backend hf --models small,large-v3 \
  --quants fp16,prune10,prune30,prune50,prune70,prune90

# 5. Analysis
python analyze.py --res results --out analysis
```
For a quick check first, add `--max_utts 10 --out results_smoke`. Runs are resumable: rerunning a command skips clips already done.

## Outputs (`analysis/`)
| File | Content |
|---|---|
| `summary.csv` | Error rates, hallucination, memory and speed per model × compression × language |
| `deltas.csv` | Change in CER/WER against the full-precision baseline, with 95% CIs |
| `breaking_points.csv` | First pruning sparsity at which each language's CER rises more than 25% |
| `fig_heatmap_*.png` | Change in CER by language × compression, one per model |
| `fig_pareto.png` | CER against model size, one panel per language |
| `fig_sparsity_*.png` | CER against pruning sparsity, per language |
| `fig_hours.png` | Relative degradation against Whisper training hours per language |

## Notes
- CER is the primary metric because Whisper's baseline WER on some languages (for example Yoruba and Amharic) is very high, which makes WER changes unreliable.
- Unstructured pruning keeps weights dense in memory. It measures how much redundancy each language relies on, not real memory savings.
- Per-language training hours for `fig_hours.png` are set in `HOURS` in `analyze.py`, taken from the Whisper paper (Radford et al., 2022, Appendix E).
- For the encoder/decoder ablation, the run log prints `quantized Linear layers: {...}`. With `nf4_enc` only the encoder count should be non-zero, and with `nf4_dec` only the decoder count.