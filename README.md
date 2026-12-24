# RichPLM Speedrun on Hugging Face

This repository benchmarks **a 16-layer, 768-wide encoder with eight losses** on a single H200. It starts from [RichPLM-HF at 1805657](https://github.com/MichelNivard/RichPLM-HF/tree/1805657ba66d8264ea5d9053c03fb2d306e4a34f). The [modded-nanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt) inspired the optimizer and precision experiments. A masked protein encoder needs bidirectional attention, a small output vocabulary and dense structural supervision. All variants keep those properties.

## Benchmark

The [original eight-loss run](https://huggingface.co/MichelNivard/RichPLM-UniRef90-5M-H200-Foldcomp/blob/38104fe2af4d361b993ff042d0b95ff530a9e108/runs/extended/summary.json) achieved **2.499114** masked amino-acid negative log likelihood in **4,084 seconds** of H200 job time. Use that result as a historical comparator. The primary metric is total running seconds including data transfer, compilation, validation, checkpointing and uploads. Scheduling is excluded. Compare final validation loss in nats per masked residue and inspect all component losses. Each configuration runs once, without resampling.

The launcher restores the original shuffled, filtered 5M pack from a pinned, public model revision and verifies the inventory and decompressed frames. The original implementation of the downloader is in its [training archive](https://huggingface.co/MichelNivard/RichPLM-UniRef90-5M-H200-Foldcomp/resolve/38104fe2af4d361b993ff042d0b95ff530a9e108/source/train.tar.gz). The default pilot split in the parent repository is different.

- **5M** uses all 5,000,000 training proteins, 1,419,835,055 real residues and 16,478 updates. It retains all 23 evaluation points.
- **1M** takes the first million rows of the same training split, retains the original training-pack bond normalisation and runs its own full learning-rate schedule. The six evaluation points cover 0%, 10%, 25%, 50%, 75% and 100% of residues. This screen does not reproduce the first fifth of the longer schedule.
- Both use 5,000 held-out proteins and 214,270 fixed masked residues. A mask hash mismatch aborts training. Seed 7, context 512, 98,304 padded positions per update and a 3% warm-up followed by cosine decay are fixed. The same row order and input corruption apply within each scale. Dropout draws can differ.
- Inputs are amino acids only. MLM has weight 0.2. Each of 3Di, CS219, global and long-range log distance, backbone torsion, bond angle and sidechain torsion has weight 0.8/7. Every eligible pair is included, with the original per-protein reduction and global target cap. Missing labels have zero contribution.

## Run a benchmark

Use Python 3.11 or 3.12 with a Hugging Face account that can submit Jobs and create private model repositories.

```bash
git clone https://github.com/MichelNivard/RichPLM-Speedrun-HF.git
cd RichPLM-Speedrun-HF
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
export OUT=YOUR_USERNAME/richplm-eight-screen
python speedrun.py 1m reference --repo "$OUT"
```

The example checks the hardware catalogue and live rate. Add `--execute` to submit paid work. Use a fresh private output name for every run. Submit one at a time and wait for the job ID before the next submission. The Jobs ledger reserves the full timeout for pending, running or unsuccessful jobs. Completed jobs use metered running time rounded up to whole minutes. Each job keeps a two-minute buffer. Each scale has a separate $25 ceiling across the account's visible jobs carrying the same experiment tag. There are no automatic retries. Use `--minutes` to override the 24-minute or 85-minute default timeout. The limiter cannot coordinate simultaneous submissions from independent machines.

| Recipe | Encoder and optimizer |
| --- | --- |
| `reference` | Parent compiled BF16 blocks, padding mask, dropout 0.1 and fused AdamW |
| `packed` | Pack real residues once, run bidirectional FlashAttention per chain and scatter back for the heads. Overlap CPU reads with training. Keep dropout and AdamW. |
| `nodrop` | Packed BF16 with dropout disabled |
| `muon`, `muon12` | Packed BF16 with dropout. Use Muon at peak 0.006 or 0.012 for hidden matrices. |
| `muon-nodrop` | Packed BF16 with Muon at 0.006 and dropout disabled |
| `fused`, `fp8` | Packed Transformer Engine with BF16 residuals, fused layer norms and MLP, no dropout, AdamW. Use BF16 or delayed-scaling FP8 projections. |
| `muon-fused`, `muon-fp8`, `muon12-fp8` | Same fused paths with Muon. The last variant doubles its peak learning rate. |
| `mixed`, `muon-mixed`, `muon12-mixed` | Selective FP8 with AdamW or Muon at 0.006 or 0.012. Use BF16 during warm-up and the final fifth. |
| `normuon-mixed` | Same selective FP8 schedule with [NorMuon](https://arxiv.org/abs/2510.05491) at 0.006. Track mean-square updates along the shorter axis with decay 0.95 and restore each matrix norm. |
| `streams-mixed` | Two residual streams with learned routing around each block. Matches `muon12-mixed` on all other settings. |
| `muon18-mixed` | Raise the peak matrix learning rate to 0.018. |
| `engram-mixed` | Add bidirectional flank memory to `muon12-mixed` at a peak matrix learning rate of 0.012. |
| `groups-mixed`, `engram-groups-mixed` | Repeat the 0.012 comparison with faster AdamW updates for embeddings and heads. |

The full-stack FP8 variants are 1M diagnostics. At 5M the mixed recipes keep the first two and last two blocks in BF16. The projection modules in layers 3–14 use FP8 only when the fraction of residues processed at step start is at least 3% and below 80%. The attention kernel runs in BF16. Heads and validation stay on the original path throughout. The worker verifies the set of FP8 modules at each transition.

The [Muon](https://github.com/KellerJordan/Muon) implementation batches like-shaped layers, separates Q, K and V and applies five Newton–Schulz iterations. Momentum rises from 0.85 to 0.95 over 300 steps. Embeddings, layer norms, biases and all prediction heads stay on fused AdamW at peak 0.0003. The precision check covers all 48 Transformer Engine modules and the training modules share FP32 parameters with the original evaluation model. Each chain gets its own segment, including a separate alignment segment if required. The packed kernel calls the PyTorch FlashAttention operators in the pinned NVIDIA container.

## Learning local context without a causal mask

The optional memory adapts the [speedrun n-gram idea](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/ngram_table.py) to bidirectional MLM. It indexes **only the already corrupted input**. For centre position `i` the two keys use ordered offsets `(-1,+1)` and `(-2,-1,+1,+2)`. Neither includes the centre. The network still sees both sides of each residue. Padding and out-of-chain positions map to a boundary symbol, and masked neighbours get a separate symbol. Keys are formed inside each chain before gathering packed rows. The normal MLM corruption policy, including random replacements and unchanged selections, is identical for every run.

With 22 symbols, direct indexing gives 484 and 234,256 entries without hashing. Each holds a learned 64-vector. Concatenate both vectors, project to width 768 and add to the input embedding with a learned per-channel scale initialised at 0.25. This adds 15,122,432 parameters to the original 114,238,754. All 16 layers remain in place. The optional module is detected automatically when loading weights.

The grouped optimizer uses AdamW at 0.003 for token, position and optional n-gram tables, 0.0009 for the eight prediction tasks and 0.0003 for other non-Muon parameters. All rates share the same schedule. The `groups` and `muon18-mixed` experiments also test a simple form of [tail averaging](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/tail_average.py). They score the uniform FP32 mean of 63 snapshots taken every fourth update over the last 250 steps. This adds one validation pass. Only an improved average is saved as `tail.pt`. The unaveraged final model and curve remain available for direct comparison.

## Two residual streams

The `streams-mixed` experiment adapts [DeepSeek mHC](https://arxiv.org/abs/2512.24880) to two streams and one routing decision per block. It is a smaller variant of the published design. It computes the attention and MLP once per block. Given streams A and B, store their mean M and half-difference D. Three token-dependent tanh gates read a layer-normalised M. Use the resulting coefficients r, k and w as follows.

- Feed M + rD to the usual pre-norm attention and MLP. Let U be their combined residual update.
- Store M + U and kD + wU. This gives a symmetric residual mixing matrix with diagonal (1+k)/2 and off-diagonal (1−k)/2. Both rows and columns sum to one. The two-stream case needs no iterative matrix normalisation.
- The final block reads both streams and returns only the mean. Gates start with r = 0, k = tanh(2) and alternating w = ±tanh(0.55). This initially recovers the single-stream output. The additional 35,374 gate parameters use AdamW. No auxiliary labels enter routing.

## Inspect results

Each output repository contains the submitted source archive and a directory under `runs/RECIPE/`. Look for `summary.json`, `steps.jsonl`, `validation_curve.json`, `latest.pt` and `final.pt`. At 5M, the first validation point at or below 2.4991136020297073 also saves `target.pt`. This is a discrete check. The model may have reached that loss earlier between validation points. All inference checkpoints load through `model.load_checkpoint_model`. Latest snapshots include optimizer state. The speedrun launcher starts fresh runs only. FP8 scaling history is transient, so snapshots do not provide exact FP8 replay.

```bash
python speed_report.py work/report
```

This checks completed jobs against the fixed panel, run settings and weighted loss before exporting aggregate CSV files. The `train_*` columns average the final 20 minibatches logged at 50-step intervals, excluding the separate endpoint batch. These are training diagnostics. Only amino-acid MLM has held-out scores. Peak GB is decimal PyTorch allocated memory. Reserved memory is reported separately. Neither includes every external CUDA allocation. These are H200 timings. An 80 GB working set is a portability target and does not establish H100 performance.

For offline checks install CPU PyTorch, PyArrow and zstandard in addition to the launcher requirements, then run `OMP_NUM_THREADS=1 python -m unittest test_speedrun test_recipes test_uniref90 test_hf90`. The packed attention test substitutes segmented CPU SDPA to check boundaries, losses and gradients. The paid runs exercise the actual CUDA kernels.

The parent launch scripts remain available for reproducing prior work. See the [original instructions](https://github.com/MichelNivard/RichPLM-HF/tree/1805657ba66d8264ea5d9053c03fb2d306e4a34f#readme). Use `speedrun.py` for this benchmark.
