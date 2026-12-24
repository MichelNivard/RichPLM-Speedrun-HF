# RichPLM Speedrun on Hugging Face

This repository benchmarks **a 16-layer, 768-wide encoder with eight losses** on a single H200. It starts from [RichPLM-HF at 1805657](https://github.com/MichelNivard/RichPLM-HF/tree/1805657ba66d8264ea5d9053c03fb2d306e4a34f). The [modded-nanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt) inspired the optimizer and precision experiments. A masked protein encoder needs bidirectional attention, a small output vocabulary and dense structural supervision. All variants keep those properties.

## 1M and 5M results on a single H200

The **fastest verified job to beat 2.49911** used `polar-engram-groups-mixed` on the 1M schedule. It took **10:16** including uploads, compared with **68:04** for the historical 5M run. That is **6.63× faster to the target**. The faster recipe trained on fewer proteins. Full 5M wall time and final 5M quality remain unmeasured for the new recipes.

The **lowest loss after 1M proteins** came from `engram-groups-mixed` at 2.48426, with 2.48399 for its separately scored weight average. Both recipes use the original 16-layer backbone, bidirectional flank memory, packed attention, dropout disabled, Muon at 0.012, higher AdamW rates for embeddings and heads, and selective FP8. The engram adds 15.12M parameters.

**What explains the time record?** The 1M Polar Express trial had extra checks and stopped at 85% of its residue schedule. At the last common check (75%), standard Muon with the same memory and rates was slightly ahead, 2.50589 versus 2.50799. There is no matched 85% score for standard Muon. The 6.63× comparison measures the combined effect of training changes, fewer proteins and stopping earlier. It does not isolate a Polar Express speedup.

![Measured loss against trainer time for the two schedules](speedrun.png)

All times below are minutes and seconds. **HF job** includes setup, data transfer, training, validation and upload. **Trainer to target** ends at the first qualifying fixed-mask check and excludes data staging and upload. Each row is a single run. Modest differences can reflect run-to-run variation.

### 1M schedule

| Recipe | Proteins seen | Final NLL ↓ | Trainer to target | HF job | Peak GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `engram-groups-mixed` | 1,000,000 | 2.48426 | 10:26 | 11:42 | 45.0 |
| `engram-mixed` | 1,000,000 | 2.48766 | 10:37 | 12:06 | 44.5 |
| `groups-mixed` | 1,000,000 | 2.49033 | 10:20 | 11:32 | 44.6 |
| `streams-mixed` | 1,000,000 | 2.49199 | 13:43 | 15:49 | 56.1 |
| `muon12-mixed` | 1,000,000 | 2.49346 | 10:25 | 11:38 | 44.1 |
| `polar-engram-groups-mixed` | 847,170 | 2.49693 | 8:51 | 10:16 | 44.5 |
| `muon18-mixed` | 1,000,000 | 2.50491 | — | 11:38 | 44.6 |
| `normuon-mixed` | 1,000,000 | 2.51073 | — | 11:40 | 44.1 |
| `muon-nodrop` | 1,000,000 | 2.51143 | — | 13:02 | 46.5 |
| `muon-fp8` | 1,000,000 | 2.51161 | — | 11:36 | 39.3 |
| `muon-fused` | 1,000,000 | 2.51216 | — | 11:57 | 44.1 |
| `muon-mixed` | 1,000,000 | 2.51241 | — | 12:04 | 44.1 |
| `paired-engram-groups-mixed` | 1,000,000 | 2.52583 | — | 13:05 | 45.0 |
| `muon` | 1,000,000 | 2.53095 | — | 14:26 | 53.7 |
| `nodrop` | 1,000,000 | 2.60525 | — | 12:11 | 47.2 |
| `fused` | 1,000,000 | 2.60674 | — | 11:51 | 44.8 |
| `fp8` | 1,000,000 | 2.60820 | — | 10:48 | 40.0 |
| `packed` | 1,000,000 | 2.60956 | — | 15:57 | 54.4 |
| `reference` | 1,000,000 | 2.61050 | — | 16:38 | 54.1 |

The first two screens (`reference` and `packed`) restored the full 5M archive before training the 1M prefix. Later screens restored only the required frames. Trainer time for `reference` was 12:52, against 10:20 for `groups-mixed`. The two Polar Express trials used extra validation checks near the end to allow early stopping. The table shows unaveraged weights.

### 5M schedule with automatic stopping

| Recipe | Proteins seen | Final NLL ↓ | Trainer to target | HF job | Peak GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `muon12-mixed` | 1,515,177 | 2.48839 | 15:26 | 18:35 | 44.1 |
| `polar-engram-groups-mixed` | 1,515,177 | 2.49449 | 15:30 | 18:50 | 44.5 |
| `engram-groups-mixed` | 1,515,177 | 2.48706 | 15:27 | 18:54 | 44.5 |
| `groups-mixed` | 1,515,177 | 2.48599 | 15:36 | 19:03 | 44.1 |
| `engram-mixed` | 1,515,177 | 2.48861 | 16:00 | 19:31 | 44.5 |
| `skip-engram-groups-mixed` | 1,515,177 | 2.48457 | 15:52 | 20:04 | 44.5 |

The quickest 5M-schedule job with an uploaded exact crossing was `muon12-mixed`, which completed in **18:35**. Only rows up to the first qualifying validation point were consumed. The original 5M schedule continues to determine learning rates and precision transitions. These short runs were still using mixed precision at stopping. The switch back to BF16 at 80% was tested in the 1M screens.

### Stopped manually

Three jobs started before automatic stopping was added. The trainer wrote crossing weights locally. Only the periodic snapshots uploaded before cancellation survived. For standard Muon with dropout the last upload preceded the target. For the other two the last upload came after it. The paired-head variant was stopped for poor progress. The listed trainer times and NLLs describe the measured validation checks, while the last column identifies the actual uploaded weights.

| 5M schedule | Observation | NLL | Trainer time | Scored step | Saved step |
| --- | --- | ---: | ---: | ---: | ---: |
| `muon-mixed` | First hit | 2.49836 | 12:52 | 4,129 | 6,000 |
| `muon-nodrop` | First hit | 2.49726 | 14:16 | 4,129 | 5,000 |
| `muon` | First hit | 2.49487 | 22:03 | 5,773 | 5,000 |
| `paired-engram-groups-mixed` | Last observed | 2.64849 | 8:07 | 2,477 | 3,000 |

Some of the exploratory 5M jobs started before their 1M comparisons finished. The current launcher requires the matching completed screen first. There is no 1M result for the gated shortcut.

### What helped

- Changing the optimizer made the largest difference. With the same packing and dropout, Muon improved the 1M masked loss from 2.60956 to 2.53095. Disabling dropout brought it to 2.51143.
- At a fixed Muon peak of 0.012, adding flank memory reduced full-screen NLL by 0.00579 with the original AdamW rates and 0.00607 with grouped rates. The grouped pair took 11:32 and 11:42 end to end.
- For fused Muon at 0.006, selective FP8 took 10:30 in the trainer versus 10:41 for BF16, with a 0.00025 NLL increase. There is no full-length FP8 quality result here.
- Two residual streams reduced NLL by 0.00147 but increased trainer time by 32%. Raising the Muon peak from 0.012 to 0.018 worsened NLL by 0.01146. Paired-head updates also lost ground.
- Compare the [verified endpoints and component losses](results.csv), [validation curves](curves.csv) and [manually stopped jobs](stopped.csv). Only MLM was evaluated on held-out data. Checkpoints are private on Hugging Face.

## Fresh 15M run and matched evaluations

The selected recipe is `engram-groups-mixed`, the standard Muon variant with the lowest full 1M loss. Training starts from seed 7 with one warm-up and cosine schedule across both original packs. The first 5M proteins are followed by 10M more, for **4,174,211,648 real residues in 48,522 updates**. A separate checkpoint at 5M still has most of the schedule ahead of it. The older 15M models used a 5M run and a 10M continuation. Parameter count, dropout, rates, precision and scheduling differ, so this is a comparison of complete recipes.

The historical [15M checkpoints and external benchmarks](https://huggingface.co/MichelNivard/RichPLM-UniRef90-15M-H200-Foldcomp/tree/38104fe2af4d361b993ff042d0b95ff530a9e108/evaluation-15m) provide three frozen references. The evaluation uses **final.pt** and adapts their archived workers for the new checkpoint, including the engram in layer probes. Reference weights, data and results remain read-only. The scoring job writes to the new private training repository. The comparison checks the saved assay identities, mask hashes, training order of contact probes and the original eight-loss point estimates. It repeats the earlier overlap exclusions and skips resampling.

- **ProteinGym, CLEAN, DeepLoc and TAPE** use the original retrospective panels, plus exclusions for exact training matches and detected similarities. Matching uses ≥30% identity with ≥80% coverage in both directions. Undetected homology is possible.
- **Unseen contacts** use the original AFDB and experimental CATH splits. Native distance heads and freshly fitted probes are reported separately. The 199 screened experimental chains are a subset of 979.
- **Internal probes** use both the 5,000-protein test set and the original 5,000-protein monitoring set. The test set excluded exact repeats and can contain homologues.

Run each step separately after its predecessor finishes. Both HF commands below are dry runs until you add `--execute`. The 15M launcher allows one 179-minute job with a one-minute buffer under $15. The separate scoring allowance is $5 including a two-minute buffer per job.

```bash
export LONG=YOUR_USERNAME/richplm-eight-15m
python speedrun.py 15m engram-groups-mixed --repo "$LONG"
python speed_eval.py TRAINING_JOB_ID
python -m pip install scikit-learn==1.6.1
python speed_compare.py "$LONG" comparison15m.csv
```

## Benchmark

The [original eight-loss run](https://huggingface.co/MichelNivard/RichPLM-UniRef90-15M-H200-Foldcomp/blob/38104fe2af4d361b993ff042d0b95ff530a9e108/runs/extended/summary.json) achieved **2.499114** masked amino-acid negative log likelihood in **4,084 seconds** of H200 job time. Use that result as a historical comparator. The primary metric is total running seconds including data transfer, compilation, validation, checkpointing and uploads. Scheduling is excluded. Compare final validation loss in nats per masked residue and inspect all component losses. Each configuration runs once, without resampling.

The launcher restores the original shuffled, filtered 5M pack from a pinned, public model revision and verifies the inventory and decompressed frames. The original implementation of the downloader is in its [training archive](https://huggingface.co/MichelNivard/RichPLM-UniRef90-15M-H200-Foldcomp/resolve/38104fe2af4d361b993ff042d0b95ff530a9e108/source/train.tar.gz). The default pilot split in the parent repository is different.

- **5M** schedules up to 5,000,000 training proteins, 1,419,835,055 real residues and 16,478 updates. It uses the original 23-point evaluation schedule until stopping.
- **1M** takes the first million rows of the same training split, retains the original training-pack bond normalisation and runs its own full learning-rate schedule. The standard six evaluation points cover 0%, 10%, 25%, 50%, 75% and 100% of residues. This screen does not reproduce the first fifth of the longer schedule.
- All schedules use 5,000 held-out proteins and 214,270 fixed masked residues. A mask hash mismatch aborts training. Seed 7, context 512, 98,304 padded positions per update and a 3% warm-up followed by cosine decay are fixed. The same row order and input corruption apply within each scale. Dropout draws can differ.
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
python speedrun.py 1m engram-groups-mixed --repo "$OUT" --minutes 18
python speedrun.py 5m engram-groups-mixed --stop-at-target --repo "${OUT}-target" --minutes 28
```

**Screen before promotion.** Both commands are dry runs. Finish the matching 1M job and review its loss and wall time before launching the 5M schedule. The launcher checks the account's completed 1M jobs for the same recipe and experiment tag and verifies the result before creating a paid 5M job. It never promotes a run automatically. The first runs the full 1M screen when submitted. The second keeps the 5M learning-rate schedule and stops at the first qualifying validation. Use the default 85-minute timeout without `--stop-at-target` for full-length training. A short timeout can expire before reaching the target. For a 1M time trial the same flag adds checks at 80%, 85%, 90% and 95%. No run stops on minibatch training loss.

The launcher checks the hardware catalogue and live rate. Add `--execute` to submit paid work. Use a fresh private output name for every run. Submit one at a time and wait for the job ID before the next submission. The Jobs ledger reserves the full timeout for pending, running or failed jobs. Completed jobs use metered running time rounded up to whole minutes. For canceled jobs without a duration, the launcher uses elapsed time to the first observed cancellation as an upper bound and caches the timestamp locally. The 1M and 5M jobs keep a two-minute buffer. Each of those scales has a separate $25 ceiling across the account's visible jobs carrying the same experiment tag. There are no automatic retries. Use `--minutes` to override the 24-minute or 85-minute default timeout. The limiter cannot coordinate simultaneous submissions from independent machines.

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
| `polar-engram-groups-mixed` | Apply the five-stage [Polar Express](https://arxiv.org/abs/2505.16932) polynomial in place of fixed Newton–Schulz coefficients. |
| `paired-engram-groups-mixed` | Use Polar Express, with [independent updates per pair of query or key heads](https://github.com/KellerJordan/modded-nanogpt/pull/253). The V and output matrices stay whole. |
| `skip-engram-groups-mixed` | Add one gated shortcut inspired by [record 77](https://github.com/KellerJordan/modded-nanogpt/pull/241). Add the output of block 4 just before block 8. Keep every attention layer. |

The full-stack FP8 variants are 1M diagnostics. At 5M and 15M the mixed recipes keep the first two and last two blocks in BF16. The projection modules in layers 3–14 use FP8 only when the fraction of residues processed at step start is at least 3% and below 80%. The attention kernel runs in BF16. Heads and validation stay on the original path throughout. The worker verifies the set of FP8 modules at each transition.

The [Muon](https://github.com/KellerJordan/Muon) implementation batches like-shaped layers, separates Q, K and V and applies five Newton–Schulz iterations. Momentum rises from 0.85 to 0.95 over 300 steps. Embeddings, layer norms, biases and all prediction heads stay on fused AdamW at peak 0.0003 unless grouped rates are enabled. The precision check covers all 48 Transformer Engine modules and the training modules share FP32 parameters with the original evaluation model. Each chain gets its own segment, including a separate alignment segment if required. The packed kernel calls the PyTorch FlashAttention operators in the pinned NVIDIA container.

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

Each output repository contains the submitted source archive and a directory under `runs/RECIPE/`. Look for `summary.json`, `steps.jsonl`, `validation_curve.json`, `latest.pt` and `final.pt`. At 5M or with target stopping enabled, the first validation point at or below 2.4991136020297073 also saves `target.pt`. This is a discrete check. The model may have reached that loss earlier between validation points. All inference checkpoints load through `model.load_checkpoint_model`. Latest snapshots include optimizer state. The speedrun launcher starts fresh runs only. FP8 scaling history is transient, so snapshots do not provide exact FP8 replay.

```bash
python speed_report.py work/report
```

The `proteins` field labels the planned schedule. Use `seen` and `residues` for actual exposure. `train_s` includes the trainer startup and validation through the unaveraged checkpoint. `job_s` includes HF setup, downloads, optional tail scoring and uploads. `first_target_train_s` is measured after scoring and before writing the crossing snapshot.

This checks completed jobs against the fixed panel, run settings and weighted loss before exporting aggregate CSV files. The `train_*` columns average the final 20 minibatches logged at 50-step intervals, excluding the separate endpoint batch. These are training diagnostics. The training curves track held-out amino-acid MLM. Additional evaluations are separate. Peak GB is decimal PyTorch allocated memory. Reserved memory is reported separately. Neither includes every external CUDA allocation. These are H200 timings. An 80 GB working set is a portability target and does not establish H100 performance.

For offline checks install CPU PyTorch, PyArrow and zstandard in addition to the launcher requirements, then run `OMP_NUM_THREADS=1 python -m unittest test_speedrun test_recipes test_uniref90 test_hf90`. The packed attention test substitutes segmented CPU SDPA to check boundaries, losses and gradients. The paid runs exercise the actual CUDA kernels.

The parent launch scripts remain available for reproducing prior work. See the [original instructions](https://github.com/MichelNivard/RichPLM-HF/tree/1805657ba66d8264ea5d9053c03fb2d306e4a34f#readme). Use `speedrun.py` for this benchmark.
