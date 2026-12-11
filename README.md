# When the Best Optimizer Changes

Alec Anghel and Niccolo Balestriere · MATH 300

Does the best classifier optimizer change when it gets five chances to choose a learning rate? Four methods trained on five Fashion-MNIST classifiers. AdamW led four models during tuning and one model in the three-seed test comparison. On the small CNN, tuned AdamW averaged 90.57% and beat tuned Adam in all three paired runs, by 0.48, 0.57 and 0.14 percentage points. On the large CNN, tuned Adam and momentum SGD tied exactly at 27,532 correct predictions over the three runs on the same 10,000 test images.

## Reproduce the numbers and figures

In a Python 3.12 environment, open a terminal in the extracted folder or repository and run these commands.

```shell
python -m pip install -r requirements.txt
python reproduce.py
```

The analysis runs locally on CPU. Once its plotting dependencies are installed, it works offline. It reads 100 validation runs and 90 matched test fits from `records/`, checks their fingerprints, rebuilds the learning-rate selections and rankings, and writes results to `output/`. The original four summary tables and the 24 illustrated error records must match their reference checksums for the command to succeed. To choose a different destination, use `python reproduce.py --out ../review-results`.

| In `output/` | What to look for |
|---|---|
| `test_summary.csv` and `rankings.csv` | Validation choices, each seed's test count, the three-seed mean and sample SD, and the leading method or exact tie at each budget. |
| `paired_comparisons.csv` and `budget_changes.csv` | Signed differences in percentage points within matching starts and batch orders. |
| `validation_trials.csv`, `sensitivity.csv`, and `cost.csv` | Individual rates, best-so-far counts, rate sensitivity, chance-level outcomes, times, peak allocated GPU memory, and updates to the 85% validation target. |
| `fashion_mnist_examples.png`, `validation_budget.pdf`, `test_accuracy.pdf`, `loss_curves.pdf`, and `error_examples.png` | The five report figures. `all_loss_curves.pdf` is a five-page atlas for all validation fits. |
| `slide_paired_gaps.csv` and `slide_sgd_gains.csv` | Values plotted in the talk. The matching PNGs show paired AdamW minus Adam differences for two models and the test gain from tuning SGD. |
| `error_examples.csv` and `run_info.json` | The illustrated official test indices, both predictions, error counts, number of agreements, and run totals. |

`records/validation.jsonl` and `records/repeats.jsonl` use one JSON object per fit. Each row includes epoch history, the model and learning rate, parameter count, training controls, updates, target crossing and timing. Repeat records also include the seed pair and class confusion matrix. The 10,000-row `error_predictions.csv` retains only the official class label and the two selected models' predictions for each index. `image_tiles.png` contains 23 labeled source tiles. In top-to-bottom order, `image_indices.json` gives each tile's official zero-based train or test index. These are the 10 training examples and 13 distinct test errors used in the illustrations. `reference.json` records checksums for the inputs and expected numerical outputs. `MANIFEST.sha256` lists the files supplied in this release.

## What the comparison controls

The split used 50,000 training examples and 10,000 validation examples drawn from the official 60,000 training images. Each optimizer used the same five-rate search budget, prescribed starts and shuffled minibatches. Training used batch size 128 and 15 epochs (5,865 updates). The baseline is the first rate tried. The five-rate choice maximizes final-epoch validation accuracy, with ties going to the earlier trial. The two budgets reuse the same three fits whenever they select the same setting. All five classifiers take the full 28-by-28 image, including both widths of the MLP.

The original phase covered SGD, momentum SGD and Adam in 75 validation runs and 66 repeats. The extension added 25 AdamW validation runs and 24 repeats. The existing test benchmark had already been viewed in the original phase. AdamW's nonzero weight decay (0.01 on every parameter) is part of the configuration comparison. The reported means and sample standard deviations use three training-seed pairs. The same official 10,000 examples were evaluated on every seed. The two 10.00% validation outcomes at momentum 0.30 stayed in the analysis.

## Train new models

Training is optional. Review the full grid with `python train.py plan`. For model fitting, also install PyTorch 2.11.0. For example, a CPU install is `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`. For a compatible NVIDIA setup, install the CUDA build for that machine. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

From the source folder, use a new output directory outside it.

```shell
python train.py sweep --out ../fashion-rerun --download
python train.py evaluate --out ../fashion-rerun --download
```

The sweep fetches only the two official training archives and checks both MD5 and SHA-256. It creates fresh validation records and freezes its selected settings in `locked_settings.json`. The evaluation checks the lock, fetches the two official test archives, and fits each distinct selection on the three matched seed pairs. Read `test_summary.json` for the new results. Reuse the same commands and output directory to resume an interrupted stage. Choose a different directory for a separate run. To provide data offline, first run `python train.py prepare --out ../fashion-rerun`, place the four original gzip files in its `data/` subfolder, and omit `--download`. Use `--device cpu` or `--device cuda` to choose a device explicitly.

The reported runs used PyTorch 2.11.0, CUDA 12.8 and one RTX 3080. Fresh times, memory usage, and sometimes scores and rankings depend on hardware, libraries and numerical kernels. Fresh records have their own hashes. Replaying the stored course records is the fastest way to check the published numerical results.

## Data and AI assistance

Fashion-MNIST was created by Han Xiao, Kashif Rasul and Roland Vollgraf. The class images and labels are attributed to Zalando Research under the included MIT license. The full public archives are fetched only when requested. [Dataset](https://github.com/zalandoresearch/fashion-mnist) · [Official license](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/LICENSE) · [Dataset paper](https://arxiv.org/abs/1708.07747)

ChatGPT assisted with implementation, verification, analysis and figure preparation. The report's appendix describes the assistance and the checks performed.
