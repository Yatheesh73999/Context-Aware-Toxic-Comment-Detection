# Context-Aware Toxic Comment Detection

A research prototype for classifying comment toxicity and studying the trade-off between catching harmful comments and incorrectly flagging benign ones. The project compares neural models trained from scratch with pretrained DistilBERT representations.

> **Use responsibly:** This is an educational decision-support experiment, not a production moderation system. Toxicity labels are based on human annotations and are subjective. Models can misclassify dialects, quoted language, counterspeech, and comments that depend on wider conversation context. Do not use predictions as the sole basis for removing content or sanctioning users; provide human review and an appeal path.

## Project phases

### Phase 1: neural-network baselines

`phase1_deep_learning.ipynb` loads the Google Civil Comments dataset, prepares a stratified training sample, and compares an ANN, CNN, LSTM, and LSTM with attention. It selects a decision threshold using validation data, minimizing false-positive rate subject to a recall target.

### Phase 2: contextual transformer models

`phase2_distilbert.ipynb` compares frozen and fine-tuned DistilBERT models using the same dataset partitions. Run Phase 1 first: Phase 2 uses its prepared CSV splits, sample indices, result summaries, and saved baseline models.

## Reported outcome

The supplied project report records the fine-tuned DistilBERT model at **92.01% accuracy**, **0.7240 test PR-AUC**, **6.89% false-positive rate**, and **79.33% recall** on 95,502 test comments. It reports 6,117 fewer false positives than the CNN comparison, alongside 94 additional missed toxic comments. The reported recall is below the 80% validation target. These figures are transcribed from the supplied report and were not reproduced by rerunning training during repository preparation. The report also notes that preprocessing differed between phases, limiting direct causal comparisons.

The checked-in `plots/` and `results/` contain compact Phase 1 aggregate artifacts. Raw comments, per-comment predictions, datasets, and model weights are not included.

## Dataset and privacy

The notebooks use [Google Civil Comments](https://huggingface.co/datasets/google/civil_comments). Review the dataset card and its terms before use. The dataset contains user-generated text, including potentially offensive content, and is intentionally not stored in this repository.

Running Phase 1 downloads the dataset through Hugging Face Datasets and writes full `train.csv`, `validation.csv`, and `test.csv` splits under the local `data/` directory. Phase 2 reads those files and `data/sampled_indices.npy`. Local data, cached Arrow files, checkpoints, and trained weights are excluded by `.gitignore`.

## Run locally

Python 3.11 is recommended. Model training is resource-intensive; a compatible GPU is recommended, especially for Phase 2.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

In Jupyter, run `phase1_deep_learning.ipynb` from top to bottom first. Then run `phase2_distilbert.ipynb`. The first run downloads the dataset and model assets and may require substantial disk space and compute time.

## Repository contents

- `phase1_deep_learning.ipynb` — portable Phase 1 training and evaluation workflow
- `phase2_distilbert.ipynb` — portable Phase 2 transformer workflow
- `plots/` — compact Phase 1 visualizations
- `results/` — aggregate Phase 1 metrics and training summaries
- `requirements.txt` — Python dependencies

Notebook outputs have been cleared so comment text and large rendered outputs are not embedded in the notebooks. The supplied Word report is omitted because it contains a personal-name attribution and quoted user-generated content; the assignment brief is also not included.

## Limitations

- Toxicity is not an objective property; labels can encode annotator and dataset biases.
- A comment-only model does not see the full thread, speaker intent, or community norms.
- Threshold choice changes the balance between false positives and false negatives.
- The reported test recall is below the validation target; results do not establish deployment readiness.
- Treat the model as a research prototype and evaluate it for the intended population and use case before any real-world use.
