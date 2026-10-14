# Arabic & Moroccan Darija Hate Speech Detection

Multi-model system that flags hateful tweets in **Modern Standard Arabic, Arabic dialects and Moroccan Darija (Arabic *and* Latin "Arabizi" script)**. Four classifiers (two fine-tuned transformers, a CNN, a TF-IDF + LinearSVC baseline) are served through a Flask app. A weighted soft-voting ensemble of the two transformers gives the final verdict, and the app shows every model's prediction plus the preprocessing steps.

> Master 2 project. Stack: PyTorch, TensorFlow/Keras, Hugging Face Transformers, scikit-learn, Flask.

## Results

| Model | Training data | Held-out accuracy | F1 |
|---|---|---|---|
| **AraBERT-Twitter** (`aubmindlab/bert-base-arabertv02-twitter`) | arHate, 33.7k tweets | **93.21%** | 0.921 (weighted) |
| **MorrBERT** (`otmangi/MorrBERT`) | Moroccan Darija, 20.4k texts | **89.91%** | 0.892 (weighted) |
| CNN (Embedding, Conv1D, GlobalMaxPool) | arHate + Darija merged | 85.89% | n/a |
| LinearSVC on TF-IDF | arHate | not recorded in notebooks | n/a |

Numbers come from the Hugging Face `trainer_state.json` checkpoints (epoch 3) and the Keras logs in `notebooks/`. Split: 75/25, `random_state=25` for the transformers. Each model is scored on its own test split, so rows are not a like-for-like benchmark.

![Accuracy per model](docs/figures/model_comparison.png)

![F1 per epoch](docs/figures/f1_per_epoch.png)

Full loss/accuracy curves: [`docs/figures/training_curves.png`](docs/figures/training_curves.png). Validation loss rises after epoch 1 while accuracy keeps improving or plateaus, which points to over-confidence. Early stopping or label smoothing is the obvious next step.

## Datasets

Both are moderately imbalanced (about 1 hateful for every 2 non-hateful in arHate), so F1 is reported next to accuracy.

![Class balance](docs/figures/datasets.png)

## Architecture

```mermaid
flowchart LR
    U([User tweet]) --> F[Flask app]
    F --> P{Preprocessing}
    P -->|AraBERT preprocessor| A[AraBERT-Twitter<br/>generalist]
    P -->|raw text| M[MorrBERT<br/>Darija specialist]
    P -->|normalised + TF-IDF| S[LinearSVC]
    P -->|normalised + padded seq| C[CNN]
    A -->|P hate × 0.4| E((Soft-voting<br/>ensemble))
    M -->|P hate × 0.6| E
    E --> V[[Verdict + score]]
    S --> R[Per-model panel]
    C --> R
    A --> R
    M --> R
    V --> UI[Web UI]
    R --> UI
```

### Text preprocessing (`Hate-Tweet-Flask/functions.py`)

```mermaid
flowchart TD
    A[Raw tweet] --> B[Strip URLs, @mentions, #hashtags]
    B --> C["De-flood repeated chars<br/>bzaaaaaf → bzaaf"]
    C --> D["Arabic normalisation<br/>tashkeel, tatweel, alif, ta marbuta, ya"]
    D --> E["Keep Arabic + Latin + digits<br/>(3, 7, 9 are letters in Arabizi)"]
    E --> F[Stop-word filtering]
    F --> G[Clean text for SVC and CNN]
```

Design choice: Latin script and digits are kept on purpose, because Darija is often typed as Arabizi and MorrBERT handles it well.

### Training and serving pipeline

```mermaid
flowchart LR
    subgraph Data
      D1[(arHate<br/>33,740)] 
      D2[(Darija offensive<br/>20,402)]
    end
    subgraph Notebooks
      N1[arabert.ipynb] 
      N2[morrbert.ipynb]
      N3[cnn.ipynb]
      N4[ML.ipynb]
      N5[ensemble.ipynb]
    end
    subgraph Artifacts["Hate-Tweet-Flask/models"]
      W1[arabert_twitter]
      W2[morrbert_darija]
      W3[nlp_cnn_model.keras]
      W4[linearsvc + tfidf .joblib]
    end
    D1 --> N1 --> W1
    D2 --> N2 --> W2
    D1 & D2 --> N3 --> W3
    D1 --> N4 --> W4
    W1 & W2 & W3 & W4 --> API[Flask predictor]
```

### CNN baseline

![CNN architecture](docs/figures/cnn_architecture.png)

## Why an ensemble of a generalist and a specialist

AraBERT-Twitter knows MSA and Gulf/Levantine tweets. MorrBERT knows Moroccan Darija, including Latin script. Averaging their hate probabilities (0.4 / 0.6) lets the dialect specialist carry more weight on code-switched Moroccan text. The weights are set by hand; they are not yet tuned on a validation set (see roadmap).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd Hate-Tweet-Flask
python app.py          # http://127.0.0.1:5000
```

Model weights for the web app live in `Hate-Tweet-Flask/models/`. Models load once at start-up, which can take a minute.

Regenerate the figures in this README:

```bash
python docs/make_figures.py
```

## Repository layout

```
Hate-Tweet-Flask/   Flask app, inference code, packaged models
notebooks/          Training + evaluation (AraBERT, MorrBERT, CNN, SVC, ensemble)
datasets/           arHate, Moroccan Darija offensive-language data, extras
src/                Shared preprocessing + stop-word lists
articles/           Reference papers
docs/               Figures and figure script
```

## Potential and roadmap

Where this can go, roughly in order of payoff:

- **Tune the ensemble.** Fit weights or a logistic-regression stacker on a validation set, and add the CNN and SVC as extra voters. Report ensemble accuracy and F1 (not yet measured).
- **Calibrate and threshold.** Validation loss grows while accuracy rises; temperature scaling would make the confidence score trustworthy, and the 0.5 cut-off can be moved to favour recall for moderation use.
- **Full evaluation.** Per-class precision/recall, confusion matrices, cross-dialect tests (train on arHate, test on Darija) and k-fold runs for confidence intervals.
- **Explainability.** Highlight tokens driving each prediction (SHAP or attention) so moderators see why a tweet was flagged.
- **Fine-grained labels.** Split "hate" into categories (religion, ethnicity, gender) and add a severity score.
- **Productionise.** FastAPI + ONNX/quantised models for low latency, a batch endpoint, Docker, and a moderation-queue UI with human feedback for active learning.
- **Language coverage.** More dialects (Egyptian, Gulf, Maghrebi) and Arabizi-specific data.

## Notes and limitations

- The SVC has no recorded metric in the notebooks; the CNN figure is from a single run.
- Datasets are public research corpora; labels reflect their annotators' definitions of hate.
- Moderation tooling should keep a human in the loop.

## References

- Khezzar, R., et al. (2023). *arHateDetector: detection of hate speech from standard and dialectal Arabic Tweets.*
- Moussaoui & El Younoussi (2023). *otmangi/MorrBERT.*
- Ibrahimi & Mourhir (2023). *Moroccan Darija Offensive Language Detection Dataset.*


Papers used for the project are in [`articles/`](articles/) (arHateDetector, MSTD Moroccan sentiment dataset, WANLP 2021, and others). Project plan: `Project Plan_ Arabic Hate Speech Detection.pdf`.
