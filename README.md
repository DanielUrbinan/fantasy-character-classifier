# Archetype · Fantasy character classification

**Daniel Urbina** · Python, scikit-learn, PyTorch, CLIP and Streamlit

Can you tell whether a character is a hero or an enemy from a portrait? My first classifier struggled with that question. I changed the task to focus on what a viewer can see, such as clothing, weapons and anatomy. The app ranks three descriptions for each upload — **civilian**, **combatant** and **creature**.

[Read the one-page case study](docs/Daniel_Urbina_Archetype.pdf) · [Audit the predictions](notebooks/04_clip.ipynb) · [Inspect the prompts](src/clip_model.py)

<img src="assets/demo.png" alt="Streamlit app ranking a fantasy portrait as civilian, combatant and creature" width="480">

## What I found

The selected CLIP prompts classified **21 of 32 external images correctly**. Recall was highest for civilians (7/9), followed by creatures (7/10) and combatants (7/13). Of the six missed combatants, four were labeled civilian and two creature. The next data collection should include more varied costumes and characters with partially visible equipment.

| CLIP configuration | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| V1 · one description per class | 21/32 | 65.63% | 0.6611 |
| V2 · five descriptions per class | 20/32 | 62.50% | 0.6269 |

Only one image separates the two runs. I used these results to select V1, so this is an exploratory evaluation. A fresh test set with distinct characters would give a better estimate of generalization. The app applies softmax over three prompts and always picks a class, even for unrelated uploads. Its scores are relative and uncalibrated.

![Repeated validation for logistic regression and the external CLIP confusion matrix](assets/results.png)

## How the project evolved

1. [Color features and decision trees](notebooks/01_baselines.ipynb) established a baseline for story roles.
2. [Transfer learning](notebooks/02_transfer_learning.ipynb) replaced color summaries with 1,280 features from frozen MobileNetV2. I compared logistic regression, tree classifiers and a majority baseline.
3. [Visual archetypes](notebooks/03_archetypes.ipynb) introduced new labels and tested the effect of nine synthetic creatures. In repeated validation on 103 originals, logistic regression with C=10 averaged 72.12% accuracy across 50 folds. It scored 12/33 on an earlier external set. The 33-image and 32-image runs have different denominators and cannot establish a paired improvement.
4. [Zero-shot classification](notebooks/04_clip.ipynb) compares the image directly with English descriptions using [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32). All weights stay frozen. V2 averages normalized text features per class before normalizing again.

## Run the app

Use Python 3.11 in a fresh virtual environment. From the repository root run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The first prediction downloads the model from Hugging Face. Allow time and memory for the CPU model. The app reads JPG, JPEG, PNG and WebP images up to 24 megapixels. It does not write uploads to disk. Use artwork you have permission to share.

For Streamlit Community Cloud, connect the repository, select its main branch, set the entry point to `app.py` and choose Python 3.11. Verify an upload after the build and check public access in a signed-out browser before sharing.

## Reproduce the analysis

Install the research dependencies in a separate environment. From the repository root run

```bash
python -m pip install -r research.txt
python -m unittest discover -s tests
python src/plot_results.py
python -m jupyterlab
```

The four notebooks read the included tables without a model download when the private dataset is absent. See [data and methods](docs/methods.md) for optional image runs, source tables and corrections. Source artwork and private feature caches are excluded.
