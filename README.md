# BlurCheck

**Is your photo sharp?** BlurCheck tells you whether a photo is sharp, out of focus or shaken, and how to fix it.

![A shaken photo in BlurCheck: the verdict, what to do, and an arrow that shows the direction of the shake](report/figures/screen_result.png)

It was built with airport signs in mind. An app that reads signs is useless if the photo is blurry, and "blurry" is not enough to know: if the focus was missed you refocus, if your hand moved you hold the phone still.

- **Drop one photo** and get a verdict, a fix, and the reasons behind it.
- **Drop many** and find the blurry ones.
- **Open the camera** and it takes the photo by itself as soon as the picture is sharp.

BlurCheck is a term project for *Introduction to Machine Learning* at Istanbul University-Cerrahpaşa. The [report](report/report_tr.pdf) is in Turkish.

## Dataset and method

- **Dataset:** [Blur dataset](https://www.kaggle.com/datasets/kwentar/blur-dataset) on Kaggle (CC0). 350 scenes, each photographed three times with the same device: sharp, out of focus and shaken. That makes 1,050 photos in three balanced classes.
- **Preprocessing:** duplicate files are removed, every photo is turned to grayscale and shrunk, then described with four features. The features are standardized inside the model pipeline.
- **Split:** 280 scenes for training and 70 for testing. The three photos of a scene always stay on the same side, so nothing leaks into the test.
- **Models:** logistic regression, KNN, decision tree, random forest and SVM. A single sharpness threshold serves as the baseline.
- **Hyperparameters:** grid search over 122 combinations with 5-fold cross-validation on the training scenes. The grids are in [`blurcheck/train.py`](blurcheck/train.py).
- **Evaluation:** accuracy, precision, recall and F1 on the test scenes, and a separate check on devices the model had never seen.

## Results

Tested on 210 photos from 70 scenes the models had never seen. F1 is the average over the three classes.

| Model | Cross-validation accuracy | Test accuracy | Test F1 |
|---|---|---|---|
| Single threshold (variance of the Laplacian) | 73.0% | 70.5% | 0.699 |
| **Logistic regression (used in the app)** | **93.7%** | **94.3%** | **0.943** |
| KNN | 94.4% | 94.8% | 0.948 |
| Decision tree | 91.7% | 89.5% | 0.894 |
| Random forest | 93.5% | 94.3% | 0.943 |
| SVM (RBF) | 94.4% | 92.9% | 0.929 |

The best models are so close that I picked the simplest one. It is only 23 numbers, small enough to run live in the browser of a phone. On devices it had never seen it is right 93.8% of the time.

How the chosen model does on each class:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Sharp | 0.958 | 0.971 | 0.965 |
| Out of focus | 0.956 | 0.929 | 0.942 |
| Camera shake | 0.915 | 0.929 | 0.922 |

## How it works

Every photo is turned to grayscale, shrunk, and described with four numbers:

| Feature | The question it asks |
|---|---|
| Sharpest region | How crisp are the crispest areas? |
| Fine detail | How much fine detail is there, compared with coarser detail? |
| Reblur | How little does the photo change when it is blurred again? |
| Direction agreement | Is detail missing in the same direction everywhere? |

![How the four features are spread over sharp, out of focus and shaken photos](report/figures/features.png)

No single feature separates the three classes, but they make up for each other's weaknesses. The last one tells the two kinds of blur apart. When your hand moves, the whole picture shifts in one direction and detail disappears only along it. When the focus is off, detail fades in every direction at once.

A single photo is judged by the Flask server. The live camera preview, and checks of several photos at once, run the same computation on your own device in JavaScript. Photos are never stored.

The live camera has one more clue. A single frame can't tell real shake from a soft picture, for example in dim light, so the app also compares frames that follow each other. If nothing moved, it rules out camera shake.

## Run it

Tested with Python 3.13. The trained model is included, so there is no need to download the dataset.

```bash
git clone https://github.com/ArdaAyd/blurcheck.git
cd blurcheck
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m app.server
```

Then open <http://localhost:5001>. The very first start can take about half a minute while Python loads the libraries, later ones take a few seconds.

## Train it again

The features of all photos are in `data/features.csv`, which is enough to retrain the models:

```bash
.venv/bin/python -m blurcheck.train
```

To extract the features yourself, download the [Blur dataset from Kaggle](https://www.kaggle.com/datasets/kwentar/blur-dataset) (CC0) and put its `sharp`, `defocused_blurred` and `motion_blurred` folders into `data/blur-dataset/`. Leave out `blur_dataset_scaled`: it holds a second copy of the same photos, and using both would leak test photos into training.

```bash
.venv/bin/python -m blurcheck.build_dataset data/blur-dataset data/features.csv
```

To try the model on your own photos, sort them into `sharp`, `defocus` and `motion` folders and run:

```bash
.venv/bin/python -m blurcheck.evaluate_folder my_photos
```

## Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

They check that the features react to blur as expected, that no scene ends up in both training and test, that the browser gives the same numbers as Python, that the live camera notices movement, and that the app handles bad files. The two browser tests need Node.js and are skipped without it.

## What is where

| Folder | Contents |
|---|---|
| `blurcheck/` | Features, training, prediction, charts |
| `app/` | Flask server and web interface |
| `model/` | The trained model and all results (`results.json`) |
| `report/` | Report (Turkish) and its figures |
| `tests/` | Automated tests |

## Limits

- Very slight blur is called sharp.
- Lights at night and almost empty scenes can mislead it.
- It learned from photos, not from video. In dim light a webcam picture is soft and noisy, so even a steady one may be called out of focus.
- On photos of signs it has only been tested with synthetic blur so far.

## Credits

Photos: [Blur dataset](https://www.kaggle.com/datasets/kwentar/blur-dataset) by Aleksey Alekseev, CC0. The reblur feature follows [Crété-Roffet et al. (2007)](https://doi.org/10.1117/12.702790).

Made by Arda Aydın, December 2026.
