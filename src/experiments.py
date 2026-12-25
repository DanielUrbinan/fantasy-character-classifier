"""Shared protocols for the four portfolio notebooks."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def synthetic(path):
    return Path(path).name.lower().startswith(('synth-', 'synth_'))


def images(root):
    paths = sorted(p for p in Path(root).rglob('*')
                   if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.webp', '.png'})
    if not paths:
        raise ValueError(f'No supported images in {root}')
    return paths


def logistic(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def folds(y, mask):
    """Use the same original validation images in both scenarios."""
    real, extra = np.flatnonzero(~mask), np.flatnonzero(mask)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = {'Original': [], 'Synthetic Augmented': []}
    for tr, va in splitter.split(real, y[real]):
        splits['Original'].append((real[tr], real[va]))
        splits['Synthetic Augmented'].append((np.r_[real[tr], extra], real[va]))
    return splits


def repeated(X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    runs = []
    for c in [1, 10, 25, 50, 100]:
        s = cross_validate(logistic(c), X, y, cv=cv, return_train_score=True,
                           scoring=['accuracy', 'f1_macro'], error_score='raise')
        for i, acc in enumerate(s['test_accuracy']):
            runs.append([c, i//5 + 1, i%5 + 1, s['train_accuracy'][i], acc, s['test_f1_macro'][i]])
    return pd.DataFrame(runs, columns=['C','repeat','fold','train','accuracy','macro_f1'])


def summarize(df):
    return df.groupby('C').agg(train=('train','mean'), accuracy=('accuracy','mean'),
                               std=('accuracy',lambda a: a.std(ddof=0)),
                               macro_f1=('macro_f1','mean')).mul(100).round(4)


def mobilenet(paths):
    """Replicate the frozen 1,280-dimensional feature extractor."""
    import torch
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
    from PIL import Image
    weights = MobileNet_V2_Weights.DEFAULT
    transform = weights.transforms()
    model = mobilenet_v2(weights=weights)
    model.classifier = torch.nn.Identity()
    model.eval().requires_grad_(False)
    features = []
    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as im:
                batch = transform(im.convert('RGB')).unsqueeze(0)
            features.append(model(batch)[0].numpy())
    return np.stack(features), np.array([p.parent.name for p in paths])


def pixel_features(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.pad(im.convert('RGB'), (224, 224)), dtype='float32') / 255
    return [*rgb.mean(axis=(0, 1)), rgb.mean(), rgb.std(), rgb.max(), rgb.min()]
