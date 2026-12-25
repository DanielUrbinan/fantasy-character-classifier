"""Regenerate the README figure using only archived predictions and CV folds."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
runs = pd.read_csv(root / 'results/repeated_cv.csv')
pred = pd.read_csv(root / 'results/clip_v1_external.csv')
counts = pd.crosstab(pred.actual, pred.predicted)
plt.rcParams.update({'text.color':'#edf4fc','axes.labelcolor':'#b8cee0','xtick.color':'#b8cee0',
                     'ytick.color':'#b8cee0','font.size':11,'axes.edgecolor':'none'})
fig,(a,b) = plt.subplots(1,2,figsize=(11,4.8),facecolor='#0b1b2d')
fig.subplots_adjust(top=.74,bottom=.21,left=.10,right=.95,wspace=.50)
for axis in (a,b):
    axis.set_facecolor('#0b1b2d')
    axis.tick_params(length=0,pad=8)
fig.text(.07,.88,'MobileNetV2  /  repeated validation',size=15,weight='bold')
fig.text(.07,.81,'103 originals   ·   5 folds × 10 repeats',color='#91d9ec')
fig.text(.56,.88,'CLIP V1  /  external evaluation',size=15,weight='bold')
fig.text(.56,.81,'32 images   ·   21 correct predictions',color='#91d9ec')
scores=runs.groupby('C').accuracy.mean()*100
a.set_xlim(0,100)
a.barh(scores.index.astype(str),scores,color=['#6d9bb9','#bde2c9','#6d9bb9','#6d9bb9','#6d9bb9'])
a.invert_yaxis()
for i,v in enumerate(scores):
    a.text(v+2,i,f'{v:.2f}%',va='center')
a.set_ylabel('Logistic regression C')
a.set_xlabel('Mean accuracy (%)')
b.imshow(counts,cmap='Blues',vmin=-1,vmax=9)
b.set_xticks(range(3),counts.columns,fontsize=10)
b.set_yticks(range(3),counts.index,fontsize=10)
b.set_xlabel('Predicted class')
b.set_ylabel('Actual class')
for i in range(3):
    for j in range(3):
        b.text(j,i,str(counts.iloc[i,j]),ha='center',va='center',size=16,
               color='white' if i==j else '#0b1b2d',weight='bold')
fig.savefig(root/'assets/results.png',dpi=160)
