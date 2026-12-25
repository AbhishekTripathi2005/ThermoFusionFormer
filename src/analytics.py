"""Load the supplied v5 research tables."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'antiuav_paper'
LABELS = {'fixed_g1':'Fixed gap 1','fixed_g2':'Fixed gap 2','fixed_g3':'Fixed gap 3','fixed_g4':'Fixed gap 4','random_gap':'Random gap','adaptive':'Adaptive','adaptive_local':'Local adaptive','asym_adaptive':'Asymmetric','gapfilm_adaptive':'GapFiLM adaptive','learned_gumbel':'Learned Gumbel + GapFiLM'}
METRICS = {'precision':'Precision','recall':'Recall','F1':'F1 score','mAP50':'mAP@50','mAP50_95':'mAP@50–95'}

def table(filename):
    try:
        df = pd.read_csv(DATA / filename)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    df.columns = df.columns.str.strip()
    return df

def headline():
    summary = table('summary_mean_std.csv').query('split == "test"')
    learned = summary.loc[summary.variant == 'learned_gumbel'].iloc[0]
    fixed = summary.loc[summary.variant.str.startswith('fixed_')].sort_values('mAP50_mean',ascending=False).iloc[0]
    return learned, fixed
