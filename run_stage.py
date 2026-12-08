"""Run research stages into new output directories, preserving released results."""
from pathlib import Path
import argparse, importlib, sys

ROOT=Path(__file__).resolve().parent
STAGES={'tft':('model_01','run_modern_probability_rolling'),
        'itransformer':('model_01','run_modern_probability_rolling'),
        'patchtst':('model_01','run_patchtst_quantile_rolling'),
        'chronos':('model_01','run_chronos2_lora_rolling'),
        'graph':('model_02','run_causal_tailshapformer'),
        'matched':('abl_matched','run_matched'),
        'dependence':('mech_05','run_dependence_experiment'),
        'joint':('dec_06','run_joint_experiment'),
        'response':('dec_05','evaluate_independent_response'),
        'attribution':('mech_03','run_model02_kernel_window_shap')}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=STAGES)
    p.add_argument('--output',required=True,type=Path)
    a,extra=p.parse_known_args()
    if extra and extra[0]=='--':extra=extra[1:]
    if a.output.exists():raise FileExistsError('Select a new output directory')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    folder,name=STAGES[a.stage];sys.path.insert(0,str(ROOT/'code'/folder));m=importlib.import_module(name)
    sys.argv=[name]+extra
    if a.stage in ['tft','itransformer']:
        m.CORRECTION_ROOT=a.output
        sys.argv+=['--model','TFT-quantile' if a.stage=='tft' else 'iTransformer-quantile']
    elif a.stage=='chronos':m.OUT_ROOT=a.output
    elif a.stage=='response':m.OUT=a.output
    else:sys.argv+=['--output-dir' if a.stage in ['graph','attribution'] else '--output',str(a.output)]
    m.main()

if __name__=='__main__':main()
