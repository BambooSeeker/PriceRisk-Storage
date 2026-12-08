"""Reload each trusted project checkpoint with its manifest and replay test forecasts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run_matched import graph, initialise

root=Path(__file__).resolve().parents[2]
out=root/'experiments/ABL-MATCHED-20261006/results/matched_20261006'
torch.set_num_threads(4)
panel=pd.read_parquet(graph.PANEL)
rows=[]
for market in ['FR','ES']:
    samples=graph.collect_rolling_samples(panel,market)
    for manifest_path in sorted((out/market).glob('*/*/manifest.json')):
        m=json.loads(manifest_path.read_text())
        folder=manifest_path.parent
        checkpoint=folder/'model_checkpoint.pt'
        assert graph.sha256(checkpoint)==m['checkpoint_sha256']
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        initialise(m['monthly_seed'])
        model=graph.CausalTailSHAPformer(len(saved['feature_names']),use_variable_mask=m['use_variable_mask']).to(graph.DEVICE)
        model.load_state_dict(saved['state_dict'],strict=True)
        month=pd.Timestamp(m['test_month'])
        test=[x for x in samples if x[0].strftime('%Y-%m')==m['test_month']]
        arrays=graph.to_arrays(test,saved['y_mean'],saved['y_std'],saved['x_mean'],saved['x_std'])
        actual=graph.predict_frame(model,arrays,saved['y_mean'],saved['y_std'],market,month)
        expected=pd.read_csv(folder/'test_predictions_raw.csv')
        columns=['actual','q10_raw','q50','q90_raw']
        np.testing.assert_allclose(actual['actual'],expected['actual'],rtol=0,atol=1e-10)
        # Float32 inference can vary with BLAS/backend; 0.001 EUR/MWh is below
        # the cent precision of printed forecast metrics. Record the actual error.
        np.testing.assert_allclose(actual[columns[1:]],expected[columns[1:]],rtol=0,atol=1e-3)
        rows.append(dict(market=market,month=m['test_month'],variant=m['variant'],
                         max_abs_difference=float(np.abs(actual[columns].to_numpy()-expected[columns].to_numpy()).max())))
record=dict(status='passed',checkpoints=len(rows),atol=1e-3,
            max_abs_difference=max(r['max_abs_difference'] for r in rows),details=rows)
(root/'reproduced').mkdir(exist_ok=True)
(root/'reproduced/checkpoint_replay.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in record.items() if k!='details'}))
