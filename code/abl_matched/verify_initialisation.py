"""Check that the graph ablation changes connectivity, not parameter initialisation."""
import json
from pathlib import Path
import torch
from run_matched import graph, initialise

root=Path(__file__).resolve().parents[2]
initialise(20261007)
a=graph.CausalTailSHAPformer(8,use_variable_mask=True)
state_a=torch.get_rng_state().clone()
initialise(20261007)
b=graph.CausalTailSHAPformer(8,use_variable_mask=False)
state_b=torch.get_rng_state().clone()
assert a.state_dict().keys()==b.state_dict().keys()
assert all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict())
assert torch.equal(state_a,state_b)
record=dict(parameter_initialisation_equal=True,rng_consumption_equal=True,
            parameters=sum(p.numel() for p in a.parameters()),covariates=8)
out=root/'experiments/ABL-MATCHED-20261006/results/matched_20261006/initialisation_audit.json'
out.write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record))
