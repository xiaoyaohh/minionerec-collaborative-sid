"""Prepare RQ-VAE initialization with explicit portable inputs; never trains."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from rqvae_model import RQVAE

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--features',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--seed',type=int,default=42)
 a=p.parse_args();output=Path(a.output_dir)
 if output.exists():raise FileExistsError(output)
 torch.set_num_threads(4);torch.manual_seed(a.seed)
 values=np.load(a.features,mmap_mode='r')
 if values.ndim!=2 or not np.isfinite(values).all():raise ValueError('Finite item-by-feature matrix required')
 features=torch.tensor(np.asarray(values),dtype=torch.float32)
 config={'in_dim':features.shape[1],'hidden_dims':(256,128,64),'code_dim':32,'num_levels':3,'n_codes':256,
  'commitment_weight':.25,'sinkhorn_epsilons':(0.,0.,.003),'sinkhorn_iters':50}
 model=RQVAE(**config);model.eval();model.initialize_codebooks(features,seed=a.seed)
 output.mkdir(parents=True,exist_ok=False)
 torch.save({'stage':'initialized','model_config':config,'model_state':model.state_dict(),'seed':a.seed,'n_items':len(features)},output/'initial_rqvae.pt')
 print(json.dumps({'status':'initialized','items':len(features),'output':str(output)}))

if __name__=='__main__':main()
