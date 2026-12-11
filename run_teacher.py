"""Portable CPU teacher driver added for the public study export."""
import argparse,csv,json,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from teacher_model import SASRecTeacher
from teacher_data import build_sasrec_inputs,SASRecDataset
from train_teacher import train_one_epoch,evaluate_teacher

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
 modes=p.add_mutually_exclusive_group(required=True);modes.add_argument('--preflight-only',action='store_true');modes.add_argument('--train',action='store_true')
 args=p.parse_args();config=json.loads(Path(args.config).read_text(encoding='utf-8'))
 model_config=config['model'];train_config=config['training'];torch.set_num_threads(train_config.get('num_threads',4))
 inputs={}
 for split in ('train','valid'):
  with Path(config[split+'_file']).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
  if not rows:raise ValueError('Empty '+split+' split')
  batch=build_sasrec_inputs(rows,model_config['n_items'],model_config['max_length'])
  if batch['targets'].min()<0 or batch['targets'].max()>=model_config['n_items']:raise ValueError('Target outside catalog')
  if batch['history'].min()<0 or batch['history'].max()>model_config['n_items']:raise ValueError('History outside catalog')
  inputs[split]=SASRecDataset(batch)
 report={'status':'preflight_passed','train_examples':len(inputs['train']),'valid_examples':len(inputs['valid']),'model_loaded':False}
 if args.preflight_only:print(json.dumps(report));return
 if train_config['epochs']<1 or train_config['batch_size']<1:raise ValueError('Positive epochs and batch size required')
 output=Path(config['output_dir']);output.mkdir(parents=True,exist_ok=False)
 torch.manual_seed(train_config['seed']);generator=torch.Generator().manual_seed(train_config['seed'])
 model=SASRecTeacher(**model_config);optimizer=torch.optim.AdamW(model.parameters(),lr=train_config['learning_rate'],weight_decay=train_config['weight_decay'])
 train=DataLoader(inputs['train'],batch_size=train_config['batch_size'],shuffle=True,generator=generator)
 valid=DataLoader(inputs['valid'],batch_size=train_config['batch_size'],shuffle=False)
 history=[];best=-1.;criterion=nn.CrossEntropyLoss()
 for epoch in range(1,train_config['epochs']+1):
  training=train_one_epoch(model,train,optimizer,criterion);validation=evaluate_teacher(model,valid,criterion)
  row={'epoch':epoch,'train':training,'valid':validation};history.append(row)
  if validation['recall10']>best:
   best=validation['recall10'];checkpoint={'model_config':model_config,'model_state':model.state_dict(),'optimizer_state':optimizer.state_dict(),
    'train_config':train_config,'epoch':epoch,'valid':validation,'torch_rng_state':torch.get_rng_state(),'loader_rng_state':generator.get_state()}
   temporary=output/'best_teacher.pt.tmp';torch.save(checkpoint,temporary);temporary.replace(output/'best_teacher.pt')
  (output/'history.json').write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8');print(json.dumps(row),flush=True)
 (output/'public_driver_config.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
