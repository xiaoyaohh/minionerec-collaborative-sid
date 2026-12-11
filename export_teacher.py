"""Export a frozen teacher input table and training-history support mask."""
import argparse,ast,csv,json
from pathlib import Path
import numpy as np
import torch
from teacher_model import SASRecTeacher

def extract_teacher_vectors(teacher,n_items):
 return teacher.item_embeddings.weight[:n_items].detach().cpu().numpy()

def build_teacher_support(rows,n_items):
 supported=np.zeros(n_items,dtype=bool)
 for row in rows:
  for item in ast.literal_eval(row['history_item_id']):
   if not 0<=item<n_items:raise ValueError('History item outside catalog')
   supported[item]=True
 return supported

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--train-file',required=True);p.add_argument('--output-dir',required=True)
 a=p.parse_args();checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 model=SASRecTeacher(**checkpoint['model_config']);model.load_state_dict(checkpoint['model_state']);model.eval()
 with Path(a.train_file).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 vectors=extract_teacher_vectors(model,model.n_items);support=build_teacher_support(rows,model.n_items)
 if not np.isfinite(vectors).all():raise ValueError('Nonfinite teacher vectors')
 output=Path(a.output_dir);output.mkdir(parents=True,exist_ok=False)
 np.save(output/'teacher_item_input.npy',vectors);np.save(output/'teacher_input_supported.npy',support)
 print(json.dumps({'items':len(vectors),'dimension':vectors.shape[1],'supported_items':int(support.sum())}))

if __name__=='__main__':main()
