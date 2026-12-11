"""Read aggregate historical results without loading models or external assets."""
from pathlib import Path
import argparse,json,math
ROOT=Path(__file__).resolve().parents[1]

def check(data):
 n=data['dataset']['valid_records'];assert n==4532
 for row in list(data['sft'].values())+list(data['rl'].values()):
  assert row['num_examples']==n
  assert 0<=row['NDCG@10']<=row['Recall@10']<=1
  assert abs(row['Recall@10']*n-round(row['Recall@10']*n))<1e-8
 assert data['rl_diagnostics']['primary_endpoint']==1024
 treatment=data['rl']['treatment_aux01_fp32_lr3e7_001024hist']
 control=data['rl']['treatment_fp32_lr3e7_001024hist']
 assert round((control['Recall@10']-treatment['Recall@10'])*n)==5
 assert data['sft']['content_div']['Recall@10']>data['sft']['content_cf_div']['Recall@10']

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
 data=json.loads((ROOT/'results/validation.json').read_text(encoding='utf-8'))
 if a.check:check(data)
 print('condition | Recall@10 | NDCG@10')
 for name,row in data['sft'].items():print(f"SFT {name} | {row['Recall@10']:.9f} | {row['NDCG@10']:.9f}")
 for name in ('native_lr3e6_001024hist','control_fp32_lr3e6_001024hist','treatment_fp32_lr3e7_001024hist','treatment_aux01_fp32_lr3e7_001024hist'):
  row=data['rl'][name];print(f"{name} | {row['Recall@10']:.9f} | {row['NDCG@10']:.9f}")
 print('Aggregate consistency checked; this command does not recompute raw predictions.' if a.check else 'Historical valid summaries; raw assets are not distributed.')

if __name__=='__main__':main()
