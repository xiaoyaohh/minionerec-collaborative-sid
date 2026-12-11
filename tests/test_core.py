"""Small CPU invariants. No pretrained models, real histories or network calls."""
import math,unittest
import torch
from teacher_data import build_sasrec_inputs
from teacher_model import SASRecTeacher
from export_sid import build_sid_index
from sid_constraints import TokenTrie,SIDLogitsProcessor
from rec_metrics import compute_ranking_metrics
from rl_rewards import compute_ranking_rewards,compute_group_advantages
from rl_master_optimizer import FP32MasterAdamW
from rl_sft_aux import build_target_rollout
from train_rqvae import compute_collaborative_loss,build_shuffled_teacher
from sft_data import build_sid_rec_example

torch.set_num_threads(1)

class TeacherTests(unittest.TestCase):
 def test_crop_and_right_padding(self):
  rows=[{'history_item_id':'[0, 1, 2, 3]','item_id':'4'},{'history_item_id':'[5]','item_id':'6'}]
  result=build_sasrec_inputs(rows,n_items=12,max_length=3)
  self.assertEqual(result['history'].tolist(),[[1,2,3],[5,12,12]])
  self.assertEqual(result['lengths'].tolist(),[3,1])
 def test_empty_history_rejected(self):
  with self.assertRaises(ValueError):build_sasrec_inputs([{'history_item_id':'[]','item_id':'1'}],12)
 def test_padding_embedding_receives_no_history_gradient(self):
  torch.manual_seed(42);model=SASRecTeacher(n_items=16,max_length=3,hidden_size=8,num_heads=1,dropout=0.)
  result=model(torch.tensor([[1,16,16],[2,3,16]]),torch.tensor([1,2]))
  self.assertEqual(result.shape,(2,16));self.assertTrue(torch.isfinite(result).all())
  torch.nn.functional.cross_entropy(result,torch.tensor([2,4])).backward()
  self.assertEqual(model.item_embeddings.weight.grad[16].abs().sum().item(),0.)

class SIDTests(unittest.TestCase):
 def test_collisions_get_unique_fourth_token(self):
  index=build_sid_index(torch.tensor([[0,0,0],[0,0,0],[1,0,0]]),n_codes=2)
  self.assertEqual(index['0'][:3],index['1'][:3]);self.assertNotEqual(index['0'][3],index['1'][3])
  self.assertEqual(len({tuple(v) for v in index.values()}),3)
 def test_collision_capacity_is_bounded(self):
  with self.assertRaises(ValueError):build_sid_index(torch.zeros((3,3),dtype=torch.long),n_codes=2)
 def test_generation_allows_catalog_paths_without_a_target(self):
  trie=TokenTrie([[1,2,7],[1,3,7],[4,5,7]])
  processor=SIDLogitsProcessor(trie,prompt_length=1)
  masked=processor(torch.tensor([[9],[8]]),torch.zeros((2,10)))
  self.assertEqual(torch.where(torch.isfinite(masked[0]))[0].tolist(),[1,4])
  self.assertEqual(trie.allowed_next([1]),[2,3])
  with self.assertRaises(ValueError):trie.allowed_next([6])
 def test_target_answer_is_outside_history_prompt(self):
  index={'0':['<a_0>','<b_0>','<c_0>','<d_0>'],'1':['<a_1>','<b_1>','<c_1>','<d_0>']}
  example=build_sid_rec_example({'history_item_id':'[0]','item_id':'1'},index)
  target=''.join(index['1']);self.assertNotIn(target,example['prompt']);self.assertEqual(example['response'].strip(),target)

class ObjectiveTests(unittest.TestCase):
 def test_all_miss_group_has_zero_advantage(self):
  rewards=compute_ranking_rewards([['a','b'],['hit','miss']],['absent','hit'])['rewards']
  self.assertTrue(torch.equal(rewards[0],torch.zeros(2)))
  advantage=compute_group_advantages(rewards)
  self.assertTrue(torch.equal(advantage[0],torch.zeros(2)));self.assertGreater(advantage[1,0],0);self.assertLess(advantage[1,1],0)
 def test_fp32_master_accumulates_below_bf16_resolution(self):
  model=torch.nn.Linear(1,1,bias=False).to(torch.bfloat16)
  with torch.no_grad():model.weight.fill_(1.)
  optimizer=FP32MasterAdamW(model,lr=1e-5,weight_decay=0.)
  for _ in range(2):
   optimizer.zero_grad();model.weight.float().sum().backward();optimizer.step()
  self.assertEqual(model.weight.item(),1.)
  self.assertLess(optimizer.master_parameters[0].item(),1.)
  self.assertEqual(optimizer.state[optimizer.master_parameters[0]]['exp_avg'].dtype,torch.float32)
  optimizer.assert_consistent()
 def test_teacher_is_fixed_and_unsupported_items_are_masked(self):
  torch.manual_seed(42);quantized=torch.randn(3,4,requires_grad=True);teacher=torch.randn(3,4,requires_grad=True)
  compute_collaborative_loss(quantized,teacher,torch.tensor([True,False,True])).backward()
  self.assertIsNone(teacher.grad);self.assertEqual(quantized.grad[1].abs().sum().item(),0.)
 def test_insufficient_supported_pairs_produce_finite_zero(self):
  values=torch.randn(3,4,requires_grad=True)
  loss=compute_collaborative_loss(values,torch.randn(3,4),torch.tensor([True,False,False]));loss.backward()
  self.assertEqual(loss.item(),0.);self.assertTrue(torch.equal(values.grad,torch.zeros_like(values)))
 def test_shuffled_control_preserves_supported_pool_and_unsupported_rows(self):
  teacher=torch.arange(20,dtype=torch.float32).reshape(5,4);supported=torch.tensor([True,True,False,True,False])
  first=build_shuffled_teacher(teacher,supported,seed=42);second=build_shuffled_teacher(teacher,supported,seed=42)
  self.assertTrue(torch.equal(first['teacher_table'],second['teacher_table']))
  self.assertTrue(torch.equal(first['teacher_table'][~supported],teacher[~supported]))
  self.assertEqual(set(first['source_ids'].tolist()),set(first['supported_ids'].tolist()))
  self.assertTrue(torch.equal(first['teacher_table'][first['supported_ids']],teacher[first['source_ids']]))
 def test_auxiliary_branch_has_exactly_six_answer_tokens(self):
  batch={'input_ids':torch.tensor([[0,8,9]]),'attention_mask':torch.tensor([[0,1,1]]),'target_item_ids':['target']}
  rollout=build_target_rollout(batch,{'target':(1,2,3,4,5,6)},'cpu')
  self.assertEqual(rollout['completion_ids'].shape,(1,1,6));self.assertEqual(rollout['completion_mask'].sum().item(),6)
  with self.assertRaises(ValueError):build_target_rollout(dict(batch,labels=torch.ones(1)),{'target':(1,2,3,4,5,6)},'cpu')

class MetricTests(unittest.TestCase):
 def test_all_histories_remain_in_denominator(self):
  rec=[[{'item_id':'a'},{'item_id':'b'}],[{'item_id':'c'},{'item_id':'d'}]]
  m=compute_ranking_metrics(rec,['b','absent'],ks=(1,2))
  self.assertEqual(m['num_examples'],2);self.assertEqual(m['Recall@1'],0.);self.assertEqual(m['Recall@2'],.5)
  self.assertAlmostEqual(m['NDCG@2'],1/math.log2(3)/2)
 def test_duplicate_candidates_are_rejected(self):
  with self.assertRaises(ValueError):compute_ranking_metrics([[{'item_id':'a'},{'item_id':'a'}]],['a'],ks=(2,))

if __name__=='__main__':unittest.main()
