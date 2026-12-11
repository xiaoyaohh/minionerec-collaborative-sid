# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""训练专用的真实下一件商品监督；与采样候选、奖励及评测输入隔离。"""
import torch
from rl_loss import get_completion_logps


def build_target_sid_paths(sid_to_item,tokenizer):
    if not isinstance(sid_to_item,dict) or not sid_to_item:raise ValueError('目标SID目录不能为空')
    if tokenizer.eos_token_id is None:raise ValueError('目标监督需要EOS')
    newline=tokenizer.encode('\n',add_special_tokens=False)
    if len(newline)!=1:raise ValueError('本轮目标监督要求单token换行')
    paths={}
    for sid,item in sid_to_item.items():
        if not isinstance(item,str) or not item or item in paths:raise ValueError('目标商品ID必须唯一且非空')
        ids=tokenizer.encode(sid+'\n',add_special_tokens=False)+[tokenizer.eos_token_id]
        if len(ids)!=6 or ids[-2]!=newline[0]:raise ValueError('真实目标必须为4个SID token、换行和EOS')
        if tokenizer.decode(ids,skip_special_tokens=True).strip()!=sid:raise ValueError('真实目标SID编码不一致')
        paths[item]=tuple(ids)
    return paths


def build_target_rollout(batch,target_paths,device):
    if 'labels' in batch:raise ValueError('真实目标监督单独构造，RL批次不接受labels')
    prompts=batch['input_ids'];mask=batch['attention_mask'];targets=batch['target_item_ids']
    if not isinstance(prompts,torch.Tensor) or prompts.ndim!=2 or prompts.shape!=mask.shape:
        raise ValueError('目标监督的prompt及掩码必须为匹配的二维张量')
    if prompts.dtype not in (torch.int32,torch.int64) or prompts.shape[0]!=len(targets) or not len(targets):
        raise ValueError('目标监督批次数量或token类型不合法')
    if prompts.shape[1]==0 or not torch.all((mask==0)|(mask==1)) or not torch.all(mask[:,-1]==1):
        raise ValueError('目标监督需要非空历史及有效掩码')
    if torch.any(mask[:,:-1]>mask[:,1:]):raise ValueError('目标监督复用RL左侧补齐规则')
    if any(target not in target_paths for target in targets):raise ValueError('真实目标不在当前SID目录中')
    completions=torch.tensor([target_paths[target] for target in targets],dtype=torch.long,device=device)
    if completions.shape!=(len(targets),6):raise ValueError('真实目标路径必须完整包含6个token')
    return {'prompt_ids':prompts.to(device),'prompt_mask':mask.to(device),
        'completion_ids':completions.unsqueeze(1),'completion_mask':torch.ones_like(completions).unsqueeze(1)}


def compute_sft_aux_loss(model,batch,target_paths,device):
    rollout=build_target_rollout(batch,target_paths,device)
    # 只取真实回答六个token的概率；历史和左侧pad均不计入监督损失。
    return -get_completion_logps(model,rollout).mean()
