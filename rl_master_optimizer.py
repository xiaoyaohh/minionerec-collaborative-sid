# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""BF16计算副本、FP32主权重与AdamW动量；不改变前向、奖励或损失。"""
import torch


class FP32MasterAdamW(torch.optim.AdamW):
    """梯度在原BF16模型上计算/裁剪，更新在独立FP32主权重上累计。"""
    def __init__(self,model,**kwargs):
        pairs=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
        if not pairs:raise ValueError('FP32主权重至少需要一个可训练参数')
        if any(p.dtype!=torch.bfloat16 for _,p in pairs):
            raise ValueError('FP32主权重模式要求计算模型保持BF16')
        if kwargs.get('differentiable') or kwargs.get('capturable'):
            raise ValueError('当前主权重桥接不支持differentiable或capturable模式')
        self.parameter_names=tuple(name for name,_ in pairs)
        self.shadow_parameters=tuple(p for _,p in pairs)
        self.master_parameters=tuple(torch.nn.Parameter(p.detach().float().clone()) for _,p in pairs)
        super().__init__(self.master_parameters,**kwargs)

    def zero_grad(self,set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for p in self.shadow_parameters:
            if p.grad is None:continue
            if set_to_none:p.grad=None
            else:
                if p.grad.grad_fn is not None:p.grad.detach_()
                else:p.grad.requires_grad_(False)
                p.grad.zero_()

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:raise ValueError('主权重更新不接受会重新计算梯度的closure')
        for shadow,master in zip(self.shadow_parameters,self.master_parameters):
            if shadow.device!=master.device or shadow.shape!=master.shape:
                raise ValueError('计算参数与主权重的设备或形状不一致')
            if shadow.grad is None:master.grad=None
            else:
                if shadow.grad.is_sparse:raise ValueError('当前主权重桥接只支持稠密梯度')
                master.grad=shadow.grad.detach().float()
        result=super().step()
        self.sync_shadow_from_masters()
        return result

    @torch.no_grad()
    def sync_shadow_from_masters(self):
        for shadow,master in zip(self.shadow_parameters,self.master_parameters):
            shadow.copy_(master)

    @torch.no_grad()
    def assert_consistent(self):
        for name,shadow,master in zip(self.parameter_names,self.shadow_parameters,self.master_parameters):
            if master.dtype!=torch.float32 or not torch.isfinite(master).all():
                raise ValueError('主权重不是有限FP32数值:'+name)
            if not torch.isfinite(shadow).all() or not torch.equal(shadow,master.to(dtype=shadow.dtype)):
                raise ValueError('计算副本与主权重舍入结果不一致:'+name)

    def master_weights_for_save(self):
        self.assert_consistent()
        return {name:p.detach().cpu().contiguous() for name,p in zip(self.parameter_names,self.master_parameters)}

    @torch.no_grad()
    def load_master_weights(self,weights,parameter_names):
        if tuple(parameter_names)!=self.parameter_names or set(weights)!=set(self.parameter_names):
            raise ValueError('主权重的参数名称或顺序不一致')
        # 全部验证通过后才写入，防止半加载状态被误用。
        for name,shadow,master in zip(self.parameter_names,self.shadow_parameters,self.master_parameters):
            value=weights[name]
            if value.dtype!=torch.float32 or value.shape!=master.shape or not torch.isfinite(value).all():
                raise ValueError('主权重类型、形状或数值不合法:'+name)
            if not torch.equal(shadow,value.to(device=shadow.device,dtype=shadow.dtype)):
                raise ValueError('保存的BF16计算模型与FP32主权重不匹配:'+name)
        for name,master in zip(self.parameter_names,self.master_parameters):master.copy_(weights[name])
        self.assert_consistent()

    def load_state_dict(self,state_dict):
        groups=state_dict.get('param_groups',[])
        if len(groups)!=len(self.param_groups):raise ValueError('优化器参数组数量不一致')
        for saved,live in zip(groups,self.param_groups):
            if len(saved['params'])!=len(live['params']):raise ValueError('优化器参数数量不一致')
            for pid,parameter in zip(saved['params'],live['params']):
                values=state_dict.get('state',{}).get(pid,{})
                for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
                    if key in values:
                        value=values[key]
                        if value.dtype!=torch.float32 or value.shape!=parameter.shape or not torch.isfinite(value).all():
                            raise ValueError('FP32 Adam状态类型、形状或数值不合法:'+key)
        return super().load_state_dict(state_dict)


def build_rl_optimizer(model,config):
    kwargs={'lr':config['learning_rate'],'weight_decay':config['weight_decay']}
    policy=config.get('optimizer_precision','native')
    if policy=='native':return torch.optim.AdamW(model.parameters(),**kwargs)
    if policy=='fp32_master':return FP32MasterAdamW(model,**kwargs)
    raise ValueError('未知optimizer_precision:'+str(policy))
