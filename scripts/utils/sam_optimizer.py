"""SAM (Sharpness-Aware Minimization) 优化器集成.

在 train_yolo_detection_v1.py 的 _patch_ultralytics 中调用,
patch trainer 的 optimizer step 实现双步 SAM.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from typing import Any


class SAM(torch.optim.Optimizer):
    """SAM optimizer wrapper - forces model into flat loss minima.
    
    Usage: 替换原有 optimizer = AdamW(params) 为 optimizer = SAM(params, torch.optim.AdamW, rho=0.05)
    """
    
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"rho must be non-negative, got {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)
    
    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """Performs the first SAM step - compute epsilon perturbation."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale.to(p)
                if group["adaptive"]:
                    e_w *= p.pow(2)
                p.add_(e_w)
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad()
    
    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """Performs the second SAM step - restore and update."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = self.state[p].get("e_w", 0)
                p.sub_(e_w)
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()
    
    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "SAM requires closure for dual forward-backward"
        closure = torch.enable_grad()(closure)
        # First step
        self.first_step(zero_grad=True)
        with torch.enable_grad():
            closure()
        # Second step
        self.second_step()
    
    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm
    
    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def patch_optimizer_with_sam(trainer, rho=0.05, adaptive=False):
    """将Ultralytics trainer的optimizer替换为SAM包装.
    
    Args:
        trainer: BaseTrainer实例
        rho: SAM的扰动半径(0.01-0.2, 医学影像推荐0.05)
        adaptive: 是否使用adaptive SAM
    """
    if not hasattr(trainer, 'optimizer') or trainer.optimizer is None:
        return
    
    base_opt = trainer.optimizer
    params = base_opt.param_groups
    base_opt_class = type(base_opt)
    base_kwargs = {k: v for k, v in base_opt.defaults.items() 
                   if k not in ('rho', 'adaptive')}
    
    trainer.optimizer = SAM(params, base_opt_class, rho=rho, adaptive=adaptive, **base_kwargs)
    print(f"[SAM] 优化器已替换: rho={rho}, adaptive={adaptive}, base={base_opt_class.__name__}")
    return trainer.optimizer
