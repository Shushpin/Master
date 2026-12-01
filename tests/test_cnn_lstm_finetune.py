from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

import torch
from torch import nn

from experiments.cnn_lstm.model import MobileNetV3SmallLSTM
from experiments.cnn_lstm.optim import build_optimizer

ROOT=Path(__file__).resolve().parents[1]
BASE=tomllib.loads((ROOT/"experiments/cnn_lstm/config.toml").read_text())
CONFIG=tomllib.loads((ROOT/"experiments/cnn_lstm/config_finetune.toml").read_text())


class PartialFineTuningTests(unittest.TestCase):
    def make_model(self, device):
        cfg=CONFIG["model"]
        return MobileNetV3SmallLSTM(
            num_classes=cfg["num_classes"],
            hidden_size=cfg["hidden_size"],
            lstm_layers=cfg["lstm_layers"],
            dropout=cfg["dropout"],
            pretrained=False,
            freeze_backbone=cfg["freeze_backbone"],
            unfreeze_last_feature_blocks=cfg["unfreeze_last_feature_blocks"],
            freeze_batchnorm_stats=cfg["freeze_batchnorm_stats"],
        ).to(device)

    def test_torchvision_structure_and_only_last_two_feature_modules_unfreeze(self):
        model=self.make_model(torch.device("cpu"))
        self.assertEqual(len(model.backbone),13)
        self.assertEqual(model.trainable_feature_indices,[11,12])
        for index,block in enumerate(model.backbone):
            self.assertEqual(any(p.requires_grad for p in block.parameters()),index in (11,12))
        self.assertEqual(CONFIG["training"]["loss"],"CrossEntropyLoss")

    def test_adamw_groups_have_expected_lr_and_all_trainable_parameters_once(self):
        model=self.make_model(torch.device("cpu"))
        optimizer,metadata=build_optimizer(model,CONFIG["training"])
        self.assertEqual([g["group_name"] for g in optimizer.param_groups],["backbone","lstm_head"])
        self.assertEqual([g["lr"] for g in optimizer.param_groups],[1e-5,1e-3])
        self.assertTrue(all(g["weight_decay"]==1e-4 for g in optimizer.param_groups))
        expected={id(p) for p in model.parameters() if p.requires_grad}
        actual=[id(p) for g in optimizer.param_groups for p in g["params"]]
        self.assertEqual(len(actual),len(set(actual)))
        self.assertEqual(set(actual),expected)
        self.assertEqual(sum(x["trainable_parameter_count"] for x in metadata),
                         sum(p.numel() for p in model.parameters() if p.requires_grad))

    def test_forward_backward_step_bn_stats_and_frozen_parameters(self):
        device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model=self.make_model(device)
        optimizer,_=build_optimizer(model,CONFIG["training"])
        model.train()
        bn=[m for m in model.backbone.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)]
        self.assertTrue(bn)
        self.assertTrue(all(not m.training for m in bn))
        selected=[p for p in model.backbone[11].parameters() if p.requires_grad]
        self.assertTrue(selected)
        before_trainable=selected[0].detach().clone()
        frozen=[p for p in model.backbone.parameters() if not p.requires_grad]
        before_frozen=[p.detach().clone() for p in frozen]
        before_bn=[(m.running_mean.clone(),m.running_var.clone(),m.num_batches_tracked.clone()) for m in bn]
        x=torch.randn(1,1,3,112,112,device=device)
        y=torch.tensor([2],dtype=torch.long,device=device)
        optimizer.zero_grad(set_to_none=True)
        logits=model(x)
        self.assertEqual(tuple(logits.shape),(1,14))
        loss=nn.CrossEntropyLoss()(logits,y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for index in model.trainable_feature_indices:
            grads=[p.grad for p in model.backbone[index].parameters() if p.requires_grad]
            self.assertTrue(any(g is not None and torch.count_nonzero(g).item()>0 for g in grads),f"no gradient in feature block {index}")
        self.assertTrue(all(p.grad is None for p in frozen))
        self.assertTrue(all(torch.equal(m.running_mean,a) and torch.equal(m.running_var,b) and torch.equal(m.num_batches_tracked,c) for m,(a,b,c) in zip(bn,before_bn)))
        optimizer.step()
        self.assertFalse(torch.equal(before_trainable,selected[0].detach()))
        self.assertTrue(all(torch.equal(a,p.detach()) for a,p in zip(before_frozen,frozen)))
        self.assertEqual(str(device),"mps" if torch.backends.mps.is_available() else "cpu")

    def test_legacy_frozen_backbone_configuration_still_freezes_all_features(self):
        cfg=BASE["model"]
        model=MobileNetV3SmallLSTM(
            num_classes=cfg["num_classes"],hidden_size=cfg["hidden_size"],
            lstm_layers=cfg["lstm_layers"],dropout=cfg["dropout"],
            pretrained=False,freeze_backbone=cfg["freeze_backbone"],
        )
        self.assertEqual(model.trainable_feature_indices,[])
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))


if __name__=="__main__":
    unittest.main()
