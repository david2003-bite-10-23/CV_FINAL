"""Retain the v3 supervision and reuse the native PV8 local forward."""
import torch
from torch.nn.functional import normalize
from torch.utils.checkpoint import checkpoint

from ..settings import Blocked
from ..final_v3.afm import mask_stage
from ..final_v3.model import Proposed


def post_bn_concat(global_head, local_head, f, l):
    if global_head.training or local_head.training:
        raise Blocked("1536D retrieval requires both trained heads in eval mode")
    if f.shape != l.shape or f.ndim != 2 or f.shape[1] != 768:
        raise Blocked("Expected two corresponding 768D feature branches")
    with torch.autocast(device_type=f.device.type, enabled=False):
        global_neck = global_head(f.float()[:, :, None, None])
        local_neck = local_head(l.float()[:, :, None, None])
        if global_neck.shape != f.shape or local_neck.shape != l.shape:
            raise Blocked("BNNeck changed a branch's feature dimension")
        return normalize(torch.cat((global_neck.float(), local_neck.float()), dim=1), dim=1, eps=1e-12)


class Proposed1536(Proposed):
    def __init__(self, donor, spec):
        super().__init__(donor, spec)
        self.backbone = donor.backbone
        self.local_head = donor.local_heads
        b = self.backbone
        actual = (tuple(map(len,(b.share_experts,b.sky_experts,b.ground_experts))), b.top_k, b.gtop_k,
                  b.prompt_len, b.prompt_trans_depth, b.expert_kv, b.router_input, b.graph_per_query,
                  b.separate_view_gcn, b.local_branch, b.moe_balance_lambda)
        expected = ((8,8,8),2,64,spec["prompt_length"],2,"global","view",False,False,"visa",.0001)
        if actual != expected or b.workspace_e6 or hasattr(b,"dmgf"):
            raise Blocked("The donor differs from the dataset-native PV8 Local configuration")
        # These native inventory entries are unused with shared GCN and token guidance.
        b.image_pe.requires_grad_(False)
        b.view_gcn.requires_grad_(False)

    def encode_local(self, batch):
        domain = torch.tensor([{"Aerial":0,"Ground":1}[v] for v in batch["viewids"]], device=self.device)
        base = self.backbone.base
        image = self.preprocess_image(batch)
        patches = base.patch_embed(image)
        cls = base.cls_token.expand(len(patches),-1,-1)
        view = torch.where(domain[:,None,None]==0,base.view_token_sky,base.view_token_ground)
        x = torch.cat((cls,view,patches),dim=1) + base.pos_embed
        if base.cam_num > 0:
            x = x + base.sie_xishu*base.sie_embed[batch["camids"].to(self.device)]
        x = base.pos_drop(x)
        self.ac_trace, self.forward_trace = [], []
        use_ac = self.backbone.activation_checkpointing and self.training and torch.is_grad_enabled()
        for index,layer in enumerate([*base.blocks[:-1],self.backbone.b1],1):
            if index == 12:
                pre_b1_patches = x[:,2:]

            def run(tokens, module=layer, number=index):
                self.ac_trace.append(number)
                return module(tokens)

            x = checkpoint(run,x,use_reentrant=False,preserve_rng_state=True) if use_ac else run(x)
            g,v = x[:,0],x[:,1]
            h = mask_stage(g,v,self.afm)
            x = torch.cat((h[:,None],x[:,1:]),dim=1)
            self.forward_trace.append(dict(block=index,afm=True,g=list(g.shape),v=list(v.shape),
                patch=list(x[:,2:].shape),checkpoint=use_ac,encoder_training=layer.training,fixed_subtraction=False))
        f = self.mapper(h,domain==0)
        out,balance = self.backbone.forward_visa_local(h[:,None],v[:,None],pre_b1_patches,x[:,2:],domain,image.dtype)
        return h,f,out[:,0],v,domain,balance

    def features(self, batch):
        h,f,l,v,domain,balance = self.encode_local(batch)
        self._local = l,balance
        return h,f,v,domain

    def forward(self, batch):
        if not self.training:
            _,f,l,_,_,_ = self.encode_local(batch)
            return post_bn_concat(self.f_head,self.local_head,f,l)
        try:
            loss = super().forward(batch)
            local,balance = self._local
        finally:
            self._local = None
        pid = batch["targets"].to(self.device)
        local_id,local_triplet = self.reid(self.local_head,local,pid)
        loss.update(Local_ID=local_id,Local_Triplet=local_triplet,
                    Router_Balance=self.backbone.moe_balance_lambda*balance)
        return loss
