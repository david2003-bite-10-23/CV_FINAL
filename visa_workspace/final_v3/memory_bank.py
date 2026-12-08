"""Cold-start PID/view moments. The bank is independent of the model and optimizer."""
import torch
from torch.nn import functional as F

VIEW={"Aerial":0,"Ground":1}
MOMENTUM=.8
MIX=.5
SHAPE_MIN_PID=2
SHAPE_HISTORY=.5
MIN_NORM=1e-6
NEG_VARIANCE_LIMIT=1e-5
SCHEMA=2
INIT_MODE="cold_start"
MEMORY_CONFIG=dict(enabled=True,momentum=MOMENTUM,batch_weight=MIX,memory_weight=1-MIX,
                   c_current_weight=1-SHAPE_HISTORY,c_history_weight=SHAPE_HISTORY,
                   c_min_pid_per_direction=SHAPE_MIN_PID,init_mode=INIT_MODE,preextract=False,
                   epoch_reset=False,epoch_refresh=False)
COVERAGE=("memory_active","shape_active","memory_shape_active","combined_shape_active")


def normalized(g):
    f=g.float()
    norms=f.norm(dim=-1)
    ok=f.isfinite().all(-1)&(norms>=1e-12)&norms.isfinite()
    f=torch.where(ok[:,None],f,0.)
    return F.normalize(f,dim=-1,eps=1e-12),ok


def variance(mean,second):
    raw=second-mean.square()
    if not bool(raw.isfinite().all()) or bool((raw < -NEG_VARIANCE_LIMIT).any()):
        raise ValueError("Nonfinite or severely negative memory variance")
    return raw.clamp_min(0),(raw<0).sum(),(-raw.clamp_max(0)).max() if raw.numel() else raw.sum()


class MemoryBank:
    def __init__(self,mapping,fingerprint,run,variant,device,dim=768):
        self.mapping=tuple(mapping)
        if not self.mapping or len(set(self.mapping))!=len(self.mapping) or variant not in "ABC" or len(variant)!=1 or dim<1:
            raise ValueError("Invalid cold-start bank mapping or shape")
        self.fingerprint=fingerprint
        self.run=run
        self.variant=variant
        shape=(len(self.mapping),2)
        self.data=dict(mean=torch.zeros((*shape,dim),dtype=torch.float32,device=device),
                       valid=torch.zeros(shape,dtype=torch.bool,device=device),
                       init_count=torch.zeros(shape,dtype=torch.int64,device=device),
                       updates=torch.zeros(shape,dtype=torch.int64,device=device),
                       last_step=torch.full(shape,-1,dtype=torch.int64,device=device))
        if variant=="C":
            self.data["second"]=torch.zeros_like(self.data["mean"])
            self.data["shape_valid"]=torch.zeros_like(self.data["valid"])
        self.successful_step=0
        self.first_active={k:None for k in COVERAGE}

    def assert_empty(self):
        empty=all(bool((v==(-1 if k=="last_step" else 0)).all()) for k,v in self.data.items())
        if not empty or self.successful_step or any(v is not None for v in self.first_active.values()):
            raise ValueError("New Cold Start Memory Bank must be completely empty")

    def _validate(self,data,step):
        if set(data)!=set(self.data) or type(step) is not int or step<0:
            raise ValueError("Invalid cold-start checkpoint fields/counter")
        for k,v in data.items():
            ref=self.data[k]
            if v.dtype!=ref.dtype or v.shape!=ref.shape or v.requires_grad or not bool(v.isfinite().all()):
                raise ValueError(f"Invalid bank tensor {k}")
        d=data
        valid=d["valid"]
        if (bool((d["updates"]<0).any()) or bool((d["init_count"]<0).any())
            or not torch.equal(d["updates"]>0,valid) or not torch.equal(d["init_count"]>0,valid)
            or bool((d["last_step"][~valid]!=-1).any()) or bool((d["last_step"][valid]<d["updates"][valid]).any())
            or bool((d["last_step"]>step).any()) or bool((d["mean"][~valid]!=0).any())
            or bool((d["mean"][valid].norm(dim=-1)<MIN_NORM).any())):
            raise ValueError("Invalid cold-start slot or counter")
        if self.variant=="C":
            if bool((d["shape_valid"]&~valid).any()) or bool((d["second"][~valid]!=0).any()):
                raise ValueError("Invalid C shape slot")
            variance(d["mean"][valid],d["second"][valid])

    def snapshot(self,pids):
        if bool(((pids<0)|(pids>=len(self.mapping))).any()):
            raise ValueError("Batch PID outside frozen train mapping")
        fields=("mean","valid")
        if self.variant=="C":
            fields+=("second","shape_valid")
        return {k:self.data[k].index_select(0,pids).detach() for k in fields}

    @torch.no_grad()
    def accept(self,proposal,success,next_step,activity=None):
        notes=dict(bank_valid_promotions=0,bank_shape_promotions=0,bank_rejected_slots=0,
                   bank_update_clamp_count=0,bank_update_clamp_max=0.)
        if not success:
            if next_step!=self.successful_step:
                raise ValueError("Skipped optimizer step advanced the bank counter")
            return notes
        if proposal is None or next_step!=self.successful_step+1:
            raise ValueError("Bank update must follow exactly one successful optimizer step")
        labels,mean,second,count,supported=proposal
        if bool(((labels<0)|(labels>=len(self.mapping))).any()) or len(labels)!=len(labels.unique()):
            raise ValueError("Bank proposal contains unknown or duplicate PID indices")
        pids,views=torch.where(supported)
        index=(labels[pids],views)
        existing=self.data["valid"][index]
        current=mean[pids,views]
        proposed=torch.where(existing[:,None],self.data["mean"][index]*MOMENTUM+current*(1-MOMENTUM),current)
        usable=proposed.isfinite().all(-1)&(proposed.norm(dim=-1)>=MIN_NORM)&(count[pids,views]>=1)
        raw=None
        if self.variant=="C":
            q_cur=second[pids,views]
            q=torch.where(existing[:,None],self.data["second"][index]*MOMENTUM+q_cur*(1-MOMENTUM),q_cur)
            raw=q-proposed.square()
            usable&=raw.isfinite().all(-1)&(raw>=-NEG_VARIANCE_LIMIT).all(-1)
        notes["bank_rejected_slots"]=int((~usable).sum())
        slot=(index[0][usable],views[usable])
        fresh=~existing[usable]
        if raw is not None:
            previous_shape=self.data["shape_valid"][slot]
            shape=previous_shape|(count[pids[usable],views[usable]]>=2)
            self.data["second"][slot]=q[usable]
            self.data["shape_valid"][slot]=shape
            clamped=(-raw[usable]).clamp_min(0)
            notes.update(bank_shape_promotions=int((shape&~previous_shape).sum()),
                         bank_update_clamp_count=int((clamped>0).sum()),
                         bank_update_clamp_max=float(clamped.max()) if clamped.numel() else 0.)
        self.data["mean"][slot]=proposed[usable]
        self.data["valid"][slot]=True
        self.data["updates"][slot]+=1
        self.data["last_step"][slot]=next_step
        first=(slot[0][fresh],slot[1][fresh])
        self.data["init_count"][first]=count[pids[usable][fresh],views[usable][fresh]].long()
        notes["bank_valid_promotions"]=int(fresh.sum())
        self.successful_step=next_step
        if activity is not None:
            for name in self.first_active:
                if self.first_active[name] is None and activity.get(name):
                    self.first_active[name]=next_step
        return notes

    def state_dict(self):
        return dict(mapping=list(self.mapping),views=VIEW.copy(),init_mode=INIT_MODE,schema=SCHEMA,
                    metadata_fingerprint=self.fingerprint,run=self.run,variant=self.variant,
                    successful_step=self.successful_step,first_active=self.first_active.copy(),
                    tensors={k:v.detach().clone() for k,v in self.data.items()})

    def restore(self,state,updates):
        if (state.get("init_mode")!=INIT_MODE or state.get("schema")!=SCHEMA or state.get("mapping")!=list(self.mapping)
            or state.get("views")!=VIEW or state.get("metadata_fingerprint")!=self.fingerprint
            or state.get("run")!=self.run or state.get("variant")!=self.variant or state.get("successful_step")!=updates):
            raise ValueError("Bank checkpoint is not the matching cold-start run, schema, mapping or step")
        first=state["first_active"]
        if set(first)!=set(COVERAGE) or any(v is not None and (type(v) is not int or not 1<=v<=updates) for v in first.values()):
            raise ValueError("Invalid bank coverage counters")
        self._validate(state["tensors"],updates)
        for k,v in state["tensors"].items():
            self.data[k].copy_(v)
        self.successful_step=updates
        self.first_active=first.copy()

    @torch.no_grad()
    def diagnostics(self,steps_per_epoch):
        def distribution(values):
            if not values.numel():
                return dict(median=None,p90=None,max=None)
            v=values.float()
            return dict(median=float(v.quantile(.5)),p90=float(v.quantile(.9)),max=float(v.max()))
        d=self.data
        valid=d["valid"]
        age=(self.successful_step-d["last_step"])[valid]
        result=dict(init_mode=INIT_MODE,preextract_forwards=0,successful_step=self.successful_step,
                    bank_bytes=sum(v.numel()*v.element_size() for v in d.values()),initial_valid=0,
                    first_active_successful_step=self.first_active.copy(),valid_by_view=valid.sum(0).tolist(),
                    initialized_images_by_view=d["init_count"].sum(0).tolist(),invalid_slots=int((~valid).sum()),
                    slot_utilization=valid.float().mean(0).tolist(),updated_slots=int((d["updates"]>0).sum()),
                    updates=distribution(d["updates"][valid]),raw_mean_norm=distribution(d["mean"][valid].norm(dim=-1)),
                    age_steps=distribution(age),age_epochs_equivalent=distribution(age/steps_per_epoch))
        if self.variant=="C":
            _,clamps,maximum=variance(d["mean"][valid],d["second"][valid])
            result.update(shape_valid_by_view=d["shape_valid"].sum(0).tolist(),
                          shape_valid_utilization=d["shape_valid"].float().mean(0).tolist(),
                          shape_slots_net_change=int(d["shape_valid"].sum()),variance_clamp_count=int(clamps),
                          variance_clamp_max=float(maximum))
        return result
