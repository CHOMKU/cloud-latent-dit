"""Hybrid Residual Spatio-Temporal U-DiT with Causal Anchor and Multi-Scale Attention."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .conditioning import ConditionBatch,encode_condition
from .diffusion import coefficients


def time_features(value,width):
    half=width//2
    freq=torch.exp(-math.log(10000)*torch.arange(half,device=value.device)/max(half-1,1))
    phase=value.float().unsqueeze(-1)*freq
    return torch.cat([phase.sin(),phase.cos()],-1)


def position_2d(h,w,width,device):
    y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    return torch.cat([time_features(y,width//2),time_features(x,width//2)],-1).reshape(1,h*w,width)


class SpatioTemporalResBlock(nn.Module):
    """Full-resolution (32x32) depthwise-separable spatial + temporal residual block with AdaLN."""
    def __init__(self,channels,cond_dim):
        super().__init__()
        groups=max(1,min(8,channels//8))
        self.norm1=nn.GroupNorm(groups,channels)
        self.dw_spatial=nn.Conv2d(channels,channels,3,padding=1,groups=channels)
        self.pw1=nn.Conv2d(channels,channels,1)
        self.norm2=nn.GroupNorm(groups,channels)
        self.dw_temporal=nn.Conv1d(channels,channels,3,padding=1,groups=channels)
        self.pw2=nn.Conv2d(channels,channels,1)
        self.modulation=nn.Sequential(nn.SiLU(),nn.Linear(cond_dim,channels*3))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self,x,cond):
        # x: [B, T, C, H, W], cond: [B, T, D]
        b,t,c,h,w=x.shape
        shift,scale,gate=self.modulation(cond).chunk(3,-1)
        u=x.reshape(b*t,c,h,w)
        u=self.norm1(u)*(1+scale.reshape(b*t,c,1,1))+shift.reshape(b*t,c,1,1)
        u=F.silu(u)
        u=self.pw1(F.silu(self.dw_spatial(u)))
        u_t=self.norm2(u).reshape(b,t,c,h*w).permute(0,3,2,1).reshape(b*h*w,c,t)
        u_t=self.dw_temporal(F.silu(u_t)).reshape(b,h*w,c,t).permute(0,3,2,1).reshape(b*t,c,h,w)
        u=self.pw2(F.silu(u+u_t)).reshape(b,t,c,h,w)
        return x+(1+torch.tanh(gate[:,:,:,None,None]))*0.5*u


class CausalAnchorNet(nn.Module):
    """Builds a strictly causal physical + learned latent anchor z_anchor at 32x32 resolution."""
    def __init__(self,in_channels,hidden_channels,cond_dim):
        super().__init__()
        self.in_proj=nn.Conv2d(in_channels,hidden_channels,3,padding=1)
        self.block1=SpatioTemporalResBlock(hidden_channels,cond_dim)
        self.block2=SpatioTemporalResBlock(hidden_channels,cond_dim)
        self.out_proj=nn.Conv2d(hidden_channels,10,3,padding=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self,features,z_phys,flow,adv_mask,z_last,last_mask,cond):
        b,t,_,h,w=features.shape
        u=self.in_proj(features.flatten(0,1)).reshape(b,t,-1,h,w)
        u=self.block1(u,cond)
        u=self.block2(u,cond)
        raw=self.out_proj(F.silu(u.flatten(0,1))).reshape(b,t,10,h,w)
        delta_z=torch.tanh(raw[:,:,:8])*1.5
        g_flow=torch.tanh(raw[:,:,8:9])*0.35
        g_last=torch.tanh(raw[:,:,9:10])*0.35
        anchor=z_phys+delta_z+g_flow*(flow-z_phys)*adv_mask+g_last*(z_last-z_phys)*last_mask
        return anchor


class Block(nn.Module):
    def __init__(self,width,heads,window,shift,leads=20):
        super().__init__();self.window=window;self.shift=shift;self.heads=heads;self.leads=leads
        self.norms=nn.ModuleList([nn.LayerNorm(width) for _ in range(4)])
        self.spatial=nn.MultiheadAttention(width,heads,batch_first=True)
        self.local_conv=nn.Sequential(
            nn.Conv2d(width,width,3,padding=1,groups=width),
            nn.GELU(approximate='tanh'),
            nn.Conv2d(width,width,1)
        )
        self.temporal=nn.MultiheadAttention(width,heads,batch_first=True)
        self.temporal_conv=nn.Conv1d(width,width,3,padding=1,groups=width)
        self.temporal_bias=nn.Parameter(torch.zeros(heads,leads,leads))
        self.cross=nn.MultiheadAttention(width,heads,batch_first=True)
        self.mlp=nn.Sequential(nn.Linear(width,width*4),nn.GELU(approximate='tanh'),nn.Linear(width*4,width))
        self.modulation=nn.Sequential(nn.SiLU(),nn.Linear(width,width*12))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def spatial_attention(self,x,h,w):
        b,t,n,d=x.shape;ws=min(self.window,h,w);shift=ws//2 if self.shift and min(h,w)>ws else 0
        a=x.reshape(b*t,h,w,d);ph=(ws-h%ws)%ws;pw=(ws-w%ws)%ws
        a=F.pad(a,(0,0,0,pw,0,ph));hp,wp=h+ph,w+pw
        if shift:a=torch.roll(a,(-shift,-shift),(1,2))
        def windows(v):return v.reshape(-1,hp//ws,ws,wp//ws,ws,d).permute(0,1,3,2,4,5).reshape(-1,ws*ws,d)
        q=windows(a);mask=None
        if shift:
            labels=torch.zeros((hp,wp),device=x.device);k=0
            for ys in (slice(0,-ws),slice(-ws,-shift),slice(-shift,None)):
                for xs in (slice(0,-ws),slice(-ws,-shift),slice(-shift,None)):
                    labels[ys,xs]=k;k+=1
            labels=labels.reshape(hp//ws,ws,wp//ws,ws).permute(0,2,1,3).reshape(-1,ws*ws)
            mask=(labels[:,None,:]!=labels[:,:,None]).repeat(b*t,1,1).repeat_interleave(self.heads,0)
        result=self.spatial(q,q,q,attn_mask=mask,need_weights=False)[0]
        a=result.reshape(b*t,hp//ws,wp//ws,ws,ws,d).permute(0,1,3,2,4,5).reshape(b*t,hp,wp,d)
        if shift:a=torch.roll(a,(shift,shift),(1,2))
        win_out=a[:,:h,:w].reshape(b,t,n,d)
        conv_in=x.reshape(b*t,h,w,d).permute(0,3,1,2)
        conv_out=self.local_conv(conv_in).permute(0,2,3,1).reshape(b,t,n,d)
        return win_out+0.25*conv_out

    def forward(self,x,cond,context,context_invalid,h,w):
        # x: [B, T, N, D], cond: [B, T, D]
        b,t,n,d=x.shape
        mods=self.modulation(cond).unsqueeze(2).chunk(12,-1)
        shift_s,scale_s,gate_s,shift_t,scale_t,gate_t,shift_c,scale_c,gate_c,shift_m,scale_m,gate_m=mods

        # 1. Windowed + Local Conv Spatial Mixing
        adj_s=self.norms[0](x)*(1+scale_s)+shift_s
        x=x+(0.5+0.5*torch.tanh(gate_s))*self.spatial_attention(adj_s,h,w)

        # 2. Lead-Biased Temporal Attention + 1D Temporal Conv
        adj_t=(self.norms[1](x)*(1+scale_t)+shift_t).permute(0,2,1,3).reshape(b*n,t,d)
        t_mask=None
        if t==self.leads:
            t_mask=self.temporal_bias.to(adj_t.dtype).unsqueeze(0).expand(b*n,-1,-1,-1).reshape(b*n*self.heads,t,t)
        temp_attn=self.temporal(adj_t,adj_t,adj_t,attn_mask=t_mask,need_weights=False)[0]
        temp_conv=self.temporal_conv(adj_t.transpose(1,2)).transpose(1,2)
        temp_out=(temp_attn+0.25*temp_conv).reshape(b,n,t,d).permute(0,2,1,3)
        x=x+(0.5+0.5*torch.tanh(gate_t))*temp_out

        # 3. Multi-Scale Past & Context Cross-Attention
        adj_c=(self.norms[2](x)*(1+scale_c)+shift_c).reshape(b,t*n,d)
        cross_out=self.cross(adj_c,context,context,key_padding_mask=context_invalid,need_weights=False)[0].reshape(b,t,n,d)
        x=x+(0.5+0.5*torch.tanh(gate_c))*cross_out

        # 4. Modulated FFN
        adj_m=self.norms[3](x)*(1+scale_m)+shift_m
        return x+(0.5+0.5*torch.tanh(gate_m))*self.mlp(adj_m)


class CloudDiT(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config;d=config.width;p=config.patch_size
        if d%4:raise ValueError('Transformer width must be divisible by four')
        stem_ch=d//2
        # 32x32 Causal Prior Anchor Network (63 input channels)
        self.anchor_net=CausalAnchorNet(63,stem_ch,d)

        # 32x32 Full-Resolution Conditioning & Noisy Residual Encoder Stem (79 input channels)
        self.stem_in=nn.Conv2d(79,stem_ch,3,padding=1)
        self.stem_block1=SpatioTemporalResBlock(stem_ch,d)
        self.stem_block2=SpatioTemporalResBlock(stem_ch,d)
        self.patch=nn.Conv2d(stem_ch,d,kernel_size=p,stride=p)
        self.patch_overlap=nn.Conv2d(stem_ch,d,kernel_size=p+1,stride=p,padding=1)

        # Token Embeddings for Multi-Scale Context
        self.local_embed=nn.Linear(8,d)
        self.regional_embed=nn.Linear(3,d)
        self.target_hist_embed=nn.Linear(8,d)
        self.meso_embed=nn.Linear(8,d)
        self.sensor=nn.Embedding(2,d)
        self.context_type=nn.Embedding(4,d)
        self.time_embed=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
        self.age_embed=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
        self.lead_embed=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
        self.cond_fuse=nn.Sequential(nn.SiLU(),nn.Linear(d,d))
        self.null_context=nn.Parameter(torch.zeros(1,1,d))

        # Transformer Backbone + U-ViT Skip Bridges
        self.blocks=nn.ModuleList([Block(d,config.heads,config.attention_window,i%2==1,config.leads) for i in range(config.depth)])
        self.skip_count=config.depth//2
        self.skip_projs=nn.ModuleList([nn.Linear(d*2,d) for _ in range(self.skip_count)])
        for proj in self.skip_projs:
            nn.init.eye_(proj.weight[:,:d])
            nn.init.zeros_(proj.weight[:,d:])
            nn.init.zeros_(proj.bias)

        # Unpatch + Full-Resolution 32x32 Refinement Decoder Head
        self.unpatch_norm=nn.LayerNorm(d)
        self.unpatch_mod=nn.Sequential(nn.SiLU(),nn.Linear(d,d*2))
        nn.init.zeros_(self.unpatch_mod[-1].weight)
        nn.init.zeros_(self.unpatch_mod[-1].bias)
        self.unpatch_proj=nn.Linear(d,stem_ch*p*p)
        self.refine_fuse=nn.Conv2d(stem_ch*2+16,stem_ch,3,padding=1)
        self.refine_block1=SpatioTemporalResBlock(stem_ch,d)
        self.refine_block2=SpatioTemporalResBlock(stem_ch,d)
        self.out_head=nn.Sequential(
            nn.GroupNorm(max(1,min(8,stem_ch//8)),stem_ch),
            nn.SiLU(),
            nn.Conv2d(stem_ch,8,3,padding=1)
        )
        self.activation_checkpointing=True
        self.forecast_token_count=config.leads*(config.target_pixels//4//p)**2

    def _extract_history_states(self,c,lh,lw,dtype):
        b,h_len=c.local.shape[:2];device=c.local.device
        if c.target_history is not None and c.target_history.shape[-2:]==(lh,lw):
            th=c.target_history.to(dtype)
            thm=c.target_history_mask.bool()&c.present[:,:,None,None,None]
        else:
            th=F.interpolate(c.local.to(dtype).flatten(0,1),size=(lh,lw),mode='bilinear',align_corners=False).reshape(b,h_len,8,lh,lw)
            thm=F.interpolate(c.local_mask.float().flatten(0,1),size=(lh,lw),mode='nearest').reshape(b,h_len,1,lh,lw).bool()&c.present[:,:,None,None,None]
        z_last=torch.zeros((b,8,lh,lw),device=device,dtype=dtype)
        z_prev=torch.zeros((b,8,lh,lw),device=device,dtype=dtype)
        last_valid=torch.zeros((b,1,lh,lw),device=device,dtype=torch.bool)
        prev_valid=torch.zeros((b,1,lh,lw),device=device,dtype=torch.bool)
        last_age=torch.full((b,1,lh,lw),60.,device=device,dtype=dtype)
        prev_age=torch.full((b,1,lh,lw),90.,device=device,dtype=dtype)
        for i in range(h_len):
            m_i=thm[:,i]
            z_i=torch.where(m_i,th[:,i],torch.zeros_like(th[:,i]))
            age_i=c.ages[:,i].to(dtype).view(b,1,1,1).expand(b,1,lh,lw)
            promote=m_i&last_valid
            z_prev=torch.where(promote,z_last,z_prev)
            prev_age=torch.where(promote,last_age,prev_age)
            prev_valid=prev_valid|promote
            z_last=torch.where(m_i,z_i,z_last)
            last_age=torch.where(m_i,age_i,last_age)
            last_valid=last_valid|m_i
        dt_age=(prev_age-last_age).clamp_min(15.)/30.
        both_valid=last_valid&prev_valid
        z_trend=torch.where(both_valid,((z_last-z_prev)/dt_age).clamp(-3.,3.),torch.zeros_like(z_last))
        return th,thm,z_last,last_valid,z_trend

    def _prepare_conditioning_fields(self,c,lh,lw,dtype):
        b,t=c.leads.shape
        flow=torch.where(c.advection_mask,c.advection.to(dtype),torch.zeros_like(c.advection,dtype=dtype))
        adv_mask=c.advection_mask.to(dtype)
        if c.advection_confidence is not None and c.advection_confidence.shape[-2:]==(lh,lw):
            adv_conf=torch.where(c.advection_mask,c.advection_confidence.to(dtype),torch.zeros_like(adv_mask))
        else:
            adv_conf=adv_mask
        th,thm,z_last,last_valid,z_trend=self._extract_history_states(c,lh,lw,dtype)
        sin_s0=c.geo[:,7:8].to(dtype).unsqueeze(1)
        cos_s0=c.geo[:,8:9].to(dtype).unsqueeze(1)
        delta=(c.leads.to(dtype)*(2.*math.pi/1440.)).view(b,t,1,1,1)
        cos_d,sin_d=torch.cos(delta),torch.sin(delta)
        sin_st=sin_s0*cos_d+cos_s0*sin_d
        cos_st=cos_s0*cos_d-sin_s0*sin_d
        solar_t=torch.cat([sin_st,cos_st,sin_st-sin_s0,cos_st-cos_s0],dim=2)
        return flow,adv_mask,adv_conf,th,thm,z_last,last_valid,z_trend,solar_t

    def compute_anchor(self,c,flow,adv_mask,adv_conf,z_last,last_valid,z_trend,solar_t,lead_cond):
        b,t=c.leads.shape;dtype=flow.dtype
        lead_frac=(c.leads.to(dtype)/300.).clamp(0.,1.5).view(b,t,1,1,1)
        w_flow=adv_mask*adv_conf*torch.exp(-0.35*lead_frac)
        last_m=last_valid.unsqueeze(1).to(dtype).expand(b,t,1,*z_last.shape[-2:])
        w_last=(1.-w_flow)*last_m*torch.exp(-0.15*lead_frac)
        z_last_exp=z_last.unsqueeze(1).expand_as(flow)
        z_trend_exp=z_trend.unsqueeze(1).expand_as(flow)
        trend_weight=torch.tanh(lead_frac*1.2)*(1.-0.6*w_flow)*last_m
        z_phys=w_flow*flow+w_last*z_last_exp+0.15*trend_weight*z_trend_exp
        geo_exp=c.geo.to(dtype).unsqueeze(1).expand(b,t,-1,*z_last.shape[-2:])
        anchor_features=torch.cat([
            z_phys,flow,adv_mask,adv_conf,z_last_exp,last_m,z_trend_exp,c.motion.to(dtype),solar_t,geo_exp
        ],dim=2)
        return self.anchor_net(anchor_features,z_phys,flow,adv_mask,z_last_exp,last_m,lead_cond)

    def context_tokens(self,c,th,thm):
        b,h,_,r,s=c.local.shape;d=self.config.width;device=c.local.device
        pos_4=position_2d(r,s,d,device)
        age=self.age_embed(time_features(c.ages,d))+self.sensor(c.history_sensors)
        tokens=[];invalid=[]
        for typ,(values,mask,embed) in enumerate([(c.local,c.local_mask,self.local_embed),(c.regional,c.regional_mask,self.regional_embed)]):
            good=mask.squeeze(2)&c.present[:,:,None,None]
            clean=torch.where(good[:,:,None],values,torch.zeros_like(values))
            tok=embed(clean.permute(0,1,3,4,2).reshape(b,h,r*s,-1))
            tok=tok+pos_4[:,None]+age[:,:,None]+self.context_type.weight[typ]
            tokens.append(tok.reshape(b,h*r*s,d));invalid.append(~good.reshape(b,h*r*s))

        # High-resolution 8x8 pooled target-window history tokens on recent 4 frames
        recent_k=min(4,h)
        th_rec=th[:,-recent_k:].flatten(0,1)
        thm_rec=thm[:,-recent_k:].flatten(0,1).float()
        w_rec=F.adaptive_avg_pool2d(thm_rec,8)
        z_rec=F.adaptive_avg_pool2d(th_rec*thm_rec,8)/w_rec.clamp_min(1e-6)
        good_rec=(w_rec.reshape(b,recent_k,8,8)>.5)&c.present[:,-recent_k:,None,None]
        z_rec=torch.where(good_rec[:,:,None],z_rec.reshape(b,recent_k,8,8,8),torch.zeros(b,recent_k,8,8,8,device=device,dtype=th.dtype))
        pos_8=position_2d(8,8,d,device)
        tok_rec=self.target_hist_embed(z_rec.permute(0,1,3,4,2).reshape(b,recent_k,64,8))
        tok_rec=tok_rec+pos_8[:,None]+age[:,-recent_k:,None]+self.context_type.weight[2]
        tokens.append(tok_rec.reshape(b,recent_k*64,d));invalid.append(~good_rec.reshape(b,recent_k*64))

        # Mesoscale 8x8 surrounding context tokens on recent 2 frames
        if c.meso is not None and c.meso_mask is not None and c.meso.shape[-2:]==(8,8):
            meso_k=min(2,h)
            good_m=c.meso_mask[:,-meso_k:].squeeze(2)&c.present[:,-meso_k:,None,None]
            clean_m=torch.where(good_m[:,:,None],c.meso[:,-meso_k:].to(th.dtype),torch.zeros_like(c.meso[:,-meso_k:],dtype=th.dtype))
            tok_m=self.meso_embed(clean_m.permute(0,1,3,4,2).reshape(b,meso_k,64,8))
            tok_m=tok_m+pos_8[:,None]+age[:,-meso_k:,None]+self.context_type.weight[3]
            tokens.append(tok_m.reshape(b,meso_k*64,d));invalid.append(~good_m.reshape(b,meso_k*64))

        tokens.append(self.null_context.expand(b,-1,-1));invalid.append(torch.zeros(b,1,device=device,dtype=torch.bool))
        return torch.cat(tokens,1),torch.cat(invalid,1)

    def forward(self,noisy,tau,condition,return_anchor=False):
        if noisy.ndim!=5 or noisy.shape[1:3]!=(self.config.leads,8):raise ValueError('Expected [B,20,8,H,W] future latent')
        c=condition;b,t,_,lh,lw=noisy.shape;d=self.config.width;p=self.config.patch_size
        if lh%p or lw%p:raise ValueError('Latent dimensions must divide patch size')
        h,w=lh//p,lw//p;dtype=noisy.dtype

        # Build joint (tau, lead, sensor) embeddings
        time_emb=self.time_embed(time_features(tau*1000,d))
        lead_only_cond=self.lead_embed(time_features(c.leads,d))+self.sensor(c.target_sensors)
        joint_cond=self.cond_fuse(time_emb[:,None]+lead_only_cond)

        # Prepare spatial conditioning and causal prior anchor
        flow,adv_mask,adv_conf,th,thm,z_last,last_valid,z_trend,solar_t=self._prepare_conditioning_fields(c,lh,lw,dtype)
        z_anchor=self.compute_anchor(c,flow,adv_mask,adv_conf,z_last,last_valid,z_trend,solar_t,lead_only_cond)

        # Exact residual transformation: noisy_res = z_tau - alpha_tau * z_anchor
        a_t,s_t=coefficients(tau,noisy)
        noisy_res=noisy-a_t.to(dtype)*z_anchor

        # Full-resolution 32x32 encoder stem
        z_last_exp=z_last.unsqueeze(1).expand_as(noisy)
        last_m=last_valid.unsqueeze(1).to(dtype).expand(b,t,1,lh,lw)
        z_trend_exp=z_trend.unsqueeze(1).expand_as(noisy)
        geo_exp=c.geo.to(dtype).unsqueeze(1).expand(b,t,-1,lh,lw)
        stem_inputs=torch.cat([
            noisy_res,noisy,z_anchor,flow,adv_mask,adv_conf,z_last_exp,last_m,z_trend_exp,c.motion.to(dtype),solar_t,geo_exp
        ],dim=2)
        stem_feat=self.stem_in(stem_inputs.flatten(0,1)).reshape(b,t,d//2,lh,lw)
        stem_feat=self.stem_block1(stem_feat,joint_cond)
        stem_feat=self.stem_block2(stem_feat,joint_cond)

        # Patchify to 16x16 tokens
        flat_stem=stem_feat.flatten(0,1)
        x=(self.patch(flat_stem)+0.5*self.patch_overlap(flat_stem)).reshape(b,t,d,h,w)
        x=x.flatten(3).transpose(2,3)+position_2d(h,w,d,x.device)[:,None]+joint_cond[:,:,None]

        # Context tokens and U-ViT transformer blocks
        context,invalid=self.context_tokens(c,th,thm)
        skips=[]
        depth=len(self.blocks)
        for idx,block in enumerate(self.blocks):
            if idx>=depth-self.skip_count:
                skip_x=skips.pop()
                x=self.skip_projs[idx-(depth-self.skip_count)](torch.cat([x,skip_x],dim=-1))
            if self.training and self.activation_checkpointing:
                x=checkpoint(block,x,joint_cond,context,invalid,h,w,use_reentrant=False)
            else:
                x=block(x,joint_cond,context,invalid,h,w)
            if idx<self.skip_count:
                skips.append(x)

        # Modulated unpatch back to 32x32 + full-resolution skip refinement
        u_shift,u_scale=self.unpatch_mod(joint_cond).unsqueeze(2).chunk(2,-1)
        x_unpatch=self.unpatch_proj(self.unpatch_norm(x)*(1+u_scale)+u_shift)
        x_unpatch=x_unpatch.reshape(b,t,h,w,d//2,p,p).permute(0,1,4,2,5,3,6).reshape(b,t,d//2,lh,lw)

        dec_in=torch.cat([x_unpatch,stem_feat,noisy_res,z_anchor],dim=2)
        dec_feat=self.refine_fuse(dec_in.flatten(0,1)).reshape(b,t,d//2,lh,lw)
        dec_feat=self.refine_block1(dec_feat,joint_cond)
        dec_feat=self.refine_block2(dec_feat,joint_cond)
        v_res=self.out_head(dec_feat.flatten(0,1)).reshape(b,t,8,lh,lw)

        # Convert residual velocity back to canonical velocity: v = v_res - sigma_tau * z_anchor
        v_pred=v_res-s_t.to(v_res.dtype)*z_anchor.to(v_res.dtype)
        if return_anchor:
            return v_pred,z_anchor
        return v_pred