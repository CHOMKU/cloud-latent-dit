"""Local conditional VAE. Dynamic latent receptive field: 21 x 21 pixels."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .contracts import Normalization


def latent_valid_mask(valid):
    # Mirror every spatial encoder convolution. Structural padding is allowed;
    # actual missing pixels invalidate all overlapping receptive fields.
    bad=(~valid.bool().all(dim=-3,keepdim=True)).float()
    for stride in (1,2,1,2,1):bad=F.max_pool2d(bad,3,stride,padding=1)
    return bad==0


@dataclass
class Posterior:
    mean:torch.Tensor
    logvar:torch.Tensor
    valid:torch.Tensor
    def sample(self):return self.mean+torch.exp(.5*self.logvar)*torch.randn_like(self.mean)


class CloudVAE(nn.Module):
    def __init__(self,config,stats=None):
        super().__init__();self.config=config;stats=stats or Normalization()
        self.register_buffer('channel_mean',torch.tensor(stats.mean).view(1,3,1,1))
        self.register_buffer('channel_scale',torch.tensor(stats.scale).view(1,3,1,1))
        self.surface_prior=nn.Sequential(nn.Conv2d(16,32,1),nn.SiLU(),nn.Conv2d(32,2,1))
        self.encoder=nn.Sequential(nn.Conv2d(7,32,3,padding=1),nn.SiLU(),
            nn.Conv2d(32,64,3,2,1),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),nn.SiLU(),
            nn.Conv2d(64,96,3,2,1),nn.SiLU(),nn.Conv2d(96,96,3,padding=1),nn.SiLU(),nn.Conv2d(96,16,1))
        self.decoder=nn.Sequential(nn.Conv2d(8,96,3,padding=1),nn.SiLU(),
            nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),nn.Conv2d(96,64,3,padding=1),nn.SiLU(),
            nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),nn.Conv2d(64,32,3,padding=1),nn.SiLU())
        self.sensor_embedding=nn.Embedding(2,4)
        self.output=nn.Sequential(nn.Conv2d(32+16+1+4,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,3,1))
        self.contrastive_head=nn.Sequential(nn.Linear(8,64),nn.SiLU(),nn.Linear(64,64))

    def prior_kelvin(self,geo):
        return self.channel_mean[:,:2]+self.surface_prior(geo)*self.channel_scale[:,:2]

    def baseline(self,background,confidence,geo):
        if not self.config.use_background:
            return self.channel_mean.expand(background.shape[0],-1,*background.shape[-2:])
        prior=self.prior_kelvin(geo)
        # Stop gradients through the prior in the reconstruction path: it is
        # fitted only to confident past surface references by prior_loss.
        tir=confidence*background[:,:2]+(1-confidence)*prior.detach()
        wv=self.channel_mean[:,2:].expand(background.shape[0],1,*background.shape[-2:])
        return torch.cat([tir,wv],1)

    def encode(self,kelvin,valid,background,background_confidence,geo):
        base=self.baseline(background,background_confidence,geo)
        x=(torch.where(valid,kelvin,base)-base)/self.channel_scale
        encoded=self.encoder(torch.cat([x,valid.to(x.dtype),background_confidence],1))
        mean,logvar=encoded.chunk(2,1)
        return Posterior(mean,logvar.clamp(-12,8),latent_valid_mask(valid))

    def decode(self,z,background,background_confidence,geo,sensor_ids):
        features=self.decoder(z);h,w=features.shape[-2:]
        if background.shape[-2:]!=(h,w):raise ValueError('VAE background grid does not match decoded latent')
        sensor=self.sensor_embedding(sensor_ids).unsqueeze(-1).unsqueeze(-1).expand(-1,-1,h,w)
        residual=self.output(torch.cat([features,geo,background_confidence,sensor],1))
        return self.baseline(background,background_confidence,geo)+self.channel_scale*residual

    def prior_loss(self,background,confidence,geo):
        diff=((self.prior_kelvin(geo)-background[:,:2])/self.channel_scale[:,:2]).square()
        return (diff*confidence).sum()/(2*confidence.sum()).clamp_min(1)

    def project(self,z):return F.normalize(self.contrastive_head(z),dim=-1)
