"""Cosine continuous-time v prediction and 2nd-order multistep DDIM sampling."""
import math
import torch


def alpha_sigma(tau):
    if not torch.isfinite(tau).all() or (tau<0).any() or (tau>1).any():raise ValueError('Diffusion time must be in [0,1]')
    return torch.cos(tau.float()*math.pi/2),torch.sin(tau.float()*math.pi/2)


def coefficients(tau,x):
    a,s=alpha_sigma(tau)
    if tau.ndim!=1 or tau.shape[0]!=x.shape[0]:raise ValueError('One diffusion time per batch item is required')
    shape=(len(tau),)+(1,)*(x.ndim-1)
    return a.reshape(shape),s.reshape(shape)


def add_noise(z0,noise,tau):
    if z0.shape!=noise.shape:raise ValueError('Noise/latent shape mismatch')
    a,s=coefficients(tau,z0);return a*z0+s*noise


def v_target(z0,noise,tau):
    if z0.shape!=noise.shape:raise ValueError('Noise/latent shape mismatch')
    a,s=coefficients(tau,z0);return a*noise-s*z0


def recover(noisy,v,tau):
    if noisy.shape!=v.shape:raise ValueError('v/latent shape mismatch')
    a,s=coefficients(tau,noisy);return a*noisy-s*v,s*noisy+a*v


@torch.no_grad()
def sample_ddim(denoiser,condition,shape,seed,steps=30,device=None):
    if steps<1 or len(shape)!=5:raise ValueError('Positive steps and [B,T,C,H,W] shape required')
    if device is None:
        try:device=next(denoiser.parameters()).device
        except StopIteration:device=torch.device('cpu')
    generator=torch.Generator(device=device).manual_seed(int(seed))
    x=torch.randn(shape,generator=generator,device=device)
    times=torch.linspace(1,0,steps+1,device=device)
    prev_clean=None
    for i in range(steps):
        t=times[i].expand(shape[0]);v=denoiser(x,t,condition).float()
        clean,noise=recover(x,v,t)
        clean=clean.clamp(-8.,8.)
        if prev_clean is not None and i<steps-1:
            clean_step=(clean+0.2*(clean-prev_clean)).clamp(-8.,8.)
            a_cur,s_cur=coefficients(t,x)
            noise_step=torch.where(s_cur>1e-3,(x-a_cur*clean_step)/s_cur.clamp_min(1e-3),noise)
        else:
            clean_step,noise_step=clean,noise
        prev_clean=clean
        a,s=coefficients(times[i+1].expand(shape[0]),x)
        x=a*clean_step+s*noise_step
        if not torch.isfinite(x).all():raise FloatingPointError('Non-finite DDIM trajectory')
    return x