"""Finite masked objectives with fixed reference targets and bounded repulsion."""
import torch
import torch.nn.functional as F
from .model import latent_support


def masked_huber(pred, target, valid):
    valid = valid & torch.isfinite(target)
    p = torch.where(valid, pred.float(), 0)
    t = torch.where(valid, target.float(), 0)
    return F.smooth_l1_loss(p, t, reduction='sum') / valid.sum().clamp_min(1)


def spatial_stats(x, mask):
    x, weight = x.float(), mask.float()
    count = weight.sum((-2, -1), keepdim=True).clamp_min(1)
    mean = (x*weight).sum((-2, -1), keepdim=True)/count
    centered = (x-mean)*weight
    std = ((centered.square().sum((-2, -1), keepdim=True)/count)+1e-8).sqrt()
    return centered, std


def reference_alignment(student, teacher, support, aligned):
    if not aligned:
        return student.sum()*0
    if student.shape[-2:] != teacher.shape[-2:]:
        raise ValueError('Reference alignment requires identical registered latent grids')
    teacher = teacher.detach().expand_as(student)
    a, sa = spatial_stats(student, support)
    b, sb = spatial_stats(teacher, support)
    channels = sb > 2e-4
    weight = support.float()*channels.float()
    mismatch = ((a/sa.clamp_min(1e-3)) - (b/sb.clamp_min(1e-3))).square()*weight
    # A constant student still mismatches a nonconstant teacher; no collapse escape.
    return mismatch.sum() / weight.sum().clamp_min(1)


def separation(earth, cloud, support):
    a, b = earth.float(), cloud.float()
    active = support & (a.norm(dim=1, keepdim=True) > 1e-5) & (b.norm(dim=1, keepdim=True) > 1e-5)
    an, bn = F.normalize(a, dim=1, eps=1e-6), F.normalize(b, dim=1, eps=1e-6)
    cosine = (an*bn).sum(1, keepdim=True).clamp(-1, 1)
    hinge = F.relu(.5-(1-cosine)).square()
    margin = (hinge*active).sum()/active.sum().clamp_min(1)
    # Correlation of unit features is bounded and invariant to latent rescaling.
    flat_a = an.permute(0, 2, 3, 1).reshape(-1, an.shape[1])
    flat_b = bn.permute(0, 2, 3, 1).reshape(-1, bn.shape[1])
    weight = active.reshape(-1, 1).float()
    count = weight.sum().clamp_min(1)
    ma, mb = (flat_a*weight).sum(0)/count, (flat_b*weight).sum(0)/count
    covariance = ((flat_a-ma)*weight).T @ ((flat_b-mb)*weight)/count
    return .95*margin + .05*covariance.square().mean().clamp(0, 1)


def variance_floor(earth, support):
    count = support.float().sum().clamp_min(1)
    mean = (earth.float()*support).sum((0, 2, 3))/count
    var = ((earth.float()-mean[None, :, None, None]).square()*support).sum((0, 2, 3))/count
    penalty = F.relu(.05-torch.sqrt(var+1e-6)).square().mean()
    return penalty * (support.sum() > 1)


def split_objective(output, batch, region_output, region_batch, clear_output, clear,
                    teacher_latent, reference_support, weights):
    valid_latent = latent_support(batch['valid'])
    matching = latent_support(region_batch['valid']) & reference_support
    recon = masked_huber(output['reconstruction'], batch['x'], batch['valid'])
    region_recon = masked_huber(region_output['reconstruction'], region_batch['x'], region_batch['valid'])
    align = reference_alignment(region_output['earth'], teacher_latent, matching, aligned=True)
    cs = reference_support.float()
    clear_cloud = (clear_output['cloud'].float().square()*cs).sum()/(cs.sum()*clear_output['cloud'].shape[1]).clamp_min(1)
    clear_loss = masked_huber(clear_output['background'], clear['x'], clear['valid']) + .1*clear_cloud
    repulsion = separation(output['earth'], output['cloud'], valid_latent)
    variation = variance_floor(output['earth'], valid_latent)
    total = recon + .25*region_recon + weights['reference']*align + weights['clear']*clear_loss + weights['separation']*repulsion + weights['variance']*variation
    return total, {'reconstruction': recon, 'region_reconstruction': region_recon, 'reference': align,
                   'clear': clear_loss, 'clear_cloud_energy': clear_cloud, 'separation': repulsion, 'variance': variation}
