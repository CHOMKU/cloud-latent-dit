"""Same-sensor optical flow; rates are pixels per actual elapsed minute."""
from dataclasses import dataclass
import cv2
import numpy as np
from .contracts import utc


@dataclass
class MotionFields:
    rate: np.ndarray  # [TIR/WV, x/y, H, W], located on the NEW frame
    confidence: np.ndarray
    divergence: np.ndarray
    shear: np.ndarray


def remap(a,x,y):
    return cv2.remap(a.astype(np.float32),x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)


def motion_pair(old,new,minutes):
    if old.metadata['sensor']!=new.metadata['sensor']:raise ValueError('Optical flow requires the same sensor')
    if minutes<=0 or old.kelvin.shape!=new.kelvin.shape:raise ValueError('Invalid flow pair/time')
    h,w=new.kelvin.shape[-2:];yy,xx=np.mgrid[:h,:w].astype(np.float32)
    rates=[];conf=[];div=[];shear=[]
    for channel in (0,2):
        a=np.where(old.valid[channel],old.kelvin[channel],270)
        b=np.where(new.valid[channel],new.kelvin[channel],270)
        a=np.clip((a-170)*255/150,0,255).astype(np.float32)
        b=np.clip((b-170)*255/150,0,255).astype(np.float32)
        forward=cv2.calcOpticalFlowFarneback(a,b,None,.5,4,21,5,7,1.5,0)
        backward=cv2.calcOpticalFlowFarneback(b,a,None,.5,4,21,5,7,1.5,0)
        x,y=xx+backward[...,0],yy+backward[...,1]
        cycle=backward+np.stack([remap(forward[...,i],x,y) for i in range(2)],-1)
        support=remap(old.valid[channel].astype(np.float32),x,y)>.999
        support &= new.valid[channel] & (x>=1)&(x<w-2)&(y>=1)&(y<h-2)
        support=cv2.erode(support.astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
        confidence=np.exp(-np.linalg.norm(cycle,axis=-1)/1.5)*support
        # A locally uniform image cannot constrain optical flow.
        gy,gx=np.gradient(b)
        texture=cv2.GaussianBlur(np.hypot(gx,gy),(9,9),2)
        confidence*=np.clip(texture/1.,0,1)
        rate=-backward.transpose(2,0,1)/float(minutes)
        duy,dux=np.gradient(rate[0]);dvy,dvx=np.gradient(rate[1])
        rates.append(rate);conf.append(confidence);div.append(dux+dvy)
        shear.append(np.hypot(dux-dvy,duy+dvx))
    return MotionFields(np.asarray(rates),np.asarray(conf),np.asarray(div),np.asarray(shear))


def advect_to_slots(frame,motion,slots,return_confidence=False):
    h,w=frame.kelvin.shape[-2:];yy,xx=np.mgrid[:h,:w].astype(np.float32)
    result=np.full((len(slots),3,h,w),np.nan,np.float32);valid=np.zeros_like(result,bool)
    confidence_output=np.zeros_like(result,np.float32)
    current=utc(frame.metadata['mid_utc'])
    for lead,slot in enumerate(slots):
        minutes=(slot.estimated_mid_utc-current).total_seconds()/60
        if minutes<0:raise ValueError('Advection target precedes observation')
        for c in range(3):
            branch=0 if c<2 else 1
            x,y=xx.copy(),yy.copy()
            # Fixed-point departure estimate for spatially varying velocity.
            for _ in range(4):
                u=remap(motion.rate[branch,0],x,y);v=remap(motion.rate[branch,1],x,y)
                x,y=xx-u*minutes,yy-v*minutes
            inside=(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)
            support=remap(frame.valid[c].astype('f4'),x,y)>.999
            support &= inside & (remap(motion.confidence[branch],x,y)>.1)
            # Also reject a first displacement outside the context, even if a
            # subsequent fixed-point iteration sampled the zero border.
            firstx=xx-motion.rate[branch,0]*minutes;firsty=yy-motion.rate[branch,1]*minutes
            support &= (firstx>=0)&(firstx<=w-1)&(firsty>=0)&(firsty<=h-1)
            z=remap(np.nan_to_num(frame.kelvin[c]),x,y)
            result[lead,c]=np.where(support,z,np.nan);valid[lead,c]=support
            confidence_output[lead,c]=np.where(support,remap(motion.confidence[branch],x,y),0)
    return (result,valid,confidence_output) if return_confidence else (result,valid)
