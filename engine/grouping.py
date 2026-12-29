"""Acoustic evidence for the arrival or departure of a doubled line.
A unison with adjacent voices competes with the best distinct local alternative.
The status of a pair is persistent across smooth phrase continuations.
"""
import numpy as np
from scipy.special import expit
from scipy.ndimage import maximum_filter1d as mx
from section import clip,smooth,shift,P
class Cohort:
    def __init__(self,d,g,raw,net,level,*,distinct=.14,change=.14,gate=.06,
        several=.06,cascade=.085,shape=.0,space=.0,calm=.0,joined=.0,
        rest=.0,attention=.0,drop=.0,spare=.0,timeout=.0):
        self.distinct=distinct;self.change=change;self.gate=gate
        self.several=several;self.cascade=cascade;self.shape=shape
        self.space=space;self.calm=calm;self.joined=joined
        self.rest=rest;self.attention=attention;self.drop=drop
        self.spare=spare;self.timeout=timeout
        center=np.asarray(d['registers'])
        v=expit(net['staff'][:,:4]-1.10)
        low=expit(net['choir']-.61)
        general=clip(.43*d['pitch']+.23*low+.20*level['pitch']+.14*raw['pitch'])
        score=clip(general-.74*(mx(general,3,axis=1)-general))
        score*=clip((score-.045)/.26)
        tag=np.exp(-((P[None]-center[:,None])/6.6)**2*.55)
        intent=clip((.35+.38*tag[None])*score[:,None]+.41*v)
        # For each proposed pitch, how strong is the alternative assignment?
        best=intent.argmax(2)
        no_best=abs(P[None,None]-32-best[:,:,None])>1
        runner=np.max(intent*no_best,2)
        own=np.where(no_best,intent.max(2)[:,:,None],runner[:,:,None])
        self.distinct_alt=clip((own-.22)/.62)
        self.intent=intent
        self.shared=expit(net['shared']-.93)
        self.shared=.61*self.shared+.39*smooth(self.shared,.75)
        self.fourth=np.sort(score,1)[:,-4]
        self.full=clip((.57*self.fourth+.43*smooth(self.fourth,1.22)-.16)/.39)
        self.cue=clip(.50*raw['choir_split']+.50*g['choir_attack'])
        self.density=clip((np.sort(score,1)[:,-3:].sum(1)-.83)/1.02)
        voice=.57*v.max(2)+.43*intent.max(2)
        self.active=.55*voice+.45*smooth(voice,1.4)
        self.raw=d
        self.strong=clip((score-.20)/.48)
        self.order=clip((score-.10)/.51)*self.strong
        self.high=np.argsort(-score,axis=1)[:,:5]
    def score(self,i,ns,live,shared,obs,count):
        a=np.maximum(ns-32,0)
        s=(ns[:,0]==ns[:,1])&live[:,0]
        b=(ns[:,2]==ns[:,3])&live[:,2]
        mid=(ns[:,1]==ns[:,2])&live[:,1]
        close=(ns[:,0]-ns[:,2]==12)&(ns[:,1]-ns[:,3]==12)
        aligned=(count==4)&s&b
        together=(shared|np.column_stack((s,mid,b,np.zeros(len(s),bool))))
        alternative=self.distinct_alt[i,np.arange(4),a]
        both=live&together
        support=self.intent[i,np.arange(4),a]
        credit=.74*alternative+.26*(1.-support)
        sharedpen=(.55-self.shared[i,a])
        h=-self.gate*(both*sharedpen).sum(1)
        h-=self.distinct*(both*(credit-.39)).sum(1)
        if self.several:h-=self.several*shared.sum(1)*(self.full[i]-.25)
        if self.cascade:
            h+=self.cascade*(aligned*.45+aligned*close*.51+close*.19)
        if self.shape:
            h-=self.shape*(np.maximum(0,ns[:,0]-ns[:,1]-5)*live[:,1]+np.maximum(0,ns[:,1]-ns[:,2]-7)*live[:,2])
        if self.space:
            h+=self.space*((support-.46)*live).sum(1)
        if self.rest:
            h-=self.rest*(live*clip((.45-self.active[i])/.39)).sum(1)
        if self.attention:
            keys=self.high[i];chord=self.order[i,keys]
            for j in range(5):
                h-=self.attention*chord[j]*np.all(a!=keys[j],1)
        if self.spare:
            h-=self.spare*(mid&(count==4)&(~aligned))
        if self.timeout:
            h-=self.timeout*clip((.43-self.density[i])/.28)*(count==4)
        return h
    def transition(self,i,current,previous,changed,playing,movement):
        def status(a):
            return (a[:,:,:-1]==a[:,:,1:])&(a[:,:,:-1]>0)
        x=status(current);y=status(previous)
        same=playing[:,:,:-1]&playing[:,:,1:]
        transition=(x!=y)&same
        q=self.cue[i]
        cost=self.change*transition.sum(2)*(1.-.55*q)
        if self.calm:
            pairchange=np.logical_xor(changed[:,:,:-1],changed[:,:,1:])
            cost+=self.calm*(pairchange&transition).sum(2)*(1.-q*.38)
        if self.joined:
            parallel=changed&playing
            cost+=self.joined*parallel.any(2)*(1.-parallel.mean(2))*(1.-.3*q)
        if self.drop:
            release=((previous>0)&(current==0)).sum(2)
            cost+=self.drop*((release>0)&(release<3))*(1.-.63*q)
        return cost
