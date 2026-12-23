import math

def sgd_step(w,g,lr):
    return w-lr*g

def momentum_step(w,velocity,g,lr,mu=0.9):
    velocity=mu*velocity+g
    return w-lr*velocity, velocity

def adamw_step(w,g,m,v,t,lr=0.001,beta1=0.9,beta2=0.999,eps=1e-8,weight_decay=0.01):
    if t<1:raise ValueError('t must be 1-based')
    m=beta1*m+(1-beta1)*g
    v=beta2*v+(1-beta2)*g*g
    mhat=m/(1-beta1**t)
    vhat=v/(1-beta2**t)
    updated=(1-lr*weight_decay)*w-lr*mhat/(math.sqrt(vhat)+eps)
    return updated,m,v
