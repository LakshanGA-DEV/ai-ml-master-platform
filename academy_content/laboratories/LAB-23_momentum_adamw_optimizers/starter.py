def sgd_step(w,g,lr):
    raise NotImplementedError

def momentum_step(w,velocity,g,lr,mu=0.9):
    raise NotImplementedError

def adamw_step(w,g,m,v,t,lr=.001,beta1=.9,beta2=.999,eps=1e-8,weight_decay=.01):
    raise NotImplementedError
