def forward(x,w1,b1,w2,b2):
    z=[sum(w1[i][j]*x[j] for j in range(2))+b1[i] for i in range(2)]
    h=[max(0.0,t) for t in z]
    pred=sum(w2[i]*h[i] for i in range(2))+b2
    return pred,h,z

def gradients(x,w1,b1,w2,b2,target):
    pred,h,z=forward(x,w1,b1,w2,b2)
    err=pred-target
    gw2=[err*h[i] for i in range(2)]
    gb2=err
    gz=[err*w2[i]*(1.0 if z[i]>0 else 0.0) for i in range(2)]
    gw1=[[gz[i]*x[j] for j in range(2)] for i in range(2)]
    gb1=gz
    return {'w1':gw1,'b1':gb1,'w2':gw2,'b2':gb2,'loss':0.5*err*err}
