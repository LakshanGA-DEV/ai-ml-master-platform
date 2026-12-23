def tiny_model():
    # h1=ReLU(1)=1; h2=ReLU(-2)=0; prediction=2*1+0.5=2.5
    return [1.,2.], [[1.,0.],[0.,-1.]], [0.,0.], [2.,-1.], .5, 1.5

def finite_diff(f,value,h=1e-5):
    return (f(value+h)-f(value-h))/(2*h)
