def validate_matrix(a, name):
    if not a or not a[0] or any(len(row)!=len(a[0]) for row in a):
        raise ValueError(name+' must be nonempty rectangular 2D list')

def conv2d(image,kernel,stride=1,padding=0):
    validate_matrix(image,'image');validate_matrix(kernel,'kernel')
    if not isinstance(stride,int) or stride<=0 or not isinstance(padding,int) or padding<0:
        raise ValueError('invalid stride or padding')
    h,w=len(image),len(image[0]);kh,kw=len(kernel),len(kernel[0])
    oh=(h+2*padding-kh)//stride+1;ow=(w+2*padding-kw)//stride+1
    if oh<=0 or ow<=0:raise ValueError('kernel larger than padded image')
    src=[[0.0]*(w+2*padding) for _ in range(h+2*padding)]
    for i in range(h):
        for j in range(w):src[i+padding][j+padding]=image[i][j]
    return [[sum(src[i*stride+a][j*stride+b]*kernel[a][b] for a in range(kh) for b in range(kw)) for j in range(ow)] for i in range(oh)]

def max_pool2d(image,size=2,stride=2):
    validate_matrix(image,'image')
    if not isinstance(size,int) or size<=0 or not isinstance(stride,int) or stride<=0:
        raise ValueError('invalid size or stride')
    h,w=len(image),len(image[0]);oh=(h-size)//stride+1;ow=(w-size)//stride+1
    if oh<=0 or ow<=0:raise ValueError('pool larger than image')
    return [[max(image[i*stride+a][j*stride+b] for a in range(size) for b in range(size)) for j in range(ow)] for i in range(oh)]

