def striped_image(rows=5, cols=5):
    return [[(i+j)%2 for j in range(cols)] for i in range(rows)]

