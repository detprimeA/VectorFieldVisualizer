import numpy as np
import math

class V_field:
    def __init__(self, A, f = np.array(0)):
        self.A = np.array(A)
        self.f = np.array(f)

    def is_square_ndarray(x) -> bool:
     return (
       type(x) is np.ndarray  
       and x.ndim == 2  
       and x.shape[0] == x.shape[1]  
       )

    def eval(self, start, n=1000, step = 1, bound = 1e99):
       point = np.array(start)
       points = np.array([point])
       i = 0
       while i<n:
          add = np.matmul(self.A, point) + self.f
          add = add/self.vector_length(add)
          add *= step
          point = point + add
          points = np.append(points, [point], axis=0)
          i+=1
       return points

    def vector_length(self, v):
       length = 0
       for x in v:
          length += x**2
       return math.sqrt(length)
          
          
          