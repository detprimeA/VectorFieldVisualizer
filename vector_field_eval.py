import numpy as np
import math

class V_field:
    def __init__(self, A, f = np.array(0)):
        self.A = np.array(A)
        self.f = np.array(f)

   #  def is_square_ndarray(x) -> bool:
   #   return (
   #     type(x) is np.ndarray  
   #     and x.ndim == 2  
   #     and x.shape[0] == x.shape[1]  
   #     )

    def eval(self, start, n=1000, step = 1):
       point = np.array(start)
       points = np.array([point])
       i = 0
       while i<n:
          add = np.matmul(self.A, point) + self.f
          add = add/self.vector_length(add) if self.vector_length(add) !=0 else add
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

    def field(self, x_min, x_max, y_min, y_max, density = 10, len_factor = 1, normed = True):
       x_stems = [x_min + (x_max-x_min)*i/(density-1) for i in range(density)]
       y_stems = [y_min + (y_max-y_min)*i/(density-1) for i in range(density)]
       stems = np.array([[x,y] for x in x_stems for y in y_stems])
       values = []
       for x in stems:
          value = np.matmul(self.A, x) + self.f
          length = self.vector_length(value)
          value = (len_factor/length)*value if normed and length !=0 else value
          value = value + x
          values += [value]
       values = np.array(values)
       return stems, values
          
          
          