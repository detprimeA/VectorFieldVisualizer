import numpy as np
import math
import matplotlib.pyplot as plt


class V_field:
    """
    Class representing a vector field of the form Ax+f

    ...

    Attributes
    ----------
    A : Numpy array
        Mapping Matrix for x
    f : Numpy array
        constant vector added to Ax
    field : tuple of Numpy arrays
        an array of equally spaced points in 2d-space with (first array) with an array of the points they are mapped to by the vector field (second array).

    """
    def __init__(self, A, f = np.array(0)):
        """
        Constructor

        Parameters
        ----------
            A : Numpy array
               Mapping Matrix for x
            f : Numpy array
               constant vector added to Ax
        """
        self.A = np.array(A)
        self.f = np.array(f)


    def eval(self, start, max_distance = 100, n=1000, step = 0.001):
       """
        Evaluates the initial value problem of the field at a given vector using a simple 
        Forward Euler Iteration. 

        Parameters
        ----------
        start : list/Numpy array
            the initial value
         n = 1000: int, optional 
            the number of iterations
         step = 1, float, optional
            scales the step of each iteration

        Returns
        -------
        Numpy array
           array of all evaluated points
        """
       point = np.array(start, dtype=float)
       points = np.zeros((n + 1, len(point)))
       points[0] = point
       i = 0
       inside_max_distance = True
       while i<n and inside_max_distance:
          add = np.matmul(self.A, point) + self.f
          add = add/np.linalg.norm(add) if np.linalg.norm(add) !=0 else add
          add *= step
          point = point + add
          if max(abs(point[0]-start[0]), abs(point[1]-start[1])) > max_distance:
             inside_max_distance = False
          points[i+1] = point
          i+=1
       return points[:i+2]


    def eval_rk(self, start, max_distance = 100, n=1000, step = 0.001):
       """
        Evaluates the initial value problem of the field at a given vector using the Runge-Kutta Method. 

        Parameters
        ----------
        start : list/Numpy array
            the initial value
         n = 1000: int, optional 
            the number of iterations
         step = 1, float, optional
            scales the step of each iteration

        Returns
        -------
        Numpy array
           array of all evaluated points
        """
       def normalize(v):
         norm = np.linalg.norm(v)
         return v / norm if norm != 0 else v
       point = np.array(start, dtype=float)
       points = np.zeros((n + 1, len(point)))
       points[0] = point
       i = 0
       inside_max_distance = True
       while i<n and inside_max_distance:
          k1 = normalize(np.matmul(self.A,point) + self.f)
          k2 = normalize(np.matmul(self.A,point + (step/2)*k1) + self.f)
          k3 = normalize(np.matmul(self.A,point + (step/2)*k2) + self.f)
          k4 = normalize(np.matmul(self.A,point + step*k3) + self.f)
          add = (k1 + 2*k2 + 2*k3 + k4)/6
          add = add/np.linalg.norm(add) if np.linalg.norm(add) !=0 else add
          add *= step
          point = point + add
          if max(abs(point[0]-start[0]), abs(point[1]-start[1])) > max_distance:
             inside_max_distance = False
          points[i+1] = point
          i+=1
       return points[:i+2]


    def field(self, x_min, x_max, y_min, y_max, density = 10, len_factor = 1, normed = True):
       """
        Evaluates the field vectors at equally distributed points in the plane to allow for visualisation of the field. 

        Parameters
        ----------
        x_min : float
            lower x-bound for the evaluation points
        x_max : float
            upper x-bound for the evaluation points
        y_min : float
            lower y-bound for the evaluation points
        y_max : float
            upper y-bound for the evaluation points
         density = 10: int, optional 
            the number of evaluation points in each row
         len_factor = 1, float, optional
            factor scaling each vector 
         normed = True, boolean, optional
            iff True --> all vectors are scaled to the same length

        Returns
        -------
        tuple of Numpy arrays
           array of evaluation points, array of where they are mapped to
        """
       x_stems = [x_min + (x_max-x_min)*i/(density-1) for i in range(density)]
       y_stems = [y_min + (y_max-y_min)*i/(density-1) for i in range(density)]
       stems = np.array([[x,y] for x in x_stems for y in y_stems])
       values = []
       for x in stems:
          value = np.matmul(self.A, x) + self.f
          length = np.linalg.norm(value)
          value = (len_factor/length)*value if normed and length !=0 else value
          value = value + x
          values += [value]
       values = np.array(values)
       self.field_values = (stems, values) 
       return stems, values

    def plot_field(self):
       """
       A simple method plotting the field. 
       """
       stem_points, stem_directions = self.field_values
       plt.scatter(stem_points[:,0], stem_points[:,1], s= 2)
       for i in range(len(stem_points)):
          plt.plot([stem_points[i,0],stem_directions[i,0]], [stem_points[i,1],stem_directions[i,1]],linewidth = 1, color = "green")
       plt.show()

class field_plotter:
   """
   A class for creating multiplots with several vector fields.
   """
   def __init__(self, *fields):
      """
      Constructor

      Attributes 
      ----------
      *fields: tuple of V_field 
         The vector fields to be included in the multiplot
      """
      self.fields = np.array(fields)

   def plot(self, ncolumns = 3,*initial_points):
      """
      Creates the multiplot with several specified initial values

      Attributes
      ----------
      ncolumns = 3: int, optional
         The number of columns of the multiplot
      *initial_points: lists
         The initial values

      Returns
      -------
      None
      """
      ncolumns = min(ncolumns, len(self.fields))
      nrows = math.ceil(len(self.fields)/ncolumns)
      fig, axs = plt.subplots(
        nrows, ncolumns, figsize=(5 * ncolumns, 3 * nrows), squeeze=False)
      i=1
      for field in self.fields:
         plt.subplot(nrows,ncolumns,i)
         for point in initial_points:
            trace = field.eval(point,100, 40000, 0.001)
            plt.plot(trace[:,0], trace[:,1], color = "red")
         xmin, xmax = plt.xlim()
         ymin, ymax = plt.ylim()
         stems, stem_vectors = field.field(xmin, xmax, ymin, ymax, 10, min(xmax-xmin,ymax-ymin)/10*0.8)
         plt.scatter(stems[:,0], stems[:,1], s= 2)
         for k in range(len(stems)):
           plt.plot([stems[k,0],stem_vectors[k,0]], [stems[k,1],stem_vectors[k,1]],linewidth = 1, color = "green")
         for l in initial_points:
            plt.scatter(l[0], l[1], s= 10, color = "black")
         plt.title("Field number {}".format(i))
         plt.xlabel("x")
         plt.ylabel("y")
         i+=1
      for i in range(len(self.fields) + 1, nrows * ncolumns + 1):
        plt.delaxes(plt.subplot(nrows, ncolumns, i))
      plt.tight_layout()

      plt.show()
          
          
          