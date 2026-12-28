import vector_field_eval as ve
import numpy as np
import matplotlib.pyplot as plt

field1 = ve.V_field([[0,1],[-1,0]])
points = field1.eval([1,1],100, 10000, 0.001)
field2 = ve.V_field([[-1,0],[0,1]])
points2 = field2.eval([1,1], 100, 10000, 0.001)
points2a = field2.eval([-3,0.5], 100, 10000, 0.001)
# field3 = ve.V_field([[-0.3, 1], [-1,-0.3]])
# points3 = field3.eval([3,4], 70000, 0.001)
# #print(points)


# plt.plot(points[:,0], points[:,1])
# plt.plot(points2[:,0], points2[:,1], color = "green")
# plt.plot(points2a[:,0], points2a[:,1], color = "green")
# plt.plot(points3[:,0], points3[:,1], color = "red")
# #plt.scatter(points[:,0], points[:,1], color = "red", linewidths= 0.05)
# plt.show()

stem_points, stem_directions = field2.field(-10,10,-10,10, normed = True, len_factor=0.5, density= 21)

plt.scatter(stem_points[:,0], stem_points[:,1], s= 2)
for i in range(len(stem_points)):
    plt.plot([stem_points[i,0],stem_directions[i,0]], [stem_points[i,1],stem_directions[i,1]],linewidth = 1, color = "green")
plt.plot(points2[:,0], points2[:,1], color = "red")
plt.plot(points2a[:,0], points2a[:,1], color = "red")
plt.show()

stem_points, stem_directions = field1.field(-10,10,-10,10, normed = True, len_factor=0.5, density= 21)

# plt.scatter(stem_points[:,0], stem_points[:,1], s= 2)
# for i in range(len(stem_points)):
#     plt.plot([stem_points[i,0],stem_directions[i,0]], [stem_points[i,1],stem_directions[i,1]],linewidth = 1, color = "green")
# plt.plot(points[:,0], points[:,1], color = "red")
# plt.show()
plotter = ve.field_plotter(field1, field2)
plotter.plot(3, [0,0], [1,0], [5,3])

field1.plot_field()

