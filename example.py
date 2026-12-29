import vector_field_eval as ve
import matplotlib.pyplot as plt
import time



# Define fields
circular_field = ve.V_field([[0,1],[-1,0]])
circular_with_constant = ve.V_field([[0,1],[-1,0]], [1,-3])
saddlepoint_field = ve.V_field([[-1,0],[0,1]])


# Compare runtimes of the two eval methods: euler is faster but less accurate
start_rungeKutta = time.perf_counter()
circular_field.eval_rk([1,0])
end_rungeKutta = time.perf_counter()

start_euler = time.perf_counter()
circular_field.eval([1,0])
end_euler = time.perf_counter()

print("Comparison of runtime for Runge-Kutta with Euler iterations for the circular field")
print("Runge-Kutta: {}ms".format((end_rungeKutta-start_rungeKutta)*1000))
print("Euler: {}ms".format((end_euler-start_euler)*1000))


# Multiplot
plotter = ve.field_plotter(circular_field, circular_with_constant, saddlepoint_field)
plotter.plot(3, [1,0], [3,2], [0,1])