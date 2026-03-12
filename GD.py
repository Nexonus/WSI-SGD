# Politechnika Warszawska - Konarski Jan - WSI 2026L Laboratorium 1 - GD

import autograd.numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from autograd import grad
from matplotlib import cm

def f(x):
    # Ciekawe funkcje testowe dla GD: https://en.wikipedia.org/wiki/Test_functions_for_optimization

    #return np.sin(x[0] + x[1]) + (x[0] - x[1])**2 - 1.5*x[0] + 2.5*x[1] + 1 # McCornick
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2 # Himmelblau 
    #return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2 # Funkcja Rosenbrocke'a (Banan) [Step: ~ 0.0 - 1.1e-6]
    #return (x[0] + 2*x[1] - 7)**2 + (2*x[0] + x[1] - 5)**2  # Funkcja Bootha [Step: ~ 0.1 - 0.2]
    #return 0.26*(x[0]**2+x[1]**2) - 0.48*(x[0]*x[1]) # Funkcja Matyasa [Step: ~ 0.99]
    #return x[0]**2 + x[1]**2 # Funkcja sferyczna [Step: ~ 0.3 - 0.6]

df = grad(f)
trajectory_list = []
GLOBAL_STEP_LIST = np.linspace(1e-5, 1e-10, 3) # Lista kroków do testowania.
GLOBAL_EPOCHS = 1000
GLOBAL_GRADIENT_THRESHOLD = 1e-6

format_float = "{:.6f}".format
np.set_printoptions(formatter={'float_kind':format_float}) # Formatowanie typu zmiennoprzecinkowego do dwóch pozycji dzies.

def gradient_descent(initial_params, step, epochs=GLOBAL_EPOCHS, threshold=GLOBAL_GRADIENT_THRESHOLD): # Spadek gradientu dla 100 epok i progu (warunku stopu) 1e-6
    param = np.array(initial_params) # Wczytywanie parametrów x1, x2, ... [Tutaj wygodniej było użyć arrayu gdybyśmy chcieli więcej zmiennych dodawać w przyszłości].
    trajectory = [param.copy()]
    for i in range(epochs):
        gradient = df(param) # Gradient jest parą pochodnych cząstkowych względem x1, x2.
        if np.linalg.norm(gradient) < threshold: # Warunek stopu, jeżeli zmiana w gradiencie poniżej progu, zatrzymujemy.
            print(f"Break condition for gradient: {gradient}")
            break
        if not np.isfinite(gradient).all():
            print(f"Gradient is divergent to Inf.")
            break
        param = param - step * gradient # Funkcja gradientu obliczana przez autograd, odpowiednik x <- x - beta * gradient(x) z wykładu
        trajectory.append(param.copy())
    return np.array(trajectory)

def analyse_gradient_steps(obj_fun: callable): # Funkcja celu musi być wywoływalna dla argumentu.
    for current_step in GLOBAL_STEP_LIST:
        init_position = np.random.uniform(-10, 10, size=2) # Losujemy pozycję startową w zakresie od: -10 ; 10. 
        trajectory = gradient_descent(initial_params=init_position, step=current_step)
        cost_fun = [obj_fun(x) for x in trajectory] # Obliczamy funkcję celu dla aktualnej pary argumentów x[0], x[1] z trajektorii gradientu.
        plt.plot(cost_fun, label=f'Gradient step = {current_step}')
    plt.title('Influence of step parameter onto function convergence:')
    plt.xlabel('Iteration number')
    plt.ylabel('Value of objective function: q(x)')
    plt.yscale('log') # Wykorzystujemy skalę logarytmiczną, aby przedstawić wyniki w czytelny sposób.
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    plt.show()

analyse_gradient_steps(f)

# Na podstawie funkcji pomocniczej: https://adamstelmaszczyk.github.io/teaching/wsi/cw1
def analyse_trajectories(obj_fun: callable, initial_step, iterations):
    MIN_X = -10
    MAX_X = 10
    PLOT_STEPS = 100
    x = np.linspace(MIN_X, MAX_X, PLOT_STEPS)
    X1, X2 = np.meshgrid(x, x)
    Z = obj_fun(X1, X2)

    plt.figure(figsize=(8, 6))
    plt.pcolormesh(X1, X2, Z, cmap='viridis', shading='auto')
    plt.colorbar(label='Objective function value')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title(f'Gradient descent trajectory for step size: {initial_step}')

    colors = mpl.colormaps['tab10'].colors
    contours = plt.contour(X1, X2, Z, levels=20, colors='white', alpha=0.3, linewidths=0.5)
    plt.clabel(contours, inline=True, fontsize=8)

    for i in range(iterations):
        init_position = np.random.uniform(MIN_X, MAX_X, size=2) # Losujemy pozycję startową w zakresie od: -10 ; 10. 
        print("Initialized position:", init_position, "for iteration", i)
        trajectory_list.append(gradient_descent(initial_params=init_position, step=initial_step))

    for i, trajectory in enumerate(trajectory_list):
        current_color = colors[i % len(colors)] # Losowy kolor z wybranej palety.
        
        min_x, min_y = trajectory[-1]
        plt.scatter(min_x, min_y, color='yellow',edgecolors='black',
                    label='_nolegend_', zorder=3)
        plt.plot(trajectory[:, 0], trajectory[:, 1],
                marker='o', color=current_color,
                label=f'Gradient descent steps {i+1}', alpha=0.65, zorder = 2)
        minima_pos = trajectory[-1]
        minima_value = f(minima_pos)
        if not np.isfinite(minima_value).all():
            print(f"Minima Value is divergent to Inf. Are you using the right step value?")
            break
        print(f"Found minima: {minima_value} for iteration {i} at: ",trajectory[-1])
    plt.scatter([], [], color='yellow', edgecolors='black',label='Minimum found by gradient descent')
    plt.legend()
    plt.show()

analyse_trajectories(lambda x1, x2: f(np.array([x1, x2])), GLOBAL_STEP_LIST[1], iterations=5) # Lambda do przekazywania parametrów x1,x2.
