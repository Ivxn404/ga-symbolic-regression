import numpy as np
import random, operator, math, sys

OPS = [
    ('+', operator.add), ('-', operator.sub),
    ('*', operator.mul), ('/', lambda a, b: a / b if abs(b) > 1e-12 else 0),
    ('sin', math.sin), ('cos', math.cos)
]
TERMS = ['x']

def rand_expr(depth=3):  # Recursively generate random expression trees
    if depth <= 0 or (depth < 3 and random.random() < 0.4):
        return random.choice(TERMS + [round(random.uniform(-5, 5), 2)])
    op, fn = random.choice(OPS[:4])
    return (op, rand_expr(depth - 1), rand_expr(depth - 1))

def eval_expr(expr, x):
    if isinstance(expr, float) or isinstance(expr, int):
        return expr
    if isinstance(expr, str):
        if expr == 'x':
            return x
        return float(expr)
    op, *args = expr
    if op == 'sin':
        return math.sin(eval_expr(args[0], x))
    if op == 'cos':
        return math.cos(eval_expr(args[0], x))
    a, b = eval_expr(args[0], x), eval_expr(args[1], x)
    if op == '+':
        return a + b
    if op == '-':
        return a - b
    if op == '*':
        return a * b
    if op == '/':
        return a / b if abs(b) > 1e-12 else 0
    return 0

def mutate(expr, p=0.15):
    if random.random() < p:
        return rand_expr(2)
    if not isinstance(expr, tuple):
        return expr
    return (expr[0], mutate(expr[1], p), mutate(expr[2], p))

def crossover(a, b):
    if not isinstance(a, tuple) or not isinstance(b, tuple):
        return random.choice([a, b])
    if random.random() < 0.6:
        return (a[0], crossover(a[1], b[1]), crossover(a[2], b[2]))
    return a if random.random() < 0.5 else b

def expr_str(expr):
    if isinstance(expr, float):
        return f"{expr:.2f}"
    if isinstance(expr, str):
        return expr
    op, a, b = expr
    if op in ['sin', 'cos']:
        return f"{op}({expr_str(a)})"
    return f"({expr_str(a)} {op} {expr_str(b)})"

def fitness(expr, X, Y):
    try:
        err = np.mean([(eval_expr(expr, x) - y) ** 2 for x, y in zip(X, Y)])
        # penalize over-large expressions
        return err + 0.05 * expr_complexity(expr)
    except:
        return float('inf')

def expr_complexity(expr):
    if not isinstance(expr, tuple):
        return 1
    return 1 + expr_complexity(expr[1]) + expr_complexity(expr[2])

def main_ga_symbolic():
    # Example: Fit y = 3*sin(x) + x**2 (change below for other target functions!)
    X = np.linspace(-2, 2, 32)
    Y = 3 * np.sin(X) + X * X + np.random.normal(scale=0.08, size=len(X))

    pop = [rand_expr(4) for _ in range(200)]
    best, bestf = None, float('inf')
    for gen in range(120):
        scored = sorted([(fitness(e, X, Y), e) for e in pop], key=lambda x: x[0])
        pop = [e for (_, e) in scored[:32]]  # Elitism: top 32
        while len(pop) < 200:
            a, b = random.sample(pop[:12], 2)
            child = crossover(a, b)
            child = mutate(child)
            pop.append(child)
        if scored[0][0] < bestf:
            bestf, best = scored[0]
        if gen % 10 == 0:
            print(f"Gen {gen}: Best {expr_str(scored[0][1])}, error={scored[0][0]:.3g}")
    print(f"\nBest fit: {expr_str(best)}, error={bestf:.3g}")

    # Plot
    import matplotlib.pyplot as plt
    plt.plot(X, Y, "o", label="data")
    Xfit = np.linspace(min(X), max(X), 200)
    plt.plot(Xfit, [eval_expr(best, x) for x in Xfit], label="fit")
    plt.legend()
    plt.title("Genetic Symbolic Regression")
    plt.show()

if __name__ == "__main__":
    main_ga_symbolic()
