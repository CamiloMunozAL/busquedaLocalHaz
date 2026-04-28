import random
import time
import math

class NQueensStochasticBeam:
    def __init__(self, n, k=5):
        self.n = n  # Número de reinas y tamaño del tablero (n x n)
        self.k = k  # Tamaño del haz (beam size)

    def generate_random_state(self):
        """Crea un estado aleatorio: lista donde el índice es la columna y el valor la fila."""
        return [random.randint(0, self.n - 1) for _ in range(self.n)]

    def get_heuristic(self, state):
        """Calcula pares de reinas atacándose. El objetivo es 0."""
        attacks = 0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if state[i] == state[j] or abs(state[i] - state[j]) == abs(i - j):
                    attacks += 1
        return attacks

    def get_successors(self, state):
        """Genera todos los sucesores posibles moviendo una sola reina por columna."""
        successors = []
        for col in range(self.n):
            for row in range(self.n):
                if state[col] != row:
                    new_state = list(state)
                    new_state[col] = row
                    successors.append(new_state)
        return successors

    def solve(self, max_iters=1000):
        """Implementación del algoritmo de Búsqueda por Haz Local Estocástica."""
        start_time = time.time()
        
        current_states = [self.generate_random_state() for _ in range(self.k)]
        
        for iteration in range(max_iters):
            for s in current_states:
                if self.get_heuristic(s) == 0:
                    execution_time = time.time() - start_time
                    return s, iteration, execution_time

            all_successors = []
            for s in current_states:
                all_successors.extend(self.get_successors(s))

            fitness_scores = [math.exp(-self.get_heuristic(s)) for s in all_successors]
            total_fitness = sum(fitness_scores)
            probs = [f / total_fitness for f in fitness_scores]
            
            current_states = random.choices(all_successors, weights=probs, k=self.k)

        return None, max_iters, time.time() - start_time

if __name__ == "__main__":
    N = 8  # Problema de las 8-Reinas
    K = 5  # Tamaño del haz
    
    busqueda = NQueensStochasticBeam(n=N, k=K)
    print(f"Iniciando búsqueda para {N}-Reinas...")
    
    solucion, iters, tiempo = busqueda.solve()
    
    if solucion:
        print(f"SOLUCIÓN ENCONTRADA: {solucion}")
        print(f"Iteraciones necesarias: {iters}")
        print(f"Tiempo de ejecución: {tiempo:.4f} segundos")
    else:
        print("No se encontró solución en el límite de iteraciones.")
