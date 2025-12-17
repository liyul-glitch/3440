import random
import matplotlib.pyplot as plt

# =========================================================
# A. Problem Definition + Initialization + Fitness
# =========================================================

# Item data
weights = [12, 7, 11, 8, 9]
values = [24, 13, 23, 15, 16]
capacity = 26
n_items = len(weights)

# Generate a random chromosome (0/1 vector)
def generate_chromosome():
    return [random.randint(0, 1) for _ in range(n_items)]

# Initialize population
def init_population(pop_size):
    return [generate_chromosome() for _ in range(pop_size)]

# Fitness function with penalty
def fitness(chromosome):
    total_weight = sum(chromosome[i] * weights[i] for i in range(n_items))
    total_value = sum(chromosome[i] * values[i] for i in range(n_items))

    # Penalty if overweight
    if total_weight > capacity:
        penalty = (total_weight - capacity) * 10
        return total_value - penalty

    return total_value


# =========================================================
# B. Genetic Operators: Selection, Crossover, Mutation
# =========================================================

# Tournament selection
def selection(population):
    a, b = random.sample(population, 2)
    return a if fitness(a) > fitness(b) else b

# Single-point crossover
def crossover(parent1, parent2, crossover_rate=0.8):
    if random.random() > crossover_rate:
        return parent1[:], parent2[:]

    point = random.randint(1, n_items - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2

# Bit-flip mutation
def mutation(chromosome, mutation_rate=0.05):
    for i in range(n_items):
        if random.random() < mutation_rate:
            chromosome[i] = 1 - chromosome[i]
    return chromosome


# =========================================================
# C. Main Genetic Algorithm Loop + Results
# =========================================================

def genetic_algorithm(
    generations=50,
    pop_size=30,
    crossover_rate=0.8,
    mutation_rate=0.05
):
    population = init_population(pop_size)
    best_fitness_history = []

    for gen in range(generations):
        new_population = []

        while len(new_population) < pop_size:
            parent1 = selection(population)
            parent2 = selection(population)

            child1, child2 = crossover(parent1, parent2, crossover_rate)
            child1 = mutation(child1, mutation_rate)
            child2 = mutation(child2, mutation_rate)

            new_population.extend([child1, child2])

        population = new_population[:pop_size]

        best_individual = max(population, key=fitness)
        best_fitness = fitness(best_individual)
        best_fitness_history.append(best_fitness)

        print(f"Generation {gen+1}: Best Fitness = {best_fitness}")

    return best_individual, best_fitness_history


# =========================================================
# Run GA and Display Results
# =========================================================

best_solution, history = genetic_algorithm()

# Final solution analysis
total_weight = sum(best_solution[i] * weights[i] for i in range(n_items))
total_value = sum(best_solution[i] * values[i] for i in range(n_items))

print("\n=== Final Best Solution ===")
print("Chromosome (0/1):", best_solution)
print("Selected items:", [i for i in range(n_items) if best_solution[i] == 1])
print("Total weight:", total_weight)
print("Total value:", total_value)

# Plot fitness curve
plt.plot(history)
plt.xlabel("Generation")
plt.ylabel("Best Fitness")
plt.title("Fitness Evolution over Generations")
plt.grid(True)
plt.show()
