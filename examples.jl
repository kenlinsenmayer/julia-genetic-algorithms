"""
Example usage and demonstrations of the GeneticAlgorithms.jl library.

This file shows how to use the library for different types of optimization problems.
"""

using Random
Random.seed!(42)  # For reproducible results

include("GeneticAlgorithms.jl")
using .GeneticAlgorithms

println("=== GeneticAlgorithms.jl Examples ===\n")

# Example 1: Binary Optimization - OneMax Problem
println("Example 1: Binary Optimization (OneMax Problem)")
println("Objective: Maximize the number of 1s in a binary string")

# Define fitness function for OneMax
onemax_fitness(genes) = sum(genes)

# Configure the algorithm
config = GAConfig(
    population_size = 50,
    max_generations = 100,
    crossover_rate = 0.8,
    mutation_rate = 0.01,
    elitism_count = 2
)

# Run the algorithm
result = run_ga(
    BinaryIndividual, (100,),  # 100-bit binary individual
    config,
    onemax_fitness,
    TournamentSelection(3),
    SinglePointCrossover(),
    BitFlipMutation(0.01),
    verbose = true
)

println("Best solution: $(sum(result.best_individual.genes))/100 ones")
println("Best fitness: $(result.best_fitness)")
println()

# Example 2: Real-valued Optimization - Sphere Function
println("Example 2: Real-valued Optimization (Sphere Function)")
println("Objective: Minimize f(x) = sum(x_i^2) for x in [-5.12, 5.12]^n")

# Define fitness function for sphere (minimize, so negate)
sphere_fitness(genes) = -sum(x^2 for x in genes)

# Set bounds for 10-dimensional sphere
bounds = [(-5.12, 5.12) for _ in 1:10]

config2 = GAConfig(
    population_size = 30,
    max_generations = 200,
    crossover_rate = 0.9,
    mutation_rate = 0.1,
    elitism_count = 1
)

result2 = run_ga(
    RealIndividual, (10, bounds),
    config2,
    sphere_fitness,
    TournamentSelection(2),
    UniformCrossover(0.5),
    GaussianMutation(0.1, 0.1),
    verbose = true
)

println("Best solution: $(result2.best_individual.genes)")
println("Best fitness: $(result2.best_fitness) (original value: $(-result2.best_fitness))")
println()

# Example 3: Permutation Optimization - Simple TSP-like Problem
println("Example 3: Permutation Optimization (Distance Minimization)")
println("Objective: Find optimal ordering to minimize total distance")

# Create a simple distance matrix (symmetric)
n_cities = 8
distance_matrix = rand(n_cities, n_cities)
for i in 1:n_cities
    distance_matrix[i, i] = 0.0
    for j in i+1:n_cities
        distance_matrix[j, i] = distance_matrix[i, j]
    end
end

# TSP fitness function (minimize total distance, so negate)
function tsp_fitness(tour)
    total_distance = 0.0
    for i in 1:length(tour)
        from = tour[i]
        to = tour[i % length(tour) + 1]  # Wrap around to first city
        total_distance += distance_matrix[from, to]
    end
    return -total_distance
end

config3 = GAConfig(
    population_size = 40,
    max_generations = 150,
    crossover_rate = 0.85,
    mutation_rate = 0.15,
    elitism_count = 2
)

result3 = run_ga(
    PermutationIndividual, (n_cities,),
    config3,
    tsp_fitness,
    TournamentSelection(3),
    OrderCrossover(),
    SwapMutation(0.15),
    verbose = true
)

println("Best tour: $(result3.best_individual.genes)")
println("Best fitness: $(result3.best_fitness) (distance: $(-result3.best_fitness))")
println()

# Example 4: Custom Callback and Analysis
println("Example 4: Using Callbacks for Custom Analysis")

# Track convergence statistics
convergence_data = []

function convergence_callback(generation, population, stats)
    diversity = calculate_diversity(population)
    push!(convergence_data, (generation, stats[:max_fitness], stats[:mean_fitness], diversity))
end

# Run another OneMax with callback
result4 = run_ga(
    BinaryIndividual, (50,),
    GAConfig(population_size=30, max_generations=50),
    onemax_fitness,
    TournamentSelection(2),
    TwoPointCrossover(),
    BitFlipMutation(0.02),
    callback = convergence_callback,
    verbose = false
)

println("Convergence analysis (last 5 generations):")
println("Gen\tMax Fit\tMean Fit\tDiversity")
for entry in convergence_data[end-4:end]
    gen, max_fit, mean_fit, div = entry
    println("$gen\t$(round(max_fit, digits=2))\t$(round(mean_fit, digits=2))\t\t$(round(div, digits=3))")
end

println("\n=== Examples completed! ===")

# Additional utility: Show different selection methods
println("\nBonus: Comparing Selection Methods")
methods = [
    ("Tournament", TournamentSelection(3)),
    ("Roulette", RouletteSelection(false)),
    ("Rank", RankSelection(1.5))
]

for (name, method) in methods
    local result = run_ga(
        BinaryIndividual, (30,),
        GAConfig(population_size=20, max_generations=30),
        onemax_fitness,
        method,
        SinglePointCrossover(),
        BitFlipMutation(0.05),
        verbose = false
    )
    println("$name Selection - Best fitness: $(result.best_fitness)")
end