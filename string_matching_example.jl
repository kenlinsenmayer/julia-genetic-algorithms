"""
String Matching Example using Genetic Algorithms

This example demonstrates how to use the GA library to evolve a population
of random character strings to match a target string "I love julia".
"""

using Random
Random.seed!(123)  # For reproducible results

include("GeneticAlgorithms.jl")
using .GeneticAlgorithms

println("=== String Matching with Genetic Algorithm ===\n")

# Target string we want to find
TARGET_STRING = "I love julia"
TARGET_LENGTH = length(TARGET_STRING)

# Character set (letters, space, and some punctuation)
CHARSET = vcat('a':'z', 'A':'Z', [' ', '.', '!', '?', ',', ';', ':', '-'])

println("Target: \"$TARGET_STRING\"")
println("Length: $TARGET_LENGTH characters")
println("Character set size: $(length(CHARSET))")
println()

# Fitness function: Count matching characters at correct positions
function string_fitness(genes::String)
    if length(genes) != TARGET_LENGTH
        return -1000  # Penalty for wrong length
    end
    
    matches = 0
    for i in 1:TARGET_LENGTH
        if genes[i] == TARGET_STRING[i]
            matches += 1
        end
    end
    
    # Bonus for exact match
    exact_match_bonus = (matches == TARGET_LENGTH) ? 100 : 0
    
    return matches + exact_match_bonus
end

# Enhanced fitness function: Also consider character proximity (ASCII distance)
function enhanced_string_fitness(genes::String)
    if length(genes) != TARGET_LENGTH
        return -1000
    end
    
    exact_matches = 0
    proximity_score = 0.0
    
    for i in 1:TARGET_LENGTH
        if genes[i] == TARGET_STRING[i]
            exact_matches += 10  # High reward for exact matches
        else
            # Small bonus for being close in ASCII value
            ascii_distance = abs(Int(genes[i]) - Int(TARGET_STRING[i]))
            proximity_score += max(0, 5 - ascii_distance/10)
        end
    end
    
    # Big bonus for complete solution
    complete_bonus = (exact_matches == TARGET_LENGTH * 10) ? 1000 : 0
    
    return exact_matches + proximity_score + complete_bonus
end

# Configure the genetic algorithm
config = GAConfig(
    population_size = 200,
    max_generations = 1000,
    crossover_rate = 0.8,
    mutation_rate = 0.02,
    elitism_count = 5
)

println("Configuration:")
println("  Population size: $(config.population_size)")
println("  Max generations: $(config.max_generations)")
println("  Crossover rate: $(config.crossover_rate)")
println("  Mutation rate: $(config.mutation_rate)")
println("  Elitism count: $(config.elitism_count)")
println()

# Track progress with a callback
generation_data = []
best_so_far = ""
found_solution = false

function progress_callback(generation, population, stats)
    global best_so_far, found_solution
    
    # Find the best individual in current generation
    fitnesses = [enhanced_string_fitness(ind.genes) for ind in population]
    best_idx = argmax(fitnesses)
    current_best = population[best_idx].genes
    
    # Update if we found a better solution
    if enhanced_string_fitness(current_best) > enhanced_string_fitness(best_so_far)
        best_so_far = current_best
    end
    
    # Check if we found the exact solution
    if current_best == TARGET_STRING && !found_solution
        found_solution = true
        println("*** SOLUTION FOUND at generation $generation ***")
        println("   Solution: \"$current_best\"")
    end
    
    # Store progress data
    push!(generation_data, (generation, stats[:max_fitness], stats[:mean_fitness], current_best))
    
    # Print progress every 50 generations or when solution is found
    if generation % 50 == 0 || found_solution
        matches = sum(current_best[i] == TARGET_STRING[i] for i in 1:min(length(current_best), TARGET_LENGTH))
        println("Gen $generation: Best=\"$current_best\" ($(matches)/$(TARGET_LENGTH) chars correct, fitness=$(round(stats[:max_fitness], digits=2)))")
    end
end

println("Starting evolution...")
println("Target: \"$TARGET_STRING\"")
println()

# Run the genetic algorithm
result = run_ga(
    StringIndividual, (TARGET_LENGTH, CHARSET),
    config,
    enhanced_string_fitness,  # Use enhanced fitness for better convergence
    TournamentSelection(3),
    StringCrossover(),
    CharacterMutation(0.02),
    callback = progress_callback,
    verbose = false
)

println("\n" * "="^60)
println("FINAL RESULTS:")
println("="^60)
println("Target string: \"$TARGET_STRING\"")
println("Best solution: \"$(result.best_individual.genes)\"")
println("Final fitness: $(result.best_fitness)")

# Calculate accuracy
final_solution = result.best_individual.genes
accuracy = sum(final_solution[i] == TARGET_STRING[i] for i in 1:min(length(final_solution), TARGET_LENGTH)) / TARGET_LENGTH * 100

println("Accuracy: $(round(accuracy, digits=1))%")
println("Exact match: $(final_solution == TARGET_STRING ? "YES! ***" : "No")")
println("Generations used: $(length(generation_data))")

if found_solution
    solution_gen = findfirst(data -> data[4] == TARGET_STRING, generation_data)
    if solution_gen !== nothing
        println("Solution found at generation: $(generation_data[solution_gen][1])")
    end
end

println("\nConvergence Progress (every 10th generation):")
println("Gen\tMax Fitness\tMean Fitness\tBest String")
println("-" * "="^70)
for i in 1:10:min(length(generation_data), 100)
    gen, max_fit, mean_fit, best_str = generation_data[i]
    matches = sum(best_str[j] == TARGET_STRING[j] for j in 1:min(length(best_str), TARGET_LENGTH))
    println("$gen\t$(round(max_fit, digits=1))\t\t$(round(mean_fit, digits=1))\t\t\"$best_str\" ($matches/$(TARGET_LENGTH))")
end

println("\n*** Evolution complete! ***")