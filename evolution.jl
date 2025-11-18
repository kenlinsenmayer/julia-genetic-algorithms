"""
Main evolution engine for the genetic algorithm.

This module provides the core evolutionary loop and utility functions
for running genetic algorithms with different configurations.
"""

"""
    initialize_population(individual_type, size, args...)

Initialize a population of individuals of the specified type and size.
"""
function initialize_population(individual_type::Type{T}, size::Int, args...) where T <: Individual
    return [random_individual(individual_type, args...) for _ in 1:size]
end

"""
    evaluate_fitness(population, fitness_function)

Evaluate the fitness of all individuals in the population.
Returns a vector of fitness values.
"""
function evaluate_fitness(population::Population, fitness_function)
    return [fitness(individual, fitness_function) for individual in population]
end

"""
    evolve!(population, config, fitness_function, selection_method, crossover_op, mutation_op)

Perform one generation of evolution on the population.
Returns the evolved population and fitness statistics.
"""
function evolve!(population::Population{T}, config::GAConfig, fitness_function,
                selection_method::AbstractSelection, crossover_op::AbstractCrossover,
                mutation_op::AbstractMutation) where T <: Individual
    
    # Evaluate fitness
    fitnesses = evaluate_fitness(population, fitness_function)
    
    # Create new population
    new_population = Vector{T}()
    
    # Elitism - keep best individuals
    if config.elitism_count > 0
        elite_selection = ElitismSelection(config.elitism_count)
        elites = select(elite_selection, population, fitnesses, config.elitism_count)
        append!(new_population, elites)
    end
    
    # Generate offspring to fill remaining spots
    remaining_size = config.population_size - length(new_population)
    
    while length(new_population) < config.population_size
        remaining = config.population_size - length(new_population)
        
        # Determine how many parent pairs we need
        pairs_needed = max(1, remaining ÷ 2)
        if remaining % 2 == 1
            pairs_needed += 1  # Need extra pair for odd remaining count
        end
        
        # Selection
        parent_pairs = select_parents(selection_method, population, fitnesses, pairs_needed)
        
        for (parent1, parent2) in parent_pairs
            if length(new_population) >= config.population_size
                break
            end
            
            # Crossover
            if rand() < config.crossover_rate
                child1, child2 = crossover(crossover_op, parent1, parent2)
            else
                child1, child2 = clone(parent1), clone(parent2)
            end
            
            # Mutation
            child1 = mutate(mutation_op, child1)
            child2 = mutate(mutation_op, child2)
            
            # Add children to new population
            push!(new_population, child1)
            if length(new_population) < config.population_size
                push!(new_population, child2)
            end
        end
    end
    
    # Ensure exact population size
    resize!(new_population, config.population_size)
    
    # Update population
    population[:] = new_population
    
    # Return fitness statistics
    new_fitnesses = evaluate_fitness(population, fitness_function)
    return Dict(
        :max_fitness => maximum(new_fitnesses),
        :min_fitness => minimum(new_fitnesses),
        :mean_fitness => mean(new_fitnesses),
        :std_fitness => std(new_fitnesses)
    )
end

"""
    run_ga(individual_type, individual_args, config, fitness_function, 
           selection_method, crossover_op, mutation_op; 
           callback=nothing, verbose=true)

Run a complete genetic algorithm evolution.

# Arguments
- `individual_type`: Type of individual to evolve
- `individual_args`: Arguments for creating individuals
- `config`: GAConfig with algorithm parameters
- `fitness_function`: Function to evaluate individual fitness
- `selection_method`: Selection strategy
- `crossover_op`: Crossover operator
- `mutation_op`: Mutation operator
- `callback`: Optional function called each generation with (generation, population, stats)
- `verbose`: Whether to print progress information

# Returns
A named tuple with:
- `best_individual`: The best individual found
- `best_fitness`: The fitness of the best individual
- `population`: The final population
- `history`: Vector of fitness statistics per generation
"""
function run_ga(individual_type::Type{T}, individual_args, config::GAConfig, 
               fitness_function, selection_method::AbstractSelection,
               crossover_op::AbstractCrossover, mutation_op::AbstractMutation;
               callback=nothing, verbose=true) where T <: Individual
    
    # Initialize population
    population = initialize_population(individual_type, config.population_size, individual_args...)
    
    # Track evolution history
    history = Vector{Dict{Symbol, Float64}}()
    best_fitness = -Inf
    best_individual = nothing
    
    if verbose
        println("Starting genetic algorithm evolution...")
        println("Population size: $(config.population_size)")
        println("Max generations: $(config.max_generations)")
        println("Crossover rate: $(config.crossover_rate)")
        println("Mutation rate: $(config.mutation_rate)")
        println("Elitism count: $(config.elitism_count)")
        println()
    end
    
    for generation in 1:config.max_generations
        # Evolve one generation
        stats = evolve!(population, config, fitness_function, 
                       selection_method, crossover_op, mutation_op)
        
        # Update best individual
        if stats[:max_fitness] > best_fitness
            best_fitness = stats[:max_fitness]
            fitnesses = evaluate_fitness(population, fitness_function)
            best_idx = argmax(fitnesses)
            best_individual = clone(population[best_idx])
        end
        
        # Store statistics
        push!(history, stats)
        
        # Progress reporting
        if verbose && (generation % 10 == 0 || generation == 1)
            println("Generation $generation: Max=$(round(stats[:max_fitness], digits=4)), " *
                   "Mean=$(round(stats[:mean_fitness], digits=4)), " *
                   "Std=$(round(stats[:std_fitness], digits=4))")
        end
        
        # Optional callback
        if callback !== nothing
            callback(generation, population, stats)
        end
        
        # Early termination check (can be customized)
        if stats[:std_fitness] < 1e-10
            if verbose
                println("Converged at generation $generation")
            end
            break
        end
    end
    
    if verbose
        println("\nEvolution completed!")
        println("Best fitness: $(round(best_fitness, digits=6))")
    end
    
    return (
        best_individual = best_individual,
        best_fitness = best_fitness,
        population = population,
        history = history
    )
end

"""
    calculate_diversity(population)

Calculate population diversity as the average pairwise distance.
Used for adaptive mutation strategies.
"""
function calculate_diversity(population::Population{BinaryIndividual})
    n = length(population)
    if n < 2
        return 0.0
    end
    
    total_distance = 0.0
    comparisons = 0
    
    for i in 1:n-1
        for j in i+1:n
            # Hamming distance for binary individuals
            distance = sum(population[i].genes .⊻ population[j].genes)
            total_distance += distance / length(population[i])
            comparisons += 1
        end
    end
    
    return total_distance / comparisons
end

function calculate_diversity(population::Population{RealIndividual})
    n = length(population)
    if n < 2
        return 0.0
    end
    
    total_distance = 0.0
    comparisons = 0
    
    for i in 1:n-1
        for j in i+1:n
            # Euclidean distance normalized by bounds
            distance = 0.0
            for k in 1:length(population[i])
                low, high = population[i].bounds[k]
                normalized_diff = (population[i][k] - population[j][k]) / (high - low)
                distance += normalized_diff^2
            end
            distance = sqrt(distance)
            total_distance += distance
            comparisons += 1
        end
    end
    
    return total_distance / comparisons
end

function calculate_diversity(population::Population{PermutationIndividual})
    n = length(population)
    if n < 2
        return 0.0
    end
    
    total_distance = 0.0
    comparisons = 0
    
    for i in 1:n-1
        for j in i+1:n
            # Number of positions with different elements
            distance = sum(population[i].genes .!= population[j].genes)
            total_distance += distance / length(population[i])
            comparisons += 1
        end
    end
    
    return total_distance / comparisons
end