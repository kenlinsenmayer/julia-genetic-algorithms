### This was the initial file created to prototype a genetic algorithm in Julia.
### It is kept here for reference purposes.

using Random

function indiv()
    return [rand(0:1) for _ in 1:1000]  # Example individual representation
end

function initialize()
    # Initialize a population of random individuals
    return [indiv() for _ in 1:100]
end


function evaluate(population)
    # Evaluate fitness of each individual in the population
    return [sum(individual) for individual in population]
end

function select(population)
    # take sorted population and return list of tuples to be crossed over
    # ie [(indiv1, indiv2), (indiv3, indiv4), ...]
    return [(population[i], population[i+1]) for i in 1:2:length(population)-1]
end

function crossover(pairs)
    offspring = Vector{Int64}[]
    for (parent1, parent2) in pairs
        point = rand(1:length(parent1))
        child1 = vcat(parent1[1:point], parent2[point+1:end])
        child2 = vcat(parent2[1:point], parent1[point+1:end])
        push!(offspring, child1)
        push!(offspring, child2)
    end
    return offspring
end

function mutate!(population; mutation_rate=0.05)
    for individual in population
        if rand() < mutation_rate
            # shuffle all the genes in the indiv
            shuffle!(individual)
        end
    end
    return population
end

function evolve(population, max_fitness)
    generation = 0
    while true
        fitnesses = evaluate(population)
        if maximum(fitnesses) >= max_fitness
            println("Reached max fitness of $max_fitness at generation $generation")
            break
        end
        population = population[sortperm(fitnesses, rev=true)] |>
            select |>
            crossover |>
            mutate!
     
        generation += 1
        # println("Generation $generation: Max Fitness = $(maximum(fitnesses))")
    end
    return population
end

function run() 
    println("Running genetic algorithm...")
    # Implementation of the genetic algorithm goes here
    population = initialize()
    evolve(population, 1000)
end

@time run()