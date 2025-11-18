"""
Abstract types and core data structures for the genetic algorithm library.

This module defines the fundamental types and interfaces that enable
a flexible, extensible genetic algorithm framework.
"""

# Core abstract types for the GA framework
abstract type Individual end
abstract type AbstractSelection end
abstract type AbstractCrossover end
abstract type AbstractMutation end
abstract type AbstractFitnessFunction end

# Type aliases for clarity
const Population{T <: Individual} = Vector{T}
const Fitness = Real

"""
    GAConfig

Configuration structure for genetic algorithm parameters.
Follows Julia convention of using structs for configuration.
"""
struct GAConfig
    population_size::Int
    max_generations::Int
    crossover_rate::Float64
    mutation_rate::Float64
    elitism_count::Int
    selection_pressure::Float64
    
    function GAConfig(;
        population_size = 100,
        max_generations = 1000,
        crossover_rate = 0.8,
        mutation_rate = 0.1,
        elitism_count = 2,
        selection_pressure = 1.5
    )
        new(population_size, max_generations, crossover_rate, 
            mutation_rate, elitism_count, selection_pressure)
    end
end

"""
    FitnessResult

Container for fitness evaluation results including the fitness value
and optional metadata.
"""
struct FitnessResult
    fitness::Fitness
    metadata::Dict{Symbol, Any}
    
    FitnessResult(fitness) = new(fitness, Dict{Symbol, Any}())
    FitnessResult(fitness, metadata) = new(fitness, metadata)
end

# Core interface functions (to be implemented by concrete types)

"""
    fitness(individual::Individual, fitness_fn)

Evaluate the fitness of an individual using the provided fitness function.
"""
function fitness end

"""
    clone(individual::Individual) -> Individual

Create a copy of an individual for genetic operations.
"""
function clone end

"""
    random_individual(::Type{T}) where T <: Individual -> T

Generate a random individual of the specified type.
"""
function random_individual end

# Selection interface
"""
    select(selection::AbstractSelection, population, fitnesses, n) -> Vector{Individual}

Select n individuals from the population based on their fitnesses.
"""
function select end

# Crossover interface
"""
    crossover(crossover_op::AbstractCrossover, parent1, parent2) -> Tuple{Individual, Individual}

Perform crossover between two parents to produce two offspring.
"""
function crossover end

# Mutation interface
"""
    mutate(mutation_op::AbstractMutation, individual) -> Individual

Apply mutation to an individual, returning the mutated individual.
"""
function mutate end