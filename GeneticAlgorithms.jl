"""
GeneticAlgorithms.jl - A functional genetic algorithm library for Julia

This module provides a flexible, functional approach to genetic algorithms
with support for different individual representations, selection methods,
crossover operators, and mutation strategies.
"""
module GeneticAlgorithms

using Random
using Statistics

# Export main types and interfaces
export Individual, Population, GAConfig
export AbstractSelection, AbstractCrossover, AbstractMutation
export AbstractFitnessFunction

# Export concrete implementations
export BinaryIndividual, RealIndividual, PermutationIndividual, StringIndividual
export TournamentSelection, RouletteSelection, RankSelection
export SinglePointCrossover, TwoPointCrossover, UniformCrossover
export OrderCrossover, PMXCrossover, StringCrossover
export BitFlipMutation, GaussianMutation, SwapMutation
export UniformMutation, InsertionMutation, InversionMutation, ScrambleMutation
export CharacterMutation

# Export main functions
export initialize_population, evaluate_fitness, select_parents
export crossover, mutate, evolve!, run_ga, calculate_diversity

# Include all submodules
include("types.jl")
include("individuals.jl")
include("selection.jl")
include("crossover.jl")
include("mutation.jl")
include("evolution.jl")

end # module