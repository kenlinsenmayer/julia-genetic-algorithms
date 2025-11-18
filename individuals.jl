"""
Individual representations for different problem types.

This module provides concrete implementations of individuals for
binary, real-valued, and permutation-based problems.
"""

# Binary Individual for binary optimization problems
struct BinaryIndividual <: Individual
    genes::BitVector
    
    BinaryIndividual(genes::BitVector) = new(genes)
    BinaryIndividual(genes::Vector{Bool}) = new(BitVector(genes))
    BinaryIndividual(length::Int) = new(BitVector(rand(Bool, length)))
end

# Real-valued Individual for continuous optimization
struct RealIndividual <: Individual
    genes::Vector{Float64}
    bounds::Vector{Tuple{Float64, Float64}}
    
    function RealIndividual(genes::Vector{Float64}, bounds::Vector{Tuple{Float64, Float64}})
        length(genes) == length(bounds) || throw(ArgumentError("Genes and bounds must have same length"))
        new(genes, bounds)
    end
    
    function RealIndividual(n::Int, bounds::Vector{Tuple{Float64, Float64}})
        n == length(bounds) || throw(ArgumentError("Length and bounds must match"))
        genes = [rand() * (high - low) + low for (low, high) in bounds]
        new(genes, bounds)
    end
end

# Permutation Individual for ordering problems (TSP, scheduling, etc.)
struct PermutationIndividual <: Individual
    genes::Vector{Int}
    
    function PermutationIndividual(genes::Vector{Int})
        # Validate that it's a proper permutation
        sort(genes) == 1:length(genes) || throw(ArgumentError("Must be a valid permutation"))
        new(genes)
    end
    
    function PermutationIndividual(length::Int)
        new(randperm(length))
    end
end

# String Individual for string matching problems
struct StringIndividual <: Individual
    genes::String
    charset::Vector{Char}
    
    function StringIndividual(genes::String, charset::Vector{Char})
        new(genes, charset)
    end
    
    function StringIndividual(target_length::Int, charset::Vector{Char})
        genes = String(rand(charset, target_length))
        new(genes, charset)
    end
end

# Interface implementations for BinaryIndividual
fitness(individual::BinaryIndividual, fitness_fn) = fitness_fn(individual.genes)
clone(individual::BinaryIndividual) = BinaryIndividual(copy(individual.genes))
random_individual(::Type{BinaryIndividual}, n::Int) = BinaryIndividual(n)

# Interface implementations for RealIndividual
fitness(individual::RealIndividual, fitness_fn) = fitness_fn(individual.genes)
clone(individual::RealIndividual) = RealIndividual(copy(individual.genes), copy(individual.bounds))
random_individual(::Type{RealIndividual}, n::Int, bounds::Vector{Tuple{Float64, Float64}}) = 
    RealIndividual(n, bounds)

# Interface implementations for PermutationIndividual
fitness(individual::PermutationIndividual, fitness_fn) = fitness_fn(individual.genes)
clone(individual::PermutationIndividual) = PermutationIndividual(copy(individual.genes))
random_individual(::Type{PermutationIndividual}, n::Int) = PermutationIndividual(n)

# Interface implementations for StringIndividual
fitness(individual::StringIndividual, fitness_fn) = fitness_fn(individual.genes)
clone(individual::StringIndividual) = StringIndividual(individual.genes, copy(individual.charset))
random_individual(::Type{StringIndividual}, target_length::Int, charset::Vector{Char}) = 
    StringIndividual(target_length, charset)

# Utility functions
Base.length(individual::BinaryIndividual) = length(individual.genes)
Base.length(individual::RealIndividual) = length(individual.genes)
Base.length(individual::PermutationIndividual) = length(individual.genes)

Base.getindex(individual::BinaryIndividual, i) = individual.genes[i]
Base.getindex(individual::RealIndividual, i) = individual.genes[i]
Base.getindex(individual::PermutationIndividual, i) = individual.genes[i]

Base.setindex!(individual::BinaryIndividual, val, i) = individual.genes[i] = val
Base.setindex!(individual::RealIndividual, val, i) = individual.genes[i] = val
Base.setindex!(individual::PermutationIndividual, val, i) = individual.genes[i] = val

# Pretty printing
Base.show(io::IO, individual::BinaryIndividual) = 
    print(io, "BinaryIndividual($(length(individual)) bits)")
Base.show(io::IO, individual::RealIndividual) = 
    print(io, "RealIndividual($(length(individual)) reals)")
Base.show(io::IO, individual::PermutationIndividual) = 
    print(io, "PermutationIndividual($(length(individual)) items)")
Base.show(io::IO, individual::StringIndividual) = 
    print(io, "StringIndividual(\"$(individual.genes)\")")

# Additional utility functions for StringIndividual
Base.length(individual::StringIndividual) = length(individual.genes)
Base.getindex(individual::StringIndividual, i) = individual.genes[i]