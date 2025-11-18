"""
Crossover operators for genetic algorithms.

This module provides various crossover strategies for different types
of individuals including binary, real-valued, and permutation representations.
"""

# Single Point Crossover - works for binary and real individuals
struct SinglePointCrossover <: AbstractCrossover end

function crossover(::SinglePointCrossover, parent1::BinaryIndividual, parent2::BinaryIndividual)
    length(parent1) == length(parent2) || throw(ArgumentError("Parents must have same length"))
    
    crossover_point = rand(1:length(parent1)-1)
    
    child1_genes = BitVector(undef, length(parent1))
    child2_genes = BitVector(undef, length(parent1))
    
    child1_genes[1:crossover_point] = parent1.genes[1:crossover_point]
    child1_genes[crossover_point+1:end] = parent2.genes[crossover_point+1:end]
    
    child2_genes[1:crossover_point] = parent2.genes[1:crossover_point]
    child2_genes[crossover_point+1:end] = parent1.genes[crossover_point+1:end]
    
    return BinaryIndividual(child1_genes), BinaryIndividual(child2_genes)
end

function crossover(::SinglePointCrossover, parent1::RealIndividual, parent2::RealIndividual)
    length(parent1) == length(parent2) || throw(ArgumentError("Parents must have same length"))
    parent1.bounds == parent2.bounds || throw(ArgumentError("Parents must have same bounds"))
    
    crossover_point = rand(1:length(parent1)-1)
    
    child1_genes = vcat(parent1.genes[1:crossover_point], parent2.genes[crossover_point+1:end])
    child2_genes = vcat(parent2.genes[1:crossover_point], parent1.genes[crossover_point+1:end])
    
    return RealIndividual(child1_genes, parent1.bounds), RealIndividual(child2_genes, parent1.bounds)
end

# Two Point Crossover
struct TwoPointCrossover <: AbstractCrossover end

function crossover(::TwoPointCrossover, parent1::BinaryIndividual, parent2::BinaryIndividual)
    length(parent1) == length(parent2) || throw(ArgumentError("Parents must have same length"))
    
    points = sort(rand(1:length(parent1)-1, 2))
    point1, point2 = points[1], points[2]
    
    child1_genes = copy(parent1.genes)
    child2_genes = copy(parent2.genes)
    
    child1_genes[point1+1:point2] = parent2.genes[point1+1:point2]
    child2_genes[point1+1:point2] = parent1.genes[point1+1:point2]
    
    return BinaryIndividual(child1_genes), BinaryIndividual(child2_genes)
end

function crossover(::TwoPointCrossover, parent1::RealIndividual, parent2::RealIndividual)
    length(parent1) == length(parent2) || throw(ArgumentError("Parents must have same length"))
    parent1.bounds == parent2.bounds || throw(ArgumentError("Parents must have same bounds"))
    
    points = sort(rand(1:length(parent1)-1, 2))
    point1, point2 = points[1], points[2]
    
    child1_genes = copy(parent1.genes)
    child2_genes = copy(parent2.genes)
    
    child1_genes[point1+1:point2] = parent2.genes[point1+1:point2]
    child2_genes[point1+1:point2] = parent1.genes[point1+1:point2]
    
    return RealIndividual(child1_genes, parent1.bounds), RealIndividual(child2_genes, parent1.bounds)
end

# Uniform Crossover
struct UniformCrossover <: AbstractCrossover
    probability::Float64
    
    UniformCrossover(probability::Float64 = 0.5) = new(probability)
end

function crossover(op::UniformCrossover, parent1::BinaryIndividual, parent2::BinaryIndividual)
    length(parent1) == length(parent2) || throw(ArgumentError("Parents must have same length"))
    
    child1_genes = BitVector(undef, length(parent1))
    child2_genes = BitVector(undef, length(parent1))
    
    for i in 1:length(parent1)
        if rand() < op.probability
            child1_genes[i] = parent1.genes[i]
            child2_genes[i] = parent2.genes[i]
        else
            child1_genes[i] = parent2.genes[i]
            child2_genes[i] = parent1.genes[i]
        end
    end
    
    return BinaryIndividual(child1_genes), BinaryIndividual(child2_genes)
end

function crossover(op::UniformCrossover, parent1::RealIndividual, parent2::RealIndividual)
    length(parent1) == length(parent2) || throw(ArgumentError("Parents must have same length"))
    parent1.bounds == parent2.bounds || throw(ArgumentError("Parents must have same bounds"))
    
    child1_genes = Vector{Float64}(undef, length(parent1))
    child2_genes = Vector{Float64}(undef, length(parent1))
    
    for i in 1:length(parent1)
        if rand() < op.probability
            child1_genes[i] = parent1.genes[i]
            child2_genes[i] = parent2.genes[i]
        else
            child1_genes[i] = parent2.genes[i]
            child2_genes[i] = parent1.genes[i]
        end
    end
    
    return RealIndividual(child1_genes, parent1.bounds), RealIndividual(child2_genes, parent1.bounds)
end

# Order Crossover (OX) - for permutation individuals
struct OrderCrossover <: AbstractCrossover end

function crossover(::OrderCrossover, parent1::PermutationIndividual, parent2::PermutationIndividual)
    length(parent1) == length(parent2) || throw(ArgumentError("Parents must have same length"))
    
    n = length(parent1)
    points = sort(rand(1:n, 2))
    start_pos, end_pos = points[1], points[2]
    
    # Create children
    child1_genes = zeros(Int, n)
    child2_genes = zeros(Int, n)
    
    # Copy segments
    child1_genes[start_pos:end_pos] = parent1.genes[start_pos:end_pos]
    child2_genes[start_pos:end_pos] = parent2.genes[start_pos:end_pos]
    
    # Fill remaining positions with order from other parent
    fill_child!(child1_genes, parent2.genes, start_pos, end_pos)
    fill_child!(child2_genes, parent1.genes, start_pos, end_pos)
    
    return PermutationIndividual(child1_genes), PermutationIndividual(child2_genes)
end

function fill_child!(child::Vector{Int}, parent::Vector{Int}, start_pos::Int, end_pos::Int)
    n = length(child)
    used = Set(child[start_pos:end_pos])
    
    parent_idx = end_pos + 1
    child_idx = end_pos + 1
    
    while length(used) < n
        if parent_idx > n
            parent_idx = 1
        end
        if child_idx > n
            child_idx = 1
        end
        
        if parent[parent_idx] ∉ used
            child[child_idx] = parent[parent_idx]
            push!(used, parent[parent_idx])
            child_idx += 1
        end
        parent_idx += 1
    end
end

# Partially Mapped Crossover (PMX) - alternative for permutations
struct PMXCrossover <: AbstractCrossover end

function crossover(::PMXCrossover, parent1::PermutationIndividual, parent2::PermutationIndividual)
    length(parent1) == length(parent2) || throw(ArgumentError("Parents must have same length"))
    
    n = length(parent1)
    points = sort(rand(1:n, 2))
    start_pos, end_pos = points[1], points[2]
    
    child1_genes = copy(parent1.genes)
    child2_genes = copy(parent2.genes)
    
    # Swap segments
    child1_genes[start_pos:end_pos] = parent2.genes[start_pos:end_pos]
    child2_genes[start_pos:end_pos] = parent1.genes[start_pos:end_pos]
    
    # Resolve conflicts using mapping
    resolve_conflicts!(child1_genes, parent1.genes, parent2.genes, start_pos, end_pos)
    resolve_conflicts!(child2_genes, parent2.genes, parent1.genes, start_pos, end_pos)
    
    return PermutationIndividual(child1_genes), PermutationIndividual(child2_genes)
end

function resolve_conflicts!(child::Vector{Int}, parent1::Vector{Int}, parent2::Vector{Int}, 
                          start_pos::Int, end_pos::Int)
    for i in 1:length(child)
        if i < start_pos || i > end_pos
            value = child[i]
            while any(child[start_pos:end_pos] .== value)
                # Find where this value maps to in the swapped segment
                idx = findfirst(==(value), parent1[start_pos:end_pos]) + start_pos - 1
                value = parent2[idx]
            end
            child[i] = value
        end
    end
end

# String Crossover for string individuals
struct StringCrossover <: AbstractCrossover end

function crossover(::StringCrossover, parent1::StringIndividual, parent2::StringIndividual)
    len = length(parent1.genes)
    length(parent1.genes) == length(parent2.genes) || throw(ArgumentError("Parents must have same length"))
    
    if len <= 1
        return clone(parent1), clone(parent2)
    end
    
    crossover_point = rand(1:len-1)
    
    child1_genes = parent1.genes[1:crossover_point] * parent2.genes[crossover_point+1:end]
    child2_genes = parent2.genes[1:crossover_point] * parent1.genes[crossover_point+1:end]
    
    return (
        StringIndividual(child1_genes, parent1.charset),
        StringIndividual(child2_genes, parent2.charset)
    )
end