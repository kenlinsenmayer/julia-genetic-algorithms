"""
Mutation operators for genetic algorithms.

This module provides various mutation strategies for different types
of individuals including binary, real-valued, and permutation representations.
"""

# Bit Flip Mutation for binary individuals
struct BitFlipMutation <: AbstractMutation
    mutation_rate::Float64
    
    BitFlipMutation(mutation_rate::Float64 = 0.01) = new(mutation_rate)
end

function mutate(op::BitFlipMutation, individual::BinaryIndividual)
    mutated_genes = copy(individual.genes)
    
    for i in 1:length(mutated_genes)
        if rand() < op.mutation_rate
            mutated_genes[i] = !mutated_genes[i]
        end
    end
    
    return BinaryIndividual(mutated_genes)
end

# Gaussian Mutation for real-valued individuals
struct GaussianMutation <: AbstractMutation
    mutation_rate::Float64
    sigma::Float64  # standard deviation
    
    GaussianMutation(mutation_rate::Float64 = 0.1, sigma::Float64 = 0.1) = new(mutation_rate, sigma)
end

function mutate(op::GaussianMutation, individual::RealIndividual)
    mutated_genes = copy(individual.genes)
    
    for i in 1:length(mutated_genes)
        if rand() < op.mutation_rate
            # Add Gaussian noise and clamp to bounds
            noise = randn() * op.sigma
            mutated_genes[i] += noise
            
            # Clamp to bounds
            low, high = individual.bounds[i]
            mutated_genes[i] = clamp(mutated_genes[i], low, high)
        end
    end
    
    return RealIndividual(mutated_genes, individual.bounds)
end

# Uniform Mutation for real-valued individuals
struct UniformMutation <: AbstractMutation
    mutation_rate::Float64
    
    UniformMutation(mutation_rate::Float64 = 0.1) = new(mutation_rate)
end

function mutate(op::UniformMutation, individual::RealIndividual)
    mutated_genes = copy(individual.genes)
    
    for i in 1:length(mutated_genes)
        if rand() < op.mutation_rate
            # Replace with random value within bounds
            low, high = individual.bounds[i]
            mutated_genes[i] = rand() * (high - low) + low
        end
    end
    
    return RealIndividual(mutated_genes, individual.bounds)
end

# Swap Mutation for permutation individuals
struct SwapMutation <: AbstractMutation
    mutation_rate::Float64
    
    SwapMutation(mutation_rate::Float64 = 0.1) = new(mutation_rate)
end

function mutate(op::SwapMutation, individual::PermutationIndividual)
    if rand() < op.mutation_rate
        mutated_genes = copy(individual.genes)
        n = length(mutated_genes)
        
        # Swap two random positions
        i, j = rand(1:n, 2)
        mutated_genes[i], mutated_genes[j] = mutated_genes[j], mutated_genes[i]
        
        return PermutationIndividual(mutated_genes)
    else
        return clone(individual)
    end
end

# Insertion Mutation for permutation individuals
struct InsertionMutation <: AbstractMutation
    mutation_rate::Float64
    
    InsertionMutation(mutation_rate::Float64 = 0.1) = new(mutation_rate)
end

function mutate(op::InsertionMutation, individual::PermutationIndividual)
    if rand() < op.mutation_rate
        mutated_genes = copy(individual.genes)
        n = length(mutated_genes)
        
        # Remove element from one position and insert at another
        from_pos = rand(1:n)
        to_pos = rand(1:n-1)
        if to_pos >= from_pos
            to_pos += 1
        end
        
        element = mutated_genes[from_pos]
        deleteat!(mutated_genes, from_pos)
        insert!(mutated_genes, to_pos, element)
        
        return PermutationIndividual(mutated_genes)
    else
        return clone(individual)
    end
end

# Inversion Mutation for permutation individuals
struct InversionMutation <: AbstractMutation
    mutation_rate::Float64
    
    InversionMutation(mutation_rate::Float64 = 0.1) = new(mutation_rate)
end

function mutate(op::InversionMutation, individual::PermutationIndividual)
    if rand() < op.mutation_rate
        mutated_genes = copy(individual.genes)
        n = length(mutated_genes)
        
        # Select two points and reverse the segment between them
        points = sort(rand(1:n, 2))
        start_pos, end_pos = points[1], points[2]
        
        reverse!(mutated_genes, start_pos, end_pos)
        
        return PermutationIndividual(mutated_genes)
    else
        return clone(individual)
    end
end

# Scramble Mutation for permutation individuals
struct ScrambleMutation <: AbstractMutation
    mutation_rate::Float64
    
    ScrambleMutation(mutation_rate::Float64 = 0.1) = new(mutation_rate)
end

function mutate(op::ScrambleMutation, individual::PermutationIndividual)
    if rand() < op.mutation_rate
        mutated_genes = copy(individual.genes)
        n = length(mutated_genes)
        
        # Select two points and scramble the segment between them
        points = sort(rand(1:n, 2))
        start_pos, end_pos = points[1], points[2]
        
        # Shuffle the segment
        segment = mutated_genes[start_pos:end_pos]
        shuffle!(segment)
        mutated_genes[start_pos:end_pos] = segment
        
        return PermutationIndividual(mutated_genes)
    else
        return clone(individual)
    end
end

# Adaptive Mutation - adjusts mutation rate based on diversity
struct AdaptiveMutation{T <: AbstractMutation} <: AbstractMutation
    base_mutation::T
    min_rate::Float64
    max_rate::Float64
    
    AdaptiveMutation(base_mutation::T, min_rate::Float64 = 0.001, max_rate::Float64 = 0.5) where T = 
        new{T}(base_mutation, min_rate, max_rate)
end

function mutate(op::AdaptiveMutation, individual::Individual, diversity::Float64 = 0.5)
    # Adjust mutation rate based on population diversity
    # Low diversity -> higher mutation rate
    adjusted_rate = op.max_rate - diversity * (op.max_rate - op.min_rate)
    
    # Create new mutation operator with adjusted rate
    if op.base_mutation isa BitFlipMutation
        adjusted_mutation = BitFlipMutation(adjusted_rate)
    elseif op.base_mutation isa GaussianMutation
        adjusted_mutation = GaussianMutation(adjusted_rate, op.base_mutation.sigma)
    elseif op.base_mutation isa UniformMutation
        adjusted_mutation = UniformMutation(adjusted_rate)
    elseif op.base_mutation isa SwapMutation
        adjusted_mutation = SwapMutation(adjusted_rate)
    elseif op.base_mutation isa InsertionMutation
        adjusted_mutation = InsertionMutation(adjusted_rate)
    elseif op.base_mutation isa InversionMutation
        adjusted_mutation = InversionMutation(adjusted_rate)
    elseif op.base_mutation isa ScrambleMutation
        adjusted_mutation = ScrambleMutation(adjusted_rate)
    else
        adjusted_mutation = op.base_mutation
    end
    
    return mutate(adjusted_mutation, individual)
end

# Fallback method for adaptive mutation without diversity parameter
mutate(op::AdaptiveMutation, individual::Individual) = mutate(op, individual, 0.5)

# Character Mutation for string individuals
struct CharacterMutation <: AbstractMutation
    mutation_rate::Float64
    
    CharacterMutation(mutation_rate::Float64 = 0.01) = new(mutation_rate)
end

function mutate(op::CharacterMutation, individual::StringIndividual)
    genes = collect(individual.genes)
    
    for i in 1:length(genes)
        if rand() < op.mutation_rate
            genes[i] = rand(individual.charset)
        end
    end
    
    return StringIndividual(String(genes), individual.charset)
end