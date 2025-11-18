"""
Selection methods for genetic algorithms.

This module provides various selection strategies including tournament,
roulette wheel, and rank-based selection.
"""

# Tournament Selection
struct TournamentSelection <: AbstractSelection
    tournament_size::Int
    
    TournamentSelection(tournament_size::Int = 3) = new(tournament_size)
end

function select(selection::TournamentSelection, population::Population, fitnesses::Vector{<:Real}, n::Int)
    selected = similar(population, n)
    
    for i in 1:n
        # Tournament selection
        tournament_indices = rand(1:length(population), selection.tournament_size)
        tournament_fitnesses = fitnesses[tournament_indices]
        winner_idx = tournament_indices[argmax(tournament_fitnesses)]
        selected[i] = clone(population[winner_idx])
    end
    
    return selected
end

# Roulette Wheel Selection (Fitness Proportionate)
struct RouletteSelection <: AbstractSelection
    minimize::Bool  # true if minimizing fitness, false if maximizing
    
    RouletteSelection(minimize::Bool = false) = new(minimize)
end

function select(selection::RouletteSelection, population::Population, fitnesses::Vector{<:Real}, n::Int)
    # Handle minimization by converting to maximization
    adjusted_fitnesses = if selection.minimize
        max_fitness = maximum(fitnesses)
        [max_fitness - f + 1e-10 for f in fitnesses]  # Add small constant to avoid zero
    else
        # Ensure non-negative fitnesses
        min_fitness = minimum(fitnesses)
        if min_fitness < 0
            [f - min_fitness + 1e-10 for f in fitnesses]
        else
            fitnesses
        end
    end
    
    # Calculate selection probabilities
    total_fitness = sum(adjusted_fitnesses)
    probabilities = adjusted_fitnesses ./ total_fitness
    cumulative_probs = cumsum(probabilities)
    
    selected = similar(population, n)
    
    for i in 1:n
        r = rand()
        # Find first index where cumulative probability >= r
        idx = findfirst(p -> p >= r, cumulative_probs)
        selected[i] = clone(population[idx])
    end
    
    return selected
end

# Rank-based Selection
struct RankSelection <: AbstractSelection
    selection_pressure::Float64  # typically 1.5 to 2.0
    
    RankSelection(selection_pressure::Float64 = 1.5) = new(selection_pressure)
end

function select(selection::RankSelection, population::Population, fitnesses::Vector{<:Real}, n::Int)
    # Sort population by fitness (best to worst)
    sorted_indices = sortperm(fitnesses, rev=true)
    pop_size = length(population)
    
    # Calculate rank-based probabilities
    probabilities = Vector{Float64}(undef, pop_size)
    for rank in 1:pop_size
        probabilities[rank] = (2 - selection.selection_pressure) / pop_size + 
                             (2 * rank * (selection.selection_pressure - 1)) / (pop_size * (pop_size - 1))
    end
    
    cumulative_probs = cumsum(probabilities)
    selected = similar(population, n)
    
    for i in 1:n
        r = rand()
        rank = findfirst(p -> p >= r, cumulative_probs)
        idx = sorted_indices[rank]
        selected[i] = clone(population[idx])
    end
    
    return selected
end

# Elitism selection - always select the best individuals
struct ElitismSelection <: AbstractSelection
    elite_count::Int
    
    ElitismSelection(elite_count::Int = 1) = new(elite_count)
end

function select(selection::ElitismSelection, population::Population, fitnesses::Vector{<:Real}, n::Int)
    # Sort by fitness (best first)
    sorted_indices = sortperm(fitnesses, rev=true)
    selected = similar(population, min(n, selection.elite_count))
    
    for i in 1:length(selected)
        selected[i] = clone(population[sorted_indices[i]])
    end
    
    return selected
end

# Utility function to combine selection methods
function select_parents(selection_method::AbstractSelection, population::Population, 
                       fitnesses::Vector{<:Real}, num_pairs::Int)
    parents = select(selection_method, population, fitnesses, num_pairs * 2)
    return [(parents[2i-1], parents[2i]) for i in 1:num_pairs]
end