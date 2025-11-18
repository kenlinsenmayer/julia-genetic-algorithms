"""
Basic tests for the GeneticAlgorithms.jl library.

Run this file to validate that the library components work correctly.
"""

using Test
include("GeneticAlgorithms.jl")
using .GeneticAlgorithms

println("Running basic tests for GeneticAlgorithms.jl...")

@testset "Individual Types" begin
    # Test BinaryIndividual
    binary_ind = BinaryIndividual(10)
    @test length(binary_ind) == 10
    @test binary_ind.genes isa BitVector
    
    # Test RealIndividual
    bounds = [(0.0, 1.0), (-1.0, 1.0)]
    real_ind = RealIndividual(2, bounds)
    @test length(real_ind) == 2
    @test 0.0 <= real_ind[1] <= 1.0
    @test -1.0 <= real_ind[2] <= 1.0
    
    # Test PermutationIndividual
    perm_ind = PermutationIndividual(5)
    @test length(perm_ind) == 5
    @test sort(perm_ind.genes) == [1, 2, 3, 4, 5]
end

@testset "Selection Methods" begin
    # Create test population
    population = [BinaryIndividual(10) for _ in 1:20]
    fitnesses = rand(20)
    
    # Test TournamentSelection
    selected = GeneticAlgorithms.select(TournamentSelection(3), population, fitnesses, 10)
    @test length(selected) == 10
    @test all(ind -> ind isa BinaryIndividual, selected)
    
    # Test RouletteSelection
    selected = GeneticAlgorithms.select(RouletteSelection(false), population, fitnesses, 10)
    @test length(selected) == 10
    
    # Test RankSelection
    selected = GeneticAlgorithms.select(RankSelection(1.5), population, fitnesses, 10)
    @test length(selected) == 10
end

@testset "Crossover Operations" begin
    parent1 = BinaryIndividual(BitVector([1,0,1,0,1,0]))
    parent2 = BinaryIndividual(BitVector([0,1,0,1,0,1]))
    
    # Test SinglePointCrossover
    child1, child2 = GeneticAlgorithms.crossover(SinglePointCrossover(), parent1, parent2)
    @test length(child1) == 6
    @test length(child2) == 6
    
    # Test UniformCrossover
    child1, child2 = GeneticAlgorithms.crossover(UniformCrossover(0.5), parent1, parent2)
    @test length(child1) == 6
    @test length(child2) == 6
end

@testset "Mutation Operations" begin
    # Test BitFlipMutation
    individual = BinaryIndividual(BitVector([1,0,1,0,1,0]))
    mutated = GeneticAlgorithms.mutate(BitFlipMutation(1.0), individual)  # 100% mutation rate
    @test length(mutated) == 6
    
    # Test GaussianMutation
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    real_ind = RealIndividual([0.5, 0.5], bounds)
    mutated = GeneticAlgorithms.mutate(GaussianMutation(1.0, 0.1), real_ind)
    @test length(mutated) == 2
    @test 0.0 <= mutated[1] <= 1.0
    @test 0.0 <= mutated[2] <= 1.0
end

@testset "Evolution Process" begin
    # Simple fitness function
    simple_fitness(genes) = sum(genes)
    
    # Create small population
    population = [BinaryIndividual(5) for _ in 1:10]
    
    config = GAConfig(
        population_size = 10,
        max_generations = 5,
        crossover_rate = 0.8,
        mutation_rate = 0.1,
        elitism_count = 1
    )
    
    # Test one evolution step
    stats = GeneticAlgorithms.evolve!(population, config, simple_fitness,
                   TournamentSelection(2), SinglePointCrossover(), BitFlipMutation(0.1))
    
    @test haskey(stats, :max_fitness)
    @test haskey(stats, :min_fitness)
    @test haskey(stats, :mean_fitness)
    @test haskey(stats, :std_fitness)
    @test length(population) == 10
end

@testset "Full GA Run" begin
    # Test a complete GA run
    onemax_fitness(genes) = sum(genes)
    
    result = run_ga(
        BinaryIndividual, (10,),
        GAConfig(population_size=10, max_generations=5),
        onemax_fitness,
        TournamentSelection(2),
        SinglePointCrossover(),
        BitFlipMutation(0.1),
        verbose = false
    )
    
    @test result.best_individual isa BinaryIndividual
    @test result.best_fitness isa Real
    @test length(result.population) == 10
    @test length(result.history) <= 5
end

println("All tests passed! ✅")
println("The GeneticAlgorithms.jl library is working correctly.")