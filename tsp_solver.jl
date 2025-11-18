"""
TSP Solver using Genetic Algorithm with Animation

This script solves the Traveling Salesman Problem using the genetic algorithm library
and creates an animated visualization showing the evolution of the best path.
"""

using Random
using Plots
using StatsBase
Random.seed!(42)

include("GeneticAlgorithms.jl")
using .GeneticAlgorithms

# TSP Problem Setup
struct TSPProblem
    cities::Vector{Tuple{Float64, Float64}}
    distance_matrix::Matrix{Float64}
    n_cities::Int
end

function create_tsp_problem(n_cities::Int = 100)
    println("Creating TSP problem with $n_cities cities...")
    
    # Generate random city coordinates between -1 and 1
    cities = [(2*rand() - 1, 2*rand() - 1) for _ in 1:n_cities]
    
    # Calculate distance matrix using Euclidean distance
    distance_matrix = zeros(Float64, n_cities, n_cities)
    
    for i in 1:n_cities
        for j in 1:n_cities
            if i != j
                x1, y1 = cities[i]
                x2, y2 = cities[j]
                # Euclidean distance: sqrt(a^2 + b^2)
                distance_matrix[i, j] = sqrt((x2 - x1)^2 + (y2 - y1)^2)
            end
        end
    end
    
    println("Cities generated and distance matrix calculated.")
    return TSPProblem(cities, distance_matrix, n_cities)
end

# TSP Fitness Function
function tsp_fitness(problem::TSPProblem)
    return function(tour::Vector{Int})
        total_distance = 0.0
        n = length(tour)
        
        # Calculate total tour distance
        for i in 1:n
            from_city = tour[i]
            to_city = tour[i % n + 1]  # Wrap around to first city
            total_distance += problem.distance_matrix[from_city, to_city]
        end
        
        # Return negative distance (we want to minimize distance, but GA maximizes fitness)
        return -total_distance
    end
end

# Visualization Functions
function plot_tsp_solution(problem::TSPProblem, tour::Vector{Int}, generation::Int, 
                          fitness_value::Float64; save_plot::Bool = false)
    
    # Extract city coordinates
    x_coords = [problem.cities[i][1] for i in 1:problem.n_cities]
    y_coords = [problem.cities[i][2] for i in 1:problem.n_cities]
    
    # Create the plot
    p = plot(size=(800, 600), dpi=100)
    
    # Plot all cities as points
    scatter!(x_coords, y_coords, 
             color=:blue, 
             markersize=4, 
             alpha=0.7,
             label="Cities",
             xlims=(-1.2, 1.2),
             ylims=(-1.2, 1.2))
    
    # Plot the tour path
    tour_x = [problem.cities[tour[i]][1] for i in 1:length(tour)]
    tour_y = [problem.cities[tour[i]][2] for i in 1:length(tour)]
    
    # Close the loop by adding the first city at the end
    push!(tour_x, tour_x[1])
    push!(tour_y, tour_y[1])
    
    plot!(tour_x, tour_y, 
          color=:red, 
          linewidth=2, 
          alpha=0.8,
          label="Best Tour")
    
    # Add title with generation and fitness info
    distance = -fitness_value
    title!("TSP Evolution - Generation $generation\\nTour Distance: $(round(distance, digits=3))")
    xlabel!("X Coordinate")
    ylabel!("Y Coordinate")
    
    return p
end

# Dedicated function for animation frames to avoid plot state issues
function plot_tour_map(problem::TSPProblem, tour::Vector{Int}, generation::Int, fitness_value::Float64)
    # Extract city coordinates
    x_coords = [problem.cities[i][1] for i in 1:problem.n_cities]
    y_coords = [problem.cities[i][2] for i in 1:problem.n_cities]
    
    # Create a completely fresh plot
    tour_plot = plot(size=(800, 600), dpi=100, legend=false)
    
    # Plot all cities as blue dots
    scatter!(tour_plot, x_coords, y_coords, 
             color=:blue, 
             markersize=6, 
             alpha=0.8,
             xlims=(-1.2, 1.2),
             ylims=(-1.2, 1.2))
    
    # Plot the tour path as red line
    tour_x = [problem.cities[tour[i]][1] for i in 1:length(tour)]
    tour_y = [problem.cities[tour[i]][2] for i in 1:length(tour)]
    
    # Close the loop
    push!(tour_x, tour_x[1])
    push!(tour_y, tour_y[1])
    
    plot!(tour_plot, tour_x, tour_y, 
          color=:red, 
          linewidth=2.5, 
          alpha=0.9)
    
    # Add clear title
    distance = -fitness_value
    title!(tour_plot, "Generation $generation - Distance: $(round(distance, digits=2))")
    xlabel!(tour_plot, "X Coordinate")
    ylabel!(tour_plot, "Y Coordinate")
    
    return tour_plot
end

function create_tsp_animation(problem::TSPProblem, max_generations::Int = 200)
    println("Starting TSP evolution with animation...")
    
    # Store data for animation - NOT plot objects
    best_tours = []
    fitness_history = []
    generation_numbers = []
    
    # Add initial random tour
    initial_tour = randperm(problem.n_cities)
    initial_fitness = tsp_fitness(problem)(initial_tour)
    push!(best_tours, copy(initial_tour))
    push!(fitness_history, initial_fitness)
    push!(generation_numbers, 0)
    println("  → Added initial random tour data (generation 0)")
    
    # Callback function to capture each generation
    function animation_callback(generation, population, stats)
        # Find the best individual in current generation
        fitnesses = [tsp_fitness(problem)(ind.genes) for ind in population]
        best_idx = argmax(fitnesses)
        best_tour = population[best_idx].genes
        best_fitness = fitnesses[best_idx]
        
        # Store data for every generation that we want to show
        if generation % 2 == 0 || generation == 1 || generation <= 20
            push!(best_tours, copy(best_tour))
            push!(fitness_history, best_fitness)
            push!(generation_numbers, generation)
            
            # Debug: print when we capture data
            if generation <= 10 || generation % 10 == 0
                println("  → Captured data for generation $generation")
            end
        end
        
        # Print progress
        if generation % 20 == 0 || generation == 1
            distance = -best_fitness
            println("Generation $generation: Best distance = $(round(distance, digits=4))")
        end
    end
    
    # Configure GA parameters for TSP
    config = GAConfig(
        population_size = 1000,
        max_generations = max_generations,
        crossover_rate = 0.8,
        mutation_rate = 0.2,
        elitism_count = 5
    )
    
    # Run genetic algorithm
    result = run_ga(
        PermutationIndividual, (problem.n_cities,),
        config,
        tsp_fitness(problem),
        TournamentSelection(5),      # Higher tournament size for TSP
        OrderCrossover(),            # Order crossover works well for TSP
        SwapMutation(0.2),          # Swap mutation for permutations
        callback = animation_callback,
        verbose = false
    )
    
    println("\\nEvolution completed!")
    println("Final best distance: $(round(-result.best_fitness, digits=4))")
    
    # Add final result to animation data
    push!(best_tours, copy(result.best_individual.genes))
    push!(fitness_history, result.best_fitness)
    push!(generation_numbers, max_generations)
    
    # Create fitness progression plot for static file
    all_generations = 1:length(fitness_history)
    distances = [-f for f in fitness_history]
    
    fitness_plot = plot(all_generations, distances,
                       xlabel="Generation",
                       ylabel="Tour Distance", 
                       title="TSP Fitness Evolution",
                       linewidth=2,
                       color=:blue,
                       size=(800, 400))
    
    # Save static plots
    println("Saving final tour plot...")
    final_static_plot = plot_tsp_solution(problem, result.best_individual.genes, 
                                         max_generations, result.best_fitness)
    savefig(final_static_plot, "tsp_final_solution.png")
    
    println("Saving fitness evolution plot...")
    savefig(fitness_plot, "tsp_fitness_evolution.png")
    
    return best_tours, generation_numbers, fitness_history, result
end

function create_and_save_tsp_animation(problem::TSPProblem, best_tours, generation_numbers, fitness_history, filename::String = "tsp_evolution.mp4")
    println("Creating video animation with $(length(best_tours)) frames...")
    
    # Create animation using @animate macro - this creates plots during the loop
    anim = @animate for i in 1:length(best_tours)
        tour = best_tours[i]
        generation = generation_numbers[i] 
        fitness = fitness_history[i]
        
        # Create fresh plot for each frame
        x_coords = [problem.cities[j][1] for j in 1:problem.n_cities]
        y_coords = [problem.cities[j][2] for j in 1:problem.n_cities]
        
        # Start with a clean plot
        p = plot(size=(800, 600), dpi=100, legend=false)
        
        # Plot cities as blue dots
        scatter!(p, x_coords, y_coords, 
                 color=:blue, 
                 markersize=6, 
                 alpha=0.8,
                 xlims=(-1.2, 1.2),
                 ylims=(-1.2, 1.2))
        
        # Plot tour path as red line
        tour_x = [problem.cities[tour[j]][1] for j in 1:length(tour)]
        tour_y = [problem.cities[tour[j]][2] for j in 1:length(tour)]
        
        # Close the loop
        push!(tour_x, tour_x[1])
        push!(tour_y, tour_y[1])
        
        plot!(p, tour_x, tour_y, 
              color=:red, 
              linewidth=2.5, 
              alpha=0.9)
        
        # Add title
        distance = -fitness
        title!(p, "Generation $generation - Distance: $(round(distance, digits=2))")
        xlabel!(p, "X Coordinate")
        ylabel!(p, "Y Coordinate")
        
        p  # Return the plot for this frame
    end
    
    println("Saving animation as $filename...")
    mp4(anim, filename, fps=8)  # 8 frames per second for smooth video
    
    println("Video animation saved successfully!")
end

# Main execution function
function solve_tsp_with_animation(n_cities::Int = 100, max_generations::Int = 200)
    println("="^60)
    println("TSP Solver with Genetic Algorithm Visualization")
    println("="^60)
    
    # Create TSP problem
    problem = create_tsp_problem(n_cities)
    
    # Create initial random tour for comparison
    initial_tour = randperm(n_cities)
    initial_fitness = tsp_fitness(problem)(initial_tour)
    initial_distance = -initial_fitness
    
    println("Initial random tour distance: $(round(initial_distance, digits=4))")
    
    # Create and save initial plot
    initial_plot = plot_tsp_solution(problem, initial_tour, 0, initial_fitness)
    savefig(initial_plot, "tsp_initial_tour.png")
    println("Initial tour plot saved as 'tsp_initial_tour.png'")
    
    # Run GA with animation
    best_tours, generation_numbers, fitness_history, result = create_tsp_animation(problem, max_generations)
    
    # Create and save animation
    create_and_save_tsp_animation(problem, best_tours, generation_numbers, fitness_history, "tsp_evolution.mp4")
    
    # Print summary
    final_distance = -result.best_fitness
    improvement = initial_distance - final_distance
    improvement_pct = (improvement / initial_distance) * 100
    
    println("\\n" * "="^60)
    println("RESULTS SUMMARY:")
    println("="^60)
    println("Cities: $n_cities")
    println("Generations: $max_generations")
    println("Initial distance: $(round(initial_distance, digits=4))")
    println("Final distance: $(round(final_distance, digits=4))")
    println("Improvement: $(round(improvement, digits=4)) ($(round(improvement_pct, digits=2))%)")
    println("\\nFiles created:")
    println("- tsp_initial_tour.png (starting random tour)")
    println("- tsp_final_solution.png (best solution found)")
    println("- tsp_fitness_evolution.png (fitness over generations)")
    println("- tsp_evolution.mp4 (animated video evolution)")
    
    return result, problem
end

# Run the TSP solver
if abspath(PROGRAM_FILE) == @__FILE__
    # You can change these parameters:
    N_CITIES = 50          # Number of cities (start smaller for faster animation)
    MAX_GENERATIONS = 150   # Number of generations
    
    solve_tsp_with_animation(N_CITIES, MAX_GENERATIONS)
end