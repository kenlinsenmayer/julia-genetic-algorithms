# GeneticAlgorithms.jl

A flexible, functional genetic algorithm library for Julia that follows idiomatic Julia design principles.

## Features

- **Multiple Individual Types**: Binary, Real-valued, Permutation, and String representations
- **Various Selection Methods**: Tournament, Roulette Wheel, Rank-based, and Elitism
- **Diverse Crossover Operators**: Single-point, Two-point, Uniform, Order (OX), PMX, and String crossover
- **Comprehensive Mutation Strategies**: Bit-flip, Gaussian, Uniform, Swap, Insertion, Inversion, Scramble, and Character mutation
- **Functional Design**: Pure functions with immutable operations (where appropriate)
- **Type-safe**: Leverages Julia's type system for extensibility and performance
- **Configurable**: Easy-to-use configuration system with sensible defaults

## Design Philosophy

This library follows functional programming principles and Julia best practices:

1. **Abstract Types and Multiple Dispatch**: Uses Julia's type system for extensibility
2. **Pure Functions**: Most operations are pure functions that don't modify inputs
3. **Immutable Operations**: Genetic operations return new individuals rather than modifying existing ones
4. **Composable Design**: Mix and match different components easily
5. **Type Safety**: Compile-time guarantees about compatible operations

## Quick Start

```julia
include("GeneticAlgorithms.jl")
using .GeneticAlgorithms

# Define your fitness function
fitness_fn(genes) = sum(genes)  # Simple OneMax problem

# Configure the algorithm
config = GAConfig(
    population_size = 50,
    max_generations = 100,
    crossover_rate = 0.8,
    mutation_rate = 0.01
)

# Run the genetic algorithm
result = run_ga(
    BinaryIndividual, (100,),    # 100-bit binary individuals
    config,
    fitness_fn,
    TournamentSelection(3),      # Tournament selection with size 3
    SinglePointCrossover(),      # Single-point crossover
    BitFlipMutation(0.01)        # Bit-flip mutation with 1% rate
)

# Access results
println("Best fitness: $(result.best_fitness)")
println("Best individual: $(result.best_individual)")
```

## Individual Types

### BinaryIndividual
For binary optimization problems (e.g., OneMax, knapsack problems):
```julia
individual = BinaryIndividual(50)  # 50-bit individual
# or from existing bits
individual = BinaryIndividual([true, false, true, false])
```

### RealIndividual
For continuous optimization (e.g., function optimization):
```julia
bounds = [(-5.0, 5.0), (-10.0, 10.0)]  # Bounds for each dimension
individual = RealIndividual(2, bounds)
# or from existing values
individual = RealIndividual([1.5, -2.3], bounds)
```

### PermutationIndividual
For ordering problems (e.g., TSP, scheduling):
```julia
individual = PermutationIndividual(10)  # Random permutation of 1:10
# or from existing permutation
individual = PermutationIndividual([3, 1, 4, 2, 5])
```

### StringIndividual
For string matching and text evolution problems:
```julia
charset = vcat('a':'z', 'A':'Z', [' '])  # Define allowed characters
individual = StringIndividual(12, charset)  # Random 12-character string
# or from existing string
individual = StringIndividual("hello world", charset)
```

## Selection Methods

- **TournamentSelection(k)**: Tournament selection with tournament size k
- **RouletteSelection(minimize)**: Fitness-proportionate selection
- **RankSelection(pressure)**: Rank-based selection with selection pressure
- **ElitismSelection(count)**: Always select the best individuals

## Crossover Operators

### For Binary and Real Individuals:
- **SinglePointCrossover()**: Classic single-point crossover
- **TwoPointCrossover()**: Two-point crossover
- **UniformCrossover(prob)**: Uniform crossover with given probability

### For Permutation Individuals:
- **OrderCrossover()**: Order crossover (OX) preserving relative order
- **PMXCrossover()**: Partially mapped crossover

### For String Individuals:
- **StringCrossover()**: Single-point crossover for character strings

## Mutation Operators

### For Binary Individuals:
- **BitFlipMutation(rate)**: Flip bits with given probability

### For Real Individuals:
- **GaussianMutation(rate, sigma)**: Add Gaussian noise
- **UniformMutation(rate)**: Replace with random values within bounds

### For Permutation Individuals:
- **SwapMutation(rate)**: Swap two random positions
- **InsertionMutation(rate)**: Move element to different position
- **InversionMutation(rate)**: Reverse a subsequence
- **ScrambleMutation(rate)**: Shuffle a subsequence

### For String Individuals:
- **CharacterMutation(rate)**: Randomly change characters from the charset

## Configuration

The `GAConfig` struct allows you to customize algorithm parameters:

```julia
config = GAConfig(
    population_size = 100,      # Population size
    max_generations = 500,      # Maximum generations
    crossover_rate = 0.8,       # Probability of crossover
    mutation_rate = 0.1,        # Probability of mutation
    elitism_count = 2,          # Number of elite individuals to preserve
    selection_pressure = 1.5    # Selection pressure for rank selection
)
```

## Advanced Usage

### Custom Fitness Functions
Your fitness function should accept the genes and return a fitness value:
```julia
function my_fitness(genes)
    # Your evaluation logic here
    return fitness_value
end
```

### Using Callbacks
Monitor evolution progress with custom callbacks:
```julia
function my_callback(generation, population, stats)
    println("Generation $generation: Best = $(stats[:max_fitness])")
end

result = run_ga(
    BinaryIndividual, (50,),
    config, fitness_fn, selection, crossover, mutation,
    callback = my_callback
)
```

### Population Diversity Analysis
```julia
diversity = calculate_diversity(population)
println("Population diversity: $diversity")
```

## Examples

The `examples.jl` file contains comprehensive examples:
- Binary optimization (OneMax problem)
- Real-valued optimization (Sphere function)
- Permutation optimization (TSP-like problem)
- String matching (evolutionary text generation)
- Using callbacks for analysis
- Comparing different selection methods

Run examples:
```julia
include("examples.jl")           # Standard examples
include("string_matching_example.jl")  # String matching demo
```

## Testing

Run the test suite to verify installation:
```julia
include("test.jl")
```

## Extending the Library

The library is designed for easy extension:

### Adding New Individual Types
```julia
struct MyIndividual <: Individual
    # Your data structure
end

# Implement required interface
fitness(individual::MyIndividual, fitness_fn) = # your implementation
clone(individual::MyIndividual) = # your implementation
random_individual(::Type{MyIndividual}, args...) = # your implementation
```

### String Matching Example
```julia
# Target string to evolve
target = "I love julia"
charset = vcat('a':'z', 'A':'Z', [' '])

# Fitness function: count matching characters
string_fitness(genes) = sum(genes[i] == target[i] for i in 1:length(genes))

# Run evolution
result = run_ga(
    StringIndividual, (length(target), charset),
    GAConfig(population_size=100, max_generations=200),
    string_fitness,
    TournamentSelection(3),
    StringCrossover(),
    CharacterMutation(0.02)
)
```

### Adding New Operators
Similarly, implement the abstract interfaces for selection, crossover, or mutation operators.

## Performance Tips

1. Use appropriate individual types for your problem
2. Tune population size vs. generations trade-off
3. Adjust selection pressure based on problem difficulty
4. Consider elitism for faster convergence
5. Use type-stable fitness functions for better performance

## File Structure

```
GeneticAlgorithms.jl         # Main module file
types.jl                    # Abstract types and interfaces
individuals.jl              # Individual representations
selection.jl                # Selection methods
crossover.jl               # Crossover operators
mutation.jl                # Mutation operators
evolution.jl               # Main evolution engine
examples.jl                # Usage examples
string_matching_example.jl  # String matching demonstration
test.jl                    # Test suite
README.md                  # This file
```

## License

This library is designed for educational and research purposes. Feel free to modify and extend it for your needs.