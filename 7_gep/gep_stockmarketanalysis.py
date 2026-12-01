
import random

# Historical stock closing prices
prices = [100, 102, 101, 105, 108, 107,
          110, 115, 113, 118, 120, 125]

# Calculate momentum and trend
momentum = []
trend = []
actual = []

for i in range(2, len(prices)):
    momentum.append(prices[i-1] - prices[i-2])

    avg = sum(prices[i-2:i]) / 2
    trend.append(prices[i-1] - avg)

    actual.append(prices[i] - prices[i-1])


# Expression represented by chromosome [a, b, c]
def predict(chromosome, m, t):
    a, b, c = chromosome
    return a * m + b * t + c


# Calculate fitness (lower error is better)
def fitness(chromosome):
    error = 0

    for i in range(len(actual)):
        predicted = predict(
            chromosome, momentum[i], trend[i]
        )
        error += (predicted - actual[i]) ** 2

    return error / len(actual)


# Initialize population
population = [
    [random.uniform(-2, 2),
     random.uniform(-2, 2),
     random.uniform(-2, 2)]
    for _ in range(10)
]

# Evolution process
for generation in range(50):

    # Evaluate fitness
    population.sort(key=fitness)

    # Select best chromosomes
    best = population[:5]

    new_population = best.copy()

    while len(new_population) < 10:

        # Select parents
        p1, p2 = random.sample(best, 2)

        # Crossover
        child = [
            p1[0],
            p2[1],
            p1[2]
        ]

        # Mutation
        index = random.randint(0, 2)
        child[index] += random.uniform(-0.5, 0.5)

        new_population.append(child)

    population = new_population


# Best optimized expression
best = min(population, key=fitness)

print("Best Expression:")
print("Prediction =", best[0], "* Momentum +",
      best[1], "* Trend +", best[2])

print("Best Fitness:", fitness(best))

# Predict next price movement
m = prices[-1] - prices[-2]
t = prices[-1] - sum(prices[-2:]) / 2

change = predict(best, m, t)
next_price = prices[-1] + change

print("Last Stock Price:", prices[-1])
print("Predicted Price Change:", round(change, 2))
print("Estimated Next Price:", round(next_price, 2))
