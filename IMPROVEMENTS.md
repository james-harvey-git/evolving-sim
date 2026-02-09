# Simulation Improvements for Complex Emergent Behavior

This document outlines recommendations for extending the simulation to encourage longer-running stable ecosystems and more complex emergent behaviors.

## Table of Contents
1. [Ecosystem Balance Improvements](#ecosystem-balance-improvements)
2. [Neural Network Enhancements](#neural-network-enhancements)
3. [Environmental Complexity](#environmental-complexity)
4. [Social Mechanics](#social-mechanics)
5. [Evolutionary Pressure Tuning](#evolutionary-pressure-tuning)
6. [Monitoring & Analysis Tools](#monitoring-and-analysis-tools)
7. [Parameter Recommendations](#parameter-recommendations)

---

## 1. Ecosystem Balance Improvements

### Problem: Boom-Bust Cycles Leading to Extinction

The current simulation often experiences rapid population swings that lead to extinction. Here are mechanisms to create more stable dynamics:

### A. Carrying Capacity Mechanics

```python
# Soft population caps that increase energy costs at high densities
def calculate_density_penalty(entity_count, world_area, base_cost):
    density = entity_count / world_area
    optimal_density = 0.001  # entities per square unit
    
    if density > optimal_density:
        penalty_factor = 1.0 + (density / optimal_density - 1.0) * 0.5
        return base_cost * penalty_factor
    return base_cost
```

### B. Resource Regeneration Rate Scaling

Plants should regenerate faster when populations are low:

```python
def calculate_plant_spawn_rate(plant_count, prey_count, base_rate):
    # Increase spawn rate when plants are being consumed heavily
    if plant_count < 100:
        return base_rate * 3.0
    elif plant_count < 300:
        return base_rate * 1.5
    return base_rate
```

### C. Prey Refuge Zones

Create areas where predators have reduced effectiveness:

```python
def is_in_refuge(x, y, refuges):
    for rx, ry, radius in refuges:
        if (x - rx)**2 + (y - ry)**2 < radius**2:
            return True
    return False

# In collision handling:
if is_in_refuge(prey_x, prey_y, refuges):
    escape_chance *= 1.5  # 50% better escape in refuges
```

---

## 2. Neural Network Enhancements

### A. Add Recurrent Connections (Memory)

Allow creatures to have short-term memory by adding recurrent connections:

```python
class RecurrentNeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, memory_size=4):
        self.memory = np.zeros(memory_size)
        # Include memory in inputs
        self.effective_input_size = input_size + memory_size
        # ... standard NN init ...
    
    def forward(self, inputs):
        # Concatenate inputs with memory
        full_input = np.concatenate([inputs, self.memory])
        output = self._forward(full_input)
        
        # Update memory with some hidden activations
        self.memory = self.hidden_activations[:self.memory_size] * 0.9
        
        return output
```

### B. Neuroevolution of Augmenting Topologies (NEAT)

Implement proper NEAT for more sophisticated topology evolution:

```python
class NEATGenome:
    def __init__(self):
        self.nodes = {}  # node_id -> (type, activation)
        self.connections = {}  # (from, to) -> (weight, enabled, innovation)
        self.innovation_counter = 0
    
    def add_node_mutation(self):
        # Split an existing connection with a new node
        conn = random.choice([c for c in self.connections if c.enabled])
        conn.enabled = False
        
        new_node_id = max(self.nodes.keys()) + 1
        self.nodes[new_node_id] = ('hidden', 'tanh')
        
        # Add two new connections
        self.connections[(conn.from_node, new_node_id)] = (1.0, True, self.innovation_counter)
        self.innovation_counter += 1
        self.connections[(new_node_id, conn.to_node)] = (conn.weight, True, self.innovation_counter)
        self.innovation_counter += 1
    
    def add_connection_mutation(self):
        # Add a new connection between existing nodes
        # ... implementation ...
```

### C. Species-Based Fitness Sharing

Protect innovation by grouping similar genomes into species:

```python
def calculate_compatibility(genome1, genome2):
    # Count matching, disjoint, and excess genes
    matching = 0
    disjoint = 0
    excess = 0
    weight_diff = 0.0
    
    # ... calculate metrics ...
    
    return c1 * excess + c2 * disjoint + c3 * weight_diff

def assign_species(population, species_list, threshold=3.0):
    for genome in population:
        placed = False
        for species in species_list:
            if calculate_compatibility(genome, species.representative) < threshold:
                species.add(genome)
                placed = True
                break
        
        if not placed:
            new_species = Species(genome)
            species_list.append(new_species)
```

---

## 3. Environmental Complexity

### A. Day/Night Cycles

Create temporal variations that favor different strategies:

```python
def get_time_of_day(sim_time, day_length=2000):
    return (sim_time % day_length) / day_length

def apply_time_modifiers(sim_time):
    time_of_day = get_time_of_day(sim_time)
    
    # Night time (0.75 to 0.25, wrapping)
    is_night = time_of_day > 0.75 or time_of_day < 0.25
    
    if is_night:
        # Reduced vision range at night
        vision_modifier = 0.5
        # Predators are slower (can't see prey as well)
        predator_speed_modifier = 0.7
        # Prey have advantage
        prey_speed_modifier = 1.0
    else:
        vision_modifier = 1.0
        predator_speed_modifier = 1.0
        prey_speed_modifier = 1.0
    
    return vision_modifier, predator_speed_modifier, prey_speed_modifier
```

### B. Seasonal Resource Variation

```python
def get_season(sim_time, year_length=10000):
    season_progress = (sim_time % year_length) / year_length
    
    # Spring: 0.0-0.25, Summer: 0.25-0.5, Autumn: 0.5-0.75, Winter: 0.75-1.0
    if season_progress < 0.25:
        return 'spring', {'plant_growth': 1.5, 'plant_spawn': 2.0}
    elif season_progress < 0.5:
        return 'summer', {'plant_growth': 1.0, 'plant_spawn': 1.0}
    elif season_progress < 0.75:
        return 'autumn', {'plant_growth': 0.5, 'plant_spawn': 0.5}
    else:
        return 'winter', {'plant_growth': 0.1, 'plant_spawn': 0.1}
```

### C. Terrain Features

Add obstacles and terrain that affect movement:

```python
class Terrain:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.obstacles = []  # List of (x, y, radius) for rocks/water
        self.grass_patches = []  # Areas where plants grow faster
        self.slow_zones = []  # Mud/water that slows movement
    
    def get_movement_multiplier(self, x, y):
        for sx, sy, radius in self.slow_zones:
            if (x - sx)**2 + (y - sy)**2 < radius**2:
                return 0.5
        return 1.0
    
    def get_plant_growth_multiplier(self, x, y):
        for gx, gy, radius in self.grass_patches:
            if (x - gx)**2 + (y - gy)**2 < radius**2:
                return 2.0
        return 1.0
```

---

## 4. Social Mechanics

### A. Herding Behavior Input

Add a neural network input for nearby allies:

```python
def get_social_inputs(entity_idx, nearby, entity_data):
    ally_count = 0
    ally_center_x = 0
    ally_center_y = 0
    enemy_count = 0
    
    my_type = entity_data.type[entity_idx]
    my_x = entity_data.x[entity_idx]
    my_y = entity_data.y[entity_idx]
    
    for other_idx in nearby:
        if other_idx == entity_idx:
            continue
        
        other_type = entity_data.type[other_idx]
        
        if other_type == my_type:
            ally_count += 1
            ally_center_x += entity_data.x[other_idx]
            ally_center_y += entity_data.y[other_idx]
        elif (my_type == PREY and other_type == PREDATOR) or \
             (my_type == PREDATOR and other_type == PREY):
            enemy_count += 1
    
    if ally_count > 0:
        ally_center_x /= ally_count
        ally_center_y /= ally_count
        # Direction to ally center
        dx = ally_center_x - my_x
        dy = ally_center_y - my_y
        dist = np.sqrt(dx*dx + dy*dy)
        if dist > 0:
            dx /= dist
            dy /= dist
    else:
        dx, dy = 0, 0
    
    return [
        ally_count / 10.0,  # Normalized ally count
        dx,  # Direction to allies
        dy,
        enemy_count / 5.0  # Normalized enemy count
    ]
```

### B. Food Sharing (Scavenging Priority)

Implement a dominance hierarchy based on fitness:

```python
def resolve_food_competition(predators_near_food, entity_data):
    if len(predators_near_food) <= 1:
        return predators_near_food[0] if predators_near_food else None
    
    # Winner is determined by health/energy (dominance)
    best_idx = None
    best_score = -1
    
    for pred_idx in predators_near_food:
        score = entity_data.health[pred_idx] + entity_data.energy[pred_idx]
        if score > best_score:
            best_score = score
            best_idx = pred_idx
    
    return best_idx
```

---

## 5. Evolutionary Pressure Tuning

### A. Fitness-Based Reproduction

Instead of random reproduction chance, use fitness scores:

```python
def calculate_fitness(entity_idx, entity_data, sim_time):
    age = entity_data.age[entity_idx]
    energy = entity_data.energy[entity_idx]
    health = entity_data.health[entity_idx]
    
    # Fitness components
    survival_score = age / 1000.0  # Reward longevity
    energy_score = energy / 100.0
    health_score = health / 100.0
    
    return survival_score * 0.4 + energy_score * 0.3 + health_score * 0.3

def should_reproduce(entity_idx, entity_data, sim_time, base_chance):
    fitness = calculate_fitness(entity_idx, entity_data, sim_time)
    # Higher fitness = higher reproduction chance
    adjusted_chance = base_chance * (0.5 + fitness)
    return np.random.random() < adjusted_chance
```

### B. Age-Based Death

Add natural death to prevent eternal lineages from dominating:

```python
def check_natural_death(entity_idx, entity_data, max_age=5000):
    age = entity_data.age[entity_idx]
    
    if age > max_age * 0.7:
        # Increasing death chance after 70% of max age
        death_chance = (age - max_age * 0.7) / (max_age * 0.3) * 0.1
        if np.random.random() < death_chance:
            return True
    
    return False
```

### C. Mutation Rate Adaptation

Higher mutation rates when population is struggling:

```python
def get_adaptive_mutation_rate(population_count, target_population, base_rate):
    ratio = population_count / target_population
    
    if ratio < 0.3:
        # Population crash - increase mutation to find solutions
        return base_rate * 2.0
    elif ratio < 0.7:
        return base_rate * 1.5
    elif ratio > 1.5:
        # Overpopulation - reduce mutation to preserve good genes
        return base_rate * 0.7
    
    return base_rate
```

---

## 6. Monitoring & Analysis Tools

### A. Genome Diversity Tracking

```python
class DiversityTracker:
    def __init__(self):
        self.history = []
    
    def calculate_diversity(self, population_brains):
        if len(population_brains) < 2:
            return 0.0
        
        # Calculate average pairwise distance
        total_distance = 0
        count = 0
        
        for i in range(len(population_brains)):
            for j in range(i+1, len(population_brains)):
                distance = self.genome_distance(
                    population_brains[i], 
                    population_brains[j]
                )
                total_distance += distance
                count += 1
        
        return total_distance / count if count > 0 else 0.0
    
    def genome_distance(self, brain1, brain2):
        # Sum of squared weight differences
        diff1 = np.sum((brain1.weights1 - brain2.weights1)**2)
        diff2 = np.sum((brain1.weights2 - brain2.weights2)**2)
        return np.sqrt(diff1 + diff2)
```

### B. Behavior Classification

```python
class BehaviorAnalyzer:
    def classify_behavior(self, entity_idx, entity_data, history_length=100):
        # Analyze recent movement patterns
        recent_positions = entity_data.position_history[entity_idx][-history_length:]
        recent_actions = entity_data.action_history[entity_idx][-history_length:]
        
        # Calculate metrics
        total_distance = self.calculate_total_distance(recent_positions)
        direction_changes = self.count_direction_changes(recent_positions)
        average_speed = total_distance / history_length
        
        # Classify
        if average_speed < 0.5:
            return 'stationary'  # Potentially scavenging strategy
        elif direction_changes > history_length * 0.3:
            return 'erratic'  # Random or confused
        elif direction_changes < history_length * 0.1:
            return 'directed'  # Moving with purpose
        else:
            return 'exploring'
```

### C. Lineage Tracking

```python
class LineageTracker:
    def __init__(self):
        self.lineages = {}  # lineage_id -> {members, founder_genome, stats}
        self.entity_lineage = {}  # entity_id -> lineage_id
        self.next_lineage_id = 0
    
    def register_birth(self, child_id, parent_id, genome):
        if parent_id is None:
            # Founding member
            lineage_id = self.next_lineage_id
            self.next_lineage_id += 1
            self.lineages[lineage_id] = {
                'founder_genome': genome.copy(),
                'total_members': 1,
                'max_generation': 0,
                'founding_time': sim_time
            }
        else:
            lineage_id = self.entity_lineage[parent_id]
            self.lineages[lineage_id]['total_members'] += 1
        
        self.entity_lineage[child_id] = lineage_id
    
    def get_dominant_lineages(self, population, top_n=5):
        lineage_counts = {}
        for entity_id in population:
            if entity_id in self.entity_lineage:
                lid = self.entity_lineage[entity_id]
                lineage_counts[lid] = lineage_counts.get(lid, 0) + 1
        
        sorted_lineages = sorted(lineage_counts.items(), key=lambda x: x[1], reverse=True)
        return sorted_lineages[:top_n]
```

---

## 7. Parameter Recommendations

### For Longer Simulations

| Parameter | Default | Recommended | Reason |
|-----------|---------|-------------|--------|
| `prey_defense_base` | 0.4 | 0.3 | Lower gives predators more success |
| `prey_defense_per_ally` | 0.2 | 0.25 | Rewards grouping behavior |
| `plant_spread_chance` | 0.02 | 0.03 | Faster resource regeneration |
| `random_plant_spawn_chance` | 0.1 | 0.15 | Prevents resource depletion |
| `reproduction_threshold` | 60 | 70 | Prevents population explosions |
| `reproduction_cost` | 30 | 40 | Makes reproduction more costly |
| `base_energy_cost` | 0.02 | 0.015 | Easier survival during scarcity |
| `speed_energy_cost` | 0.12 | 0.15 | Stronger selection for efficiency |

### For More Complex Behaviors

| Parameter | Default | Recommended | Reason |
|-----------|---------|-------------|--------|
| `world_size` | 2000 | 4000 | More space for niche development |
| `initial_prey` | 400 | 800 | More genetic diversity |
| `initial_predators` | 100 | 200 | More varied hunting strategies |
| `mutation_rate` | 0.1 | 0.15 | Faster adaptation |
| `vision_range` | 80-100 | 120-150 | More environmental awareness |
| `nn_hidden_size` | 16 | 24 | More complex decision making |

### For Specific Emergent Behaviors

**Herding in Prey:**
- Increase `prey_defense_per_ally` to 0.3
- Add social inputs to neural network
- Decrease individual prey speed slightly

**Pack Hunting in Predators:**
- Add food sharing mechanics
- Increase predator vision range
- Add ally detection inputs

**Territorial Behavior:**
- Implement spatial memory
- Add "home range" tracking
- Reward staying in familiar areas

---

## Implementation Priority

1. **High Priority (Stability)**
   - Carrying capacity mechanics
   - Adaptive plant spawning
   - Age-based natural death

2. **Medium Priority (Complexity)**
   - Day/night cycles
   - Social behavior inputs
   - Recurrent neural networks

3. **Low Priority (Analysis)**
   - Lineage tracking
   - Behavior classification
   - Genome diversity metrics

---

## Conclusion

These improvements should help create a more stable ecosystem that can run for extended periods while developing increasingly complex emergent behaviors. The key is balancing selective pressures to avoid both extinction and stagnation, while providing enough environmental complexity to reward sophisticated strategies.

Start with the high-priority stability improvements, then gradually add complexity features while monitoring population dynamics. Use the analysis tools to understand what behaviors are evolving and adjust parameters accordingly.
