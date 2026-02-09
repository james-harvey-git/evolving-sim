# Evolving AIs Simulation - High Performance Edition

A high-performance C++ implementation of an evolutionary predator-prey neural network simulation, optimized for thousands of entities running in real-time on consumer hardware.

## Features

### Simulation Features
- **4 Entity Types**: Predators, Prey, Plants, and Food (corpses)
- **Neural Network Evolution**: NEAT-like topology evolution with weight mutations
- **Vision System**: Ray-based perception grouped into 5 zones with configurable range
- **Three Resource System**: Health, Reserve (food storage), and Energy for movement
- **Rate-Limited Metabolism**: Reserve gradually converts to Energy, Health, and Split
- **Directional Burst Combat**: Attacks require facing target, with cooldowns between hits
- **Speed Penalty on Hit**: Creatures slow down when hit, enabling chase dynamics
- **Starvation System**: Configurable health decay rates when reserve is empty
- **Pack Hunting Bonuses**: Nearby predators share kill rewards
- **Group Defense**: Prey allies increase counter-attack damage
- **Signaling System**: Creatures can emit signals detected by others
- **Auto-Reset**: Automatic simulation restart on extinction events

### User Interface (v4.3)

**Real-Time Neural Network Visualization**
- Click on any predator or prey to select it
- Neural network overlay appears in top-left showing:
  - All layers and neurons with connections
  - **Live activations** - see the neural network "think" in real-time
  - Connection weights visualized (green = positive, red = negative)
  - Brightness indicates signal strength
  - Entity stats: Energy, Reserve, Health, Age (in seconds), Speed, Splits, Kills
- **Hover over input neurons** to see:
  - Tooltip with input name and current value
  - All forward connections from that input highlighted
- **Hover over output neurons** to see:
  - All connections traced back to input neurons (highlighted in cyan)
  - List of connected input names in a tooltip panel
- Selection now uses unique IDs for stable tracking across entity compaction

**Statistics Panel (Right Side)**
- Population counts with color coding (Predators, Prey, Plants, Food)
- Simulation time and reset counter
- FPS display and pause status
- **Population History Graph** - line plot showing all populations over time

**Tabbed Configuration System (v3.0)**

All parameters organized into 6 tabs for easy access:

| Tab | Parameters |
|-----|------------|
| **Pop** | Simulation speed, initial populations, world size, max pool sizes |
| **Combat** | Attack damage, cooldowns, aim thresholds, speed penalty, kill sharing |
| **Plants** | Growth rate, spread chance, reserve value, density limits |
| **Repro** | Split-based reproduction settings, offspring stats |
| **Mutate** | Mutation rate, weight strength, structural mutation chances |
| **Energy** | Three resource system, metabolism rate/cost, starvation rates, vision range |

**Most parameters update live** - no restart needed! Press R to apply initial population/world size changes.

**Improved Camera Controls**
- **Zoom to cursor** - scroll wheel zooms centered on mouse position
- **Click and drag** - pan the view by dragging in the simulation area
- **Smooth WASD panning** - fluid keyboard camera movement
- **Entity selection** - click creatures to inspect their neural networks

### Performance Optimizations
- **Data-Oriented Design (DOD)**: Structure of Arrays (SoA) for cache-friendly access
- **Spatial Hashing**: O(1) average-case neighbor queries
- **Parallel Updates**: OpenMP-based multithreaded entity updates
- **SIMD-Ready**: Neural network forward pass optimized for auto-vectorization
- **Object Pooling**: Pre-allocated entity arrays to avoid runtime allocations
- **Frustum Culling**: Only render entities visible on screen
- **LOD Mode (v3.0)**: Automatic level-of-detail when population exceeds 2000 creatures
  - Neural networks update every 2nd frame instead of every frame
  - Movement still happens every frame for smooth visuals
  - Status bar shows "[LOD]" indicator when active

### Expected Performance
| Entity Count | Target FPS | Hardware |
|-------------|-----------|----------|
| 1,000 | 60+ | Any modern CPU |
| 5,000 | 60+ | 4-core CPU |
| 10,000 | 30-60 | 8-core CPU |
| 20,000 | 15-30 | 8+ core CPU |

## Building

### Prerequisites

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install build-essential cmake libsdl2-dev libsdl2-ttf-dev libomp-dev
```

**Fedora:**
```bash
sudo dnf install gcc-c++ cmake SDL2-devel SDL2_ttf-devel libomp-devel
```

**Arch Linux:**
```bash
sudo pacman -S base-devel cmake sdl2 sdl2_ttf openmp
```

**Windows (MSYS2/MinGW):**
```bash
pacman -S mingw-w64-x86_64-gcc mingw-w64-x86_64-cmake mingw-w64-x86_64-SDL2 mingw-w64-x86_64-SDL2_ttf
```

**macOS (Homebrew):**
```bash
brew install cmake sdl2 sdl2_ttf libomp
```

### Build Instructions

```bash
# Clone or extract the project
cd evolving-sim

# Create build directory
mkdir build && cd build

# Configure (Release mode for best performance)
cmake .. -DCMAKE_BUILD_TYPE=Release

# Build
cmake --build . --config Release -j$(nproc)

# Run
./evolving_sim
```

### macOS with Clang
```bash
cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++
cmake --build . --config Release --parallel
```

### Manual Build (without CMake)

```bash
g++ -O3 -march=native -fopenmp -std=c++20 src/simulation.cpp -o evolving_sim \
    $(pkg-config --cflags --libs sdl2 SDL2_ttf) -lpthread
```

## Command Line Options

```bash
./evolving_sim [options]

Options:
  --predators N      Initial predator count (default: 100)
  --prey N           Initial prey count (default: 400)
  --plants N         Initial plant count (default: 800)
  --world-size N     World width and height in pixels (default: 2000)
  --threads N        Number of OpenMP threads (default: 8)
  --max-entities N   Maximum entity pool size (default: 20000)
```

### Example: Large Scale Simulation
```bash
./evolving_sim --predators 200 --prey 1000 --plants 2000 --world-size 4000 --max-entities 50000 --threads 16
```

## Controls

| Input | Action |
|-------|--------|
| **Click + Drag** | Pan camera |
| **Scroll Wheel** | Zoom (centered on cursor) |
| **WASD** | Pan camera (smooth) |
| **Space** | Pause/Resume simulation |
| **R** | Reset with current slider configuration |
| **F5** or **Ctrl+S** | Save simulation to file |
| **F9** or **Ctrl+L** | Load simulation from file |
| **Click on Entity** | Select and inspect neural network |
| **ESC** | Quit |

## Simulation Mechanics

### Entity Behaviors

**Predators (Red Triangles)**
- Hunt and consume prey for reserve energy
- Can eat food (corpses) dropped by dead entities
- Vision range: 320 units (configurable), FOV: 180°
- Max speed: 2.0 units/frame
- Starvation rate: 1 health/second when reserve is empty

**Prey (Blue Circles)**
- Consume plants for reserve energy
- Gain defensive bonus when near other prey
- Can counter-attack predators when facing them
- Vision range: 350 units (configurable), FOV: 270°
- Max speed: 2.5 units/frame
- Starvation rate: 2 health/second when reserve is empty

**Plants (Green Circles)**
- Grow over time until mature
- Must reach minimum growth stage before prey can eat them
- Reserve gained scales with plant growth stage
- Spread to nearby areas when fully grown
- Random spawning throughout the simulation

**Food (Purple Circles)**
- Dropped when predators or prey die
- Only consumable by predators
- Decays over time - shrinks and eventually disappears
- Encourages scavenging behavior and timely consumption

### Neural Network

Each creature has an evolving NEAT-style neural network:
- **Input (46 neurons)**: Vision data (20), plant maturity (5), internal state (8), signal inputs (8), wall detection (5)
- **Output (4 neurons)**: Turn rate, speed, signal A, signal B
- **Hidden neurons**: Added one at a time through structural mutations
- **Activation**: tanh for all neurons

**Input Neuron Details (hover over neurons in UI to see labels):**
- Zones 1-5 × 4 entity types = 20 vision distance inputs
- Zones 1-5 plant maturity = 5 inputs
- Energy, Reserve, Health, Split progress = 4 internal state
- Facing X/Y, Velocity X/Y = 4 movement state
- Prey/Pred Signal A/B, distances, own signals = 8 signal inputs
- Zones 1-5 wall distance = 5 wall detection inputs

### Combat System

**Directional Burst Damage:**
- Attacks only land when facing the target (dot product check)
- Predators: 85 damage, 0.25s cooldown, ~60° attack arc
- Prey counter-attack: 20 damage (+5 per ally), 1.0s cooldown, ~45° arc

**Speed Penalty:**
- When hit, creatures are slowed to 30% speed for 2 seconds
- Enables chase dynamics - landing a hit helps catch fleeing prey
- Prey can escape if predator misses

**Kill Rewards:**
- Predator gains 60 reserve instantly on kill (no food dropped)
- Nearby predators within 30 units share 30% of the kill reward
- Predator deaths still drop food for scavenging

### Three Resource System

**Reserve (Orange Bar)**
- Storage for consumed food/plants
- Passively decays at 1/second
- Consumed by metabolism to refill Energy, Health, and Split
- When empty, creature takes starvation damage

**Energy (Yellow Bar)**
- Required for movement
- Drained by movement: `cost = base + (speed/max_speed)² × speed_cost`
- Standing still costs no energy
- Refilled from Reserve via metabolism

**Health (Red/Green Bar)**
- Creature dies when health reaches 0
- Damaged by combat and starvation
- Regenerates from Reserve when Energy > threshold
- Dead creatures drop Food

**Split (Yellow Progress Bar)**
- Fills from Reserve when Health ≥ splitHealthThreshold AND Energy ≥ splitEnergyThreshold
- When full, creature reproduces and bar resets
- Offspring inherit mutated neural network
- Display shows "(paused)" when conditions not met or reserve empty

**Metabolism Flow:**
- `metabolismRate` (default 20/s) - max reserve converted per second
- `metabolismCost` (default 1) - reserve consumed per unit gained
- **Critical energy priority**: If energy < 30, ALL budget goes to energy (survival mode)
- **Proportional sharing**: Otherwise, budget is split proportionally between Energy, Health, and Split based on how much each needs
- This means creatures can fill their split bar WHILE regenerating energy and health
- Example: If creature needs 20 energy, 10 health, and 70 split, budget is split ~20%/10%/70%

## Configuration Parameters

All rate-based parameters are expressed in **per-second** values. The simulation runs at 60 ticks per second internally.

### Population Tab
| Parameter | Default | Description |
|-----------|---------|-------------|
| Sim Speed | 1 | Simulation speed multiplier (1-10x) |
| Init Pred | 100 | Starting predator count |
| Init Prey | 400 | Starting prey count |
| Init Plants | 800 | Starting plant count |
| World Size | 2000 | World dimensions (square) |
| Max Pred | 2000 | Maximum predator population cap |
| Max Prey | 5000 | Maximum prey population cap |
| Max Plants | 8000 | Maximum plant population cap |
| Max Food | 2000 | Maximum food (corpse) count cap |

### Combat Tab
| Parameter | Default | Description |
|-----------|---------|-------------|
| Pred Damage | 85 | Damage per predator attack |
| Pred Cooldown | 0.25 | Seconds between predator attacks |
| Pred Aim (dot) | 0.5 | Min dot product to attack (~60° arc) |
| Prey Damage | 20 | Damage per prey counter-attack |
| Prey Cooldown | 1.0 | Seconds between prey counter-attacks |
| Prey Aim (dot) | 0.7 | Min dot product to counter-attack (~45° arc) |
| Hit Slow Time | 2.0 | Seconds of speed penalty after being hit |
| Hit Slow % | 0.3 | Speed multiplier when slowed (30% = very slow) |
| Prey Ally Radius | 50 | Distance within which prey count as allies |
| Prey Ally Dmg+ | 5 | Extra damage per nearby prey ally |
| Prey Kill Reserve | 60 | Reserve gained by predator for killing prey |
| Kill Share Range | 30 | Distance within which predators share kill reserve |
| Kill Share % | 0.30 | Percentage of kill reserve shared to nearby predators |

### Plants Tab
| Parameter | Default | Description |
|-----------|---------|-------------|
| Growth/s | 18 | Growth per second (0-100 scale) |
| Spread/s | 0.9 | Chance per second for mature plant to spawn offspring |
| Plant Reserve | 35 | Max reserve from fully-grown plant |
| Min Growth | 20 | Minimum growth % before plant is edible |
| Random Spawn/s | 9 | Average random plant spawns per second |
| Prey Eat/s | 60 | Reserve units prey extracts from plants per second |
| Food Reserve | 40 | Initial reserve value of dropped food (corpses) |
| Food Decay/s | 6 | Reserve lost by food per second |
| Pred Eat/s | 80 | Reserve units predator extracts from food per second |
| Density Radius | 30 | Radius to check for nearby plants |
| Max Density | 8 | Maximum plants allowed before spread is blocked |
| Spread Radius | 25 | Distance range for plant offspring spawning |

### Reproduction Tab
| Parameter | Default | Description |
|-----------|---------|-------------|
| Split Capacity | 100 | How much the split bar must fill to reproduce |
| Split Health Req | 50 | Minimum health to allow split bar filling |
| Split Energy Req | 50 | Minimum energy to allow split bar filling |
| Offspring E+ | 20 | Bonus starting energy for offspring |
| Offspring Reserve | 75 | Reserve offspring spawn with |

### Mutation Tab
| Parameter | Default | Description |
|-----------|---------|-------------|
| Mutation Rate | 0.1 | Chance to mutate each weight/bias per reproduction |
| Weight Str | 0.2 | Magnitude of weight perturbations (±this value) |
| Struct Mut % | 0.05 | Chance to add a new hidden neuron |
| Neuron Add % | 0.15 | Chance to add a new connection |

### Energy Tab
| Parameter | Default | Description |
|-----------|---------|-------------|
| Max Reserve | 150 | Maximum reserve capacity |
| Reserve Decay/s | 1 | Passive reserve loss per second |
| Metabolism/s | 20 | Max reserve converted per second (rate limit) |
| Metabolism Cost | 1 | Reserve consumed per unit of energy/health/split gained |
| Regen E Thresh | 30 | Minimum energy required to allow health regeneration |
| Pred Starve/s | 1 | Health lost per second when predator has no reserve |
| Prey Starve/s | 2 | Health lost per second when prey has no reserve |
| Pred Base/s | 1.2 | Energy cost per second for predators while moving |
| Pred Speed/s | 4.8 | Additional energy cost at full speed for predators |
| Prey Base/s | 1.2 | Energy cost per second for prey while moving |
| Prey Speed/s | 4.8 | Additional energy cost at full speed for prey |
| Pred Vision | 320 | Predator vision range (applies to new creatures) |
| Prey Vision | 350 | Prey vision range (applies to new creatures) |

**Energy formula:** `cost = base_cost + (speed/max_speed)² × speed_cost` (only when moving)

**Three Resource Flow:**
1. **Eating** → Reserve increases (rate-limited by eat rate)
2. **Metabolism** → Reserve converts to Energy/Health/Split (rate-limited by metabolism/s)
3. **Movement** → Energy decreases
4. **Starvation** → Health decreases when Reserve = 0

## Tips for Stable Ecosystems

### If Predators Die Too Fast
- Decrease prey starvation rate so they're easier to catch
- Increase predator vision range
- Decrease prey counter-attack damage
- Increase kill reserve reward

### If Prey Die Too Fast
- Increase plant growth and spawn rates
- Increase prey vision range  
- Decrease predator attack damage
- Increase world size to give prey more space

### If Population Explodes
- Increase Split Capacity requirement
- Increase metabolism cost (less efficient conversion)
- Decrease plant spawn rates
- Increase starvation rates

## Changelog

### v4.3
- **NN Display Improvements:**
  - Increased panel size (680px tall) for better visibility of all 46 inputs
  - Hover over input neurons to see forward connections highlighted
  - Hover over output neurons to see backward connections and list of connected inputs
  - Larger input neurons with better spacing
- **Stats Display Updates:**
  - Age now displayed in seconds instead of ticks
  - Added Splits counter (lifetime reproduction count)
  - Added Kills counter (lifetime kills)
- **Metabolism Fix:**
  - Split bar now fills proportionally with energy/health instead of last priority
  - Critical energy mode (< 30) still gives energy full priority
  - Creatures can now reproduce while still regenerating energy/health
- **Performance Optimizations:**
  - Collision physics only between creatures (plants/food excluded)
  - Reduced grid query range for better performance with large populations

### v4.2
- Added directional burst combat system with attack cooldowns
- Added speed penalty on hit (creatures slow when damaged)
- Added separate starvation health decay rates for predators and prey
- Added rate-limited metabolism (metabolismRate + metabolismCost)
- Added configurable vision range for predators and prey
- Added input neuron tooltips (hover to see names and values)
- Fixed neural network input count (46 inputs, was incorrectly set to 51)
- Fixed metabolism to not instantly drain all reserve
- Removed redundant healthRegenRate parameter

### v4.1
- Added rate-limited eating (prey/predator eat rates)
- Fixed various balance issues

### v4.0
- Added split-based reproduction system
- Added three resource system (Health, Reserve, Energy)

### v3.0
- Added tabbed configuration UI with 6 categories
- Added health regeneration system
- Added plant maturity system (minimum growth to eat)
- Added LOD mode for large populations
- Added food decay system
- Fixed neural network selection tracking

### v2.0
- Added real-time neural network visualization overlay
- Added population history graph
- Added interactive configuration sliders
- Improved camera controls

### v1.0
- Initial high-performance implementation
- DOD architecture with SoA
- Spatial hashing for collision detection
- OpenMP parallelization

## License

MIT License - Feel free to use, modify, and distribute.

## Credits

Based on the "Evolving AIs" series concept. This implementation focuses on performance optimization for large-scale simulations while maintaining the core evolutionary mechanics.
