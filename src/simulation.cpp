/**
 * Evolving AIs Simulation - High Performance C++ Implementation
 * Version 3.0 - Tabbed Configuration UI & Balance Improvements
 */

#include <SDL2/SDL.h>
#include <SDL2/SDL_ttf.h>
#include <cmath>
#include <vector>
#include <array>
#include <random>
#include <algorithm>
#include <chrono>
#include <thread>
#include <atomic>
#include <mutex>
#include <iostream>
#include <fstream>
#include <cstring>
#include <deque>
#include <string>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #include <immintrin.h>
#endif

#ifndef NO_OPENMP
    #include <omp.h>
#else
    inline int omp_get_thread_num() { return 0; }
#endif

// ============================================================================
// CONFIGURATION
// ============================================================================

struct Config {
    int worldWidth = 2000;
    int worldHeight = 2000;
    int viewportWidth = 1400;
    int viewportHeight = 900;
    int sidePanelWidth = 340;
    int simViewWidth = 1060;
    
    int initialPredators = 100;
    int initialPrey = 400;
    int initialPlants = 800;
    
    // Separate pool sizes for each entity type
    int maxPredators = 2000;
    int maxPrey = 5000;
    int maxPlants = 8000;
    int maxFood = 2000;
    
    // Fixed timestep for consistent simulation (60 ticks per second)
    static constexpr float TICK_RATE = 60.0f;
    static constexpr float FIXED_TIMESTEP = 1.0f / TICK_RATE;
    
    // Three resource system: Health, Reserve, Energy
    float maxReserve = 150.0f;                // Maximum reserve capacity
    float reserveDecayRate = 1.0f;            // Reserve lost per second (passive decay)
    float metabolismRate = 20.0f;             // Max reserve converted per second (rate limit)
    float metabolismCost = 1.0f;              // Reserve consumed per unit of energy/health/split gained (efficiency)
    
    // Starvation health decay (when reserve is empty)
    float predatorHealthDecay = 1.0f;         // Health lost per second when starving (predator)
    float preyHealthDecay = 2.0f;             // Health lost per second when starving (prey)
    
    // Predator energy costs (per second)
    float predatorBaseEnergyCost = 1.2f;      // Was 0.02/tick * 60
    float predatorSpeedEnergyCost = 4.8f;     // Was 0.08/tick * 60
    
    // Prey energy costs (per second)
    float preyBaseEnergyCost = 1.2f;          // Was 0.02/tick * 60
    float preySpeedEnergyCost = 4.8f;         // Was 0.08/tick * 60
    
    float healthRegenThreshold = 30.0f;       // Min energy to allow health regen
    
    // Burst damage combat system with cooldowns and directional attacks
    float predatorAttackDamage = 85.0f;       // Damage per predator attack (nearly one-shots prey)
    float predatorAttackCooldown = 0.25f;     // Seconds between predator attacks
    float predatorAttackThreshold = 0.5f;     // Dot product threshold (~60° arc in front)
    float preyAttackDamage = 20.0f;           // Damage per prey counter-attack
    float preyAttackCooldown = 1.0f;          // Seconds between prey attacks
    float preyAttackThreshold = 0.7f;         // Dot product threshold (~45° arc, more precise)
    float speedPenaltyTime = 2.0f;            // Seconds of slow after being hit
    float speedPenaltyFactor = 0.3f;          // Speed multiplier when slowed (30% speed)
    float preyAllyRadius = 50.0f;             // Distance for ally damage bonus
    float preyAllyDamageBonus = 5.0f;         // Extra damage per nearby prey ally
    float killShareRange = 30.0f;             // Distance, not rate - stays same
    float killSharePercent = 0.3f;            // Ratio, not rate - stays same
    
    float preyEnergyValue = 60.0f;            // Instant value, not rate - stays same
    float plantEnergyValue = 35.0f;           // Max reserve from fully mature plant
    float foodEnergyValue = 40.0f;            // Initial reserve of dropped food
    float foodDecayRate = 6.0f;               // Was 0.1/tick * 60 - Reserve lost per second
    
    // Eating rates (per second) - eating takes time!
    float preyEatRate = 60.0f;                // Reserve units prey extracts from plants per second
    float predatorEatRate = 80.0f;            // Reserve units predator extracts from food per second
    
    float plantGrowthRate = 18.0f;            // Was 0.3/tick * 60 - Growth per second
    float plantSpreadChance = 0.9f;           // Was 0.015/tick * 60 - Chance per second
    float randomPlantSpawnChance = 9.0f;      // Was 0.15/tick * 60 - Spawns per second
    float plantMinGrowthToEat = 20.0f;        // Threshold, not rate - stays same
    float plantDensityRadius = 30.0f;         // Distance, not rate - stays same
    int plantMaxDensity = 8;                  // Count, not rate - stays same
    float plantSpreadRadius = 25.0f;          // Distance, not rate - stays same
    float plantMinSpacing = 8.0f;             // Minimum distance between plant centers
    
    // Split-based reproduction system
    float splitThreshold = 100.0f;            // Split bar capacity - reproduce when full
    float splitHealthThreshold = 50.0f;       // Min health to fill split bar
    float splitEnergyThreshold = 50.0f;       // Min energy to fill split bar
    float offspringEnergyBonus = 20.0f;       // Instant value, not rate - stays same
    
    float mutationRate = 0.1f;                // Probability, not rate - stays same
    float weightMutationStrength = 0.2f;      // Magnitude, not rate - stays same
    float structuralMutationChance = 0.05f;   // Probability, not rate - stays same
    float neuronAddChance = 0.15f;            // Probability, not rate - stays same
    
    int predatorVisionRays = 12;
    int preyVisionRays = 20;
    float predatorVisionRange = 320.0f;   // Default vision range for predators
    float preyVisionRange = 350.0f;       // Default vision range for prey
    float predatorVisionAngle = 3.14159f;
    float preyVisionAngle = 3.14159f * 1.5f;
    
    // Signal system
    float signalRange = 60.0f;                // Distance, not rate - stays same
    float signalDecay = 6.0f;                 // Was 0.1/tick * 60 - Decay per second
    
    // Collision physics
    float collisionElasticity = 0.5f;         // Bounciness (0 = inelastic, 1 = elastic)
    float collisionSeparation = 0.8f;         // How strongly overlapping entities are pushed apart
    float plantTetherStrength = 5.0f;         // How strongly plants are pulled back to anchor
    float plantTetherMaxDist = 15.0f;         // Maximum distance plant can be pushed from anchor
    float frictionCoefficient = 0.92f;        // Velocity damping per frame (1 = no friction)
    
    // Vision: 5 zones × 4 types = 20, Plant maturity: 5, Internal: 8 (energy, reserve, health, split, dir x2, vel x2), 
    // Signal inputs: 8, Wall inputs: 5, Total: 46
    // Signal inputs: prey_sigA, prey_sigB, pred_sigA, pred_sigB, prey_sig_dist, pred_sig_dist, own_sigA, own_sigB
    // Wall inputs: distance to wall in each of 5 vision zones (0 = no wall visible, 1 = wall at entity position)
    int nnInputSize = 46;
    int nnOutputSize = 4;  // turn, speed, signalA, signalB
    int gridCellSize = 50;
    int numThreads = 8;
    bool enableMultithreading = true;
    bool autoResetOnExtinction = true;
    int minPredatorsForReset = 0;
    int minPreyForReset = 0;
    
    // Offspring settings
    float offspringReserve = 75.0f;       // Reserve offspring spawn with (default: half of maxReserve)
    
    // Performance settings
    int creatureLODThreshold = 2000;  // When creature count exceeds this, use LOD
    int nnUpdateSkip = 2;             // In LOD mode, update NN every N frames
    
    void updateSimViewWidth() { simViewWidth = viewportWidth - sidePanelWidth; }
};

Config g_config;

enum class EntityType : uint8_t { None = 0, Predator = 1, Prey = 2, Plant = 3, Food = 4 };

struct PopulationHistory {
    static constexpr int MAX_HISTORY = 500;
    std::deque<int> predators, prey, plants, food, times;
    
    void add(int pred, int pr, int pl, int f, int time) {
        predators.push_back(pred); prey.push_back(pr);
        plants.push_back(pl); food.push_back(f); times.push_back(time);
        while (predators.size() > MAX_HISTORY) {
            predators.pop_front(); prey.pop_front();
            plants.pop_front(); food.pop_front(); times.pop_front();
        }
    }
    void clear() { predators.clear(); prey.clear(); plants.clear(); food.clear(); times.clear(); }
    int getMax() const {
        int m = 1;
        for (size_t i = 0; i < predators.size(); i++) {
            m = std::max({m, predators[i], prey[i], plants[i], food[i]});
        }
        return m;
    }
};

struct Slider {
    int x, y, width, height;
    float minVal, maxVal, *value;
    std::string label;
    bool isInteger, dragging = false;
    int decimals = 2;
    
    Slider() : x(0), y(0), width(100), height(20), minVal(0), maxVal(1), value(nullptr), isInteger(false) {}
    Slider(int _x, int _y, int _w, int _h, float _min, float _max, float* _val, 
           const std::string& _label, bool _isInt = false, int _dec = 2)
        : x(_x), y(_y), width(_w), height(_h), minVal(_min), maxVal(_max), 
          value(_val), label(_label), isInteger(_isInt), decimals(_dec) {}
    
    bool contains(int mx, int my) const { return mx >= x && mx <= x + width && my >= y && my <= y + height + 15; }
    void handleMouse(int mx, int my, bool down) {
        if (down && contains(mx, my)) dragging = true;
        if (!down) dragging = false;
        if (dragging) {
            float t = std::clamp((float)(mx - x) / width, 0.0f, 1.0f);
            *value = minVal + t * (maxVal - minVal);
            if (isInteger) *value = std::round(*value);
        }
    }
    float getNormalized() const { return (*value - minVal) / (maxVal - minVal); }
};

enum class ConfigTab { Population = 0, Combat, Plants, Reproduction, Mutation, Energy, COUNT };
const char* tabNames[] = {"Pop", "Combat", "Plants", "Repro", "Mutate", "Energy"};

class FastRNG {
public:
    uint64_t state[2];
    FastRNG(uint64_t seed = 0) {
        state[0] = seed ? seed : 0x853c49e6748fea9bULL;
        state[1] = seed ? seed * 0x9e3779b97f4a7c15ULL : 0xda3e39cb94b95bdbULL;
    }
    inline uint64_t next() {
        uint64_t s1 = state[0]; const uint64_t s0 = state[1];
        state[0] = s0; s1 ^= s1 << 23;
        state[1] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5);
        return state[1] + s0;
    }
    inline float nextFloat() { return (next() >> 11) * (1.0f / 9007199254740992.0f); }
    inline float nextFloat(float min, float max) { return min + nextFloat() * (max - min); }
    inline int nextInt(int max) { return static_cast<int>(next() % max); }
};

thread_local FastRNG g_rng(std::chrono::high_resolution_clock::now().time_since_epoch().count());

// ============================================================================
// NEURAL NETWORK
// ============================================================================

class NeuralNetwork {
public:
    // NEAT-like neural network with persistent connections
    // Hidden neurons are added one at a time, input→output connections persist
    static constexpr int MAX_HIDDEN = 32;
    static constexpr int MAX_CONNECTIONS = 512;
    
    struct Connection {
        int from;       // Source neuron index
        int to;         // Target neuron index
        float weight;
        bool enabled;
    };
    
    int numInputs, numOutputs, numHidden;
    Connection connections[MAX_CONNECTIONS];
    int numConnections;
    float biases[MAX_HIDDEN + 10];  // Biases for hidden and output neurons
    float activations[100];          // Activations for all neurons
    uint64_t uniqueId;
    static uint64_t nextUniqueId;
    
    // Neuron indexing:
    // [0, numInputs) = input neurons
    // [numInputs, numInputs+numHidden) = hidden neurons  
    // [numInputs+numHidden, numInputs+numHidden+numOutputs) = output neurons
    
    int hiddenStart() const { return numInputs; }
    int outputStart() const { return numInputs + numHidden; }
    int totalNeurons() const { return numInputs + numHidden + numOutputs; }
    
    NeuralNetwork() {
        uniqueId = nextUniqueId++;
        numInputs = g_config.nnInputSize;
        numOutputs = g_config.nnOutputSize;
        numHidden = 0;
        numConnections = 0;
        memset(biases, 0, sizeof(biases));
        memset(activations, 0, sizeof(activations));
        initSparseRandom();
    }
    
    void initSparseRandom() {
        // Create sparse random connections from inputs to outputs
        // Not all connections exist - typically ~30-50% connectivity
        numConnections = 0;
        float connectionProb = 0.35f;  // 35% chance each input→output pair is connected
        
        for (int i = 0; i < numInputs; i++) {
            for (int j = 0; j < numOutputs; j++) {
                if (g_rng.nextFloat() < connectionProb && numConnections < MAX_CONNECTIONS) {
                    connections[numConnections].from = i;
                    connections[numConnections].to = numInputs + j;  // Output index (no hidden yet)
                    connections[numConnections].weight = g_rng.nextFloat(-1.0f, 1.0f);
                    connections[numConnections].enabled = true;
                    numConnections++;
                }
            }
        }
        
        // Ensure at least some connections to each output
        for (int j = 0; j < numOutputs; j++) {
            bool hasConnection = false;
            for (int c = 0; c < numConnections; c++) {
                if (connections[c].to == numInputs + j) {
                    hasConnection = true;
                    break;
                }
            }
            if (!hasConnection && numConnections < MAX_CONNECTIONS) {
                int randomInput = g_rng.nextInt(numInputs);
                connections[numConnections].from = randomInput;
                connections[numConnections].to = numInputs + j;
                connections[numConnections].weight = g_rng.nextFloat(-1.0f, 1.0f);
                connections[numConnections].enabled = true;
                numConnections++;
            }
        }
        
        // Initialize output biases
        for (int j = 0; j < numOutputs; j++) {
            biases[j] = g_rng.nextFloat(-0.5f, 0.5f);
        }
    }
    
    void forward(const float* inputs, float* outputs) {
        // Clear activations
        memset(activations, 0, sizeof(activations));
        
        // Set input activations
        for (int i = 0; i < numInputs; i++) {
            activations[i] = inputs[i];
        }
        
        // Process hidden neurons (they receive from inputs or earlier hidden)
        for (int h = 0; h < numHidden; h++) {
            int hiddenIdx = numInputs + h;
            float sum = biases[numOutputs + h];  // Hidden biases stored after output biases
            
            for (int c = 0; c < numConnections; c++) {
                if (connections[c].enabled && connections[c].to == hiddenIdx) {
                    sum += activations[connections[c].from] * connections[c].weight;
                }
            }
            activations[hiddenIdx] = std::tanh(sum);
        }
        
        // Process output neurons (receive from inputs AND hidden)
        for (int o = 0; o < numOutputs; o++) {
            int outputIdx = outputStart() + o;
            float sum = biases[o];
            
            for (int c = 0; c < numConnections; c++) {
                if (connections[c].enabled && connections[c].to == outputIdx) {
                    sum += activations[connections[c].from] * connections[c].weight;
                }
            }
            activations[outputIdx] = std::tanh(sum);
            outputs[o] = activations[outputIdx];
        }
    }
    
    NeuralNetwork mutate(float rate) const {
        NeuralNetwork m = *this;
        m.uniqueId = nextUniqueId++;
        float str = g_config.weightMutationStrength;
        
        // Mutate existing connection weights
        for (int c = 0; c < m.numConnections; c++) {
            if (g_rng.nextFloat() < rate) {
                m.connections[c].weight += g_rng.nextFloat(-str, str);
                m.connections[c].weight = std::clamp(m.connections[c].weight, -3.0f, 3.0f);
            }
        }
        
        // Mutate biases
        for (int i = 0; i < m.numOutputs + m.numHidden; i++) {
            if (g_rng.nextFloat() < rate) {
                m.biases[i] += g_rng.nextFloat(-str, str);
                m.biases[i] = std::clamp(m.biases[i], -2.0f, 2.0f);
            }
        }
        
        // Chance to add a new connection (weight mutation creating new connection)
        if (g_rng.nextFloat() < rate * 0.3f && m.numConnections < MAX_CONNECTIONS - 5) {
            m.addRandomConnection();
        }
        
        // Structural mutation: add a single hidden neuron
        if (g_rng.nextFloat() < g_config.structuralMutationChance && m.numHidden < MAX_HIDDEN - 1) {
            m.addHiddenNeuron();
        }
        
        return m;
    }
    
    void addRandomConnection() {
        // Try to add a connection that doesn't exist yet
        // Allowed: Input→Hidden, Input→Output, Hidden→Hidden (earlier→later), Hidden→Output
        for (int attempt = 0; attempt < 20; attempt++) {
            int from, to;
            
            float r = g_rng.nextFloat();
            if (numHidden == 0) {
                // No hidden neurons - only Input → Output possible
                from = g_rng.nextInt(numInputs);
                to = outputStart() + g_rng.nextInt(numOutputs);
            } else if (r < 0.35f) {
                // Input → Output (direct connection)
                from = g_rng.nextInt(numInputs);
                to = outputStart() + g_rng.nextInt(numOutputs);
            } else if (r < 0.55f) {
                // Input → Hidden
                from = g_rng.nextInt(numInputs);
                to = numInputs + g_rng.nextInt(numHidden);
            } else if (r < 0.75f) {
                // Hidden → Output
                from = numInputs + g_rng.nextInt(numHidden);
                to = outputStart() + g_rng.nextInt(numOutputs);
            } else if (numHidden >= 2) {
                // Hidden → Hidden (earlier to later only, to prevent cycles)
                int fromH = g_rng.nextInt(numHidden - 1);  // Can't be the last one
                int toH = fromH + 1 + g_rng.nextInt(numHidden - fromH - 1);  // Must be after fromH
                from = numInputs + fromH;
                to = numInputs + toH;
            } else {
                // Only 1 hidden neuron, fall back to Input → Hidden
                from = g_rng.nextInt(numInputs);
                to = numInputs;
            }
            
            // Check if connection already exists
            bool exists = false;
            for (int c = 0; c < numConnections; c++) {
                if (connections[c].from == from && connections[c].to == to) {
                    exists = true;
                    break;
                }
            }
            
            if (!exists) {
                connections[numConnections].from = from;
                connections[numConnections].to = to;
                connections[numConnections].weight = g_rng.nextFloat(-0.5f, 0.5f);
                connections[numConnections].enabled = true;
                numConnections++;
                break;
            }
        }
    }
    
    void addHiddenNeuron() {
        // Add a single hidden neuron
        int newHiddenIdx = numInputs + numHidden;
        int prevNumHidden = numHidden;
        numHidden++;
        
        // Initialize bias for new hidden neuron
        biases[numOutputs + numHidden - 1] = g_rng.nextFloat(-0.25f, 0.25f);
        
        // IMPORTANT: Update output indices in existing connections (outputs shift by 1)
        for (int c = 0; c < numConnections; c++) {
            if (connections[c].to >= newHiddenIdx) {
                connections[c].to++;
            }
        }
        
        // Add 1-3 incoming connections to this hidden neuron
        // Can come from inputs OR earlier hidden neurons
        int numInConns = 1 + g_rng.nextInt(3);
        for (int i = 0; i < numInConns && numConnections < MAX_CONNECTIONS; i++) {
            int fromNode;
            // 70% from inputs, 30% from earlier hidden neurons (if any exist)
            if (prevNumHidden > 0 && g_rng.nextFloat() < 0.3f) {
                fromNode = numInputs + g_rng.nextInt(prevNumHidden);  // Earlier hidden neuron
            } else {
                fromNode = g_rng.nextInt(numInputs);  // Input neuron
            }
            
            bool exists = false;
            for (int c = 0; c < numConnections; c++) {
                if (connections[c].from == fromNode && connections[c].to == newHiddenIdx) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                connections[numConnections].from = fromNode;
                connections[numConnections].to = newHiddenIdx;
                connections[numConnections].weight = g_rng.nextFloat(-0.5f, 0.5f);
                connections[numConnections].enabled = true;
                numConnections++;
            }
        }
        
        // Add 1-2 outgoing connections from this hidden neuron to outputs
        int numOutputConns = 1 + g_rng.nextInt(2);
        for (int i = 0; i < numOutputConns && numConnections < MAX_CONNECTIONS; i++) {
            int toOutput = outputStart() + g_rng.nextInt(numOutputs);
            connections[numConnections].from = newHiddenIdx;
            connections[numConnections].to = toOutput;
            connections[numConnections].weight = g_rng.nextFloat(-0.5f, 0.5f);
            connections[numConnections].enabled = true;
            numConnections++;
        }
    }
    
    // For visualization
    int getNumHidden() const { return numHidden; }
    int getNumConnections() const { return numConnections; }
};

uint64_t NeuralNetwork::nextUniqueId = 1;

// ============================================================================
// SPATIAL GRID
// ============================================================================

class SpatialGrid {
public:
    int cellSize, cols, rows;
    std::vector<std::vector<int>> cells;
    
    void init(int w, int h, int cs) {
        cellSize = cs;
        cols = (w + cs - 1) / cs;
        rows = (h + cs - 1) / cs;
        cells.resize(cols * rows);
    }
    void clear() { for (auto& c : cells) c.clear(); }
    int getCellIndex(float x, float y) const {
        int c = std::clamp((int)x / cellSize, 0, cols - 1);
        int r = std::clamp((int)y / cellSize, 0, rows - 1);
        return r * cols + c;
    }
    void insert(int id, float x, float y) { cells[getCellIndex(x, y)].push_back(id); }
    void getNearby(float x, float y, int range, std::vector<int>& result) const {
        result.clear();
        int c = (int)x / cellSize, r = (int)y / cellSize;
        for (int dr = -range; dr <= range; dr++)
            for (int dc = -range; dc <= range; dc++) {
                int nr = r + dr, nc = c + dc;
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols)
                    result.insert(result.end(), cells[nr * cols + nc].begin(), cells[nr * cols + nc].end());
            }
    }
};

// ============================================================================
// ENTITY DATA
// ============================================================================

struct EntityData {
    std::vector<float> x, y, vx, vy, angle, energy, health, reserve, split, growthStage, size, maxSpeed, visionRange, visionAngle;
    std::vector<float> signalA, signalB;  // Current signal emission levels (0-1)
    std::vector<float> attackCooldown;    // Time until can attack again
    std::vector<float> speedPenaltyTimer; // Time remaining with speed penalty
    std::vector<float> anchorX, anchorY;  // Anchor position for plants (tethering)
    std::vector<float> mass;              // Mass for physics calculations
    std::vector<int> age, visionRays;
    std::vector<int> splitCount, killCount;  // Lifetime stats for creatures
    std::vector<EntityType> type;
    std::vector<bool> alive;
    std::vector<NeuralNetwork> brains;
    std::vector<uint64_t> uniqueIds;
    int count = 0, capacity = 0;
    static uint64_t nextEntityId;
    
    void reserve_capacity(int cap) {
        capacity = cap;
        x.resize(cap); y.resize(cap); vx.resize(cap); vy.resize(cap);
        angle.resize(cap); energy.resize(cap); health.resize(cap); reserve.resize(cap);
        split.resize(cap);
        age.resize(cap); type.resize(cap); alive.resize(cap);
        growthStage.resize(cap); size.resize(cap); maxSpeed.resize(cap);
        visionRays.resize(cap); visionRange.resize(cap); visionAngle.resize(cap);
        brains.resize(cap); uniqueIds.resize(cap);
        signalA.resize(cap); signalB.resize(cap);
        attackCooldown.resize(cap); speedPenaltyTimer.resize(cap);
        anchorX.resize(cap); anchorY.resize(cap);
        splitCount.resize(cap); killCount.resize(cap);
        mass.resize(cap);
    }
    
    int addEntity(EntityType t, float px, float py) {
        if (count >= capacity) return -1;
        int id = count++;
        uniqueIds[id] = nextEntityId++;
        x[id] = px; y[id] = py; vx[id] = vy[id] = 0;
        angle[id] = g_rng.nextFloat(0, 6.28318f);
        energy[id] = health[id] = 100.0f;
        split[id] = 0.0f;  // Start with empty split bar
        age[id] = 0; type[id] = t; alive[id] = true; growthStage[id] = 0;
        signalA[id] = signalB[id] = 0.0f;
        attackCooldown[id] = 0.0f;
        speedPenaltyTimer[id] = 0.0f;
        anchorX[id] = px; anchorY[id] = py;  // Anchor at spawn position
        splitCount[id] = 0; killCount[id] = 0;  // Initialize lifetime stats
        
        if (t == EntityType::Predator) {
            size[id] = 8; maxSpeed[id] = 2;
            mass[id] = 2.0f;  // Predators are heavier
            visionRays[id] = g_config.predatorVisionRays;
            visionRange[id] = g_config.predatorVisionRange;
            visionAngle[id] = g_config.predatorVisionAngle;
            reserve[id] = g_config.maxReserve;  // Creatures start with full reserve
            brains[id] = NeuralNetwork();
        } else if (t == EntityType::Prey) {
            size[id] = 6; maxSpeed[id] = 2.5f;
            mass[id] = 1.0f;  // Prey are lighter
            visionRays[id] = g_config.preyVisionRays;
            visionRange[id] = g_config.preyVisionRange;
            visionAngle[id] = g_config.preyVisionAngle;
            reserve[id] = g_config.maxReserve;  // Creatures start with full reserve
            brains[id] = NeuralNetwork();
        } else if (t == EntityType::Plant) {
            size[id] = 3; maxSpeed[id] = 0;
            mass[id] = 0.5f;  // Plants are light but tethered
            reserve[id] = 0;  // Plants start with no reserve (grows with maturity)
        } else {  // Food
            size[id] = 4; maxSpeed[id] = 0;
            mass[id] = 0.3f;  // Food is lightest
            reserve[id] = 0;  // Food reserve set separately after spawn
        }
        return id;
    }
    
    int addOffspring(int parent, float ox, float oy) {
        if (count >= capacity) return -1;
        int id = count++;
        uniqueIds[id] = nextEntityId++;
        x[id] = x[parent] + ox; y[id] = y[parent] + oy;
        vx[id] = vy[id] = 0;
        angle[id] = g_rng.nextFloat(0, 6.28318f);
        energy[id] = 50.0f + g_config.offspringEnergyBonus;
        health[id] = 100.0f; age[id] = 0;
        reserve[id] = g_config.offspringReserve;  // Configurable offspring reserve
        split[id] = 0.0f;  // Offspring start with empty split bar
        type[id] = type[parent]; alive[id] = true; growthStage[id] = 0;
        size[id] = size[parent]; maxSpeed[id] = maxSpeed[parent];
        mass[id] = mass[parent];  // Inherit mass from parent
        anchorX[id] = x[id]; anchorY[id] = y[id];  // Anchor at spawn position
        visionRays[id] = visionRays[parent];
        visionRange[id] = visionRange[parent];
        visionAngle[id] = visionAngle[parent];
        signalA[id] = signalB[id] = 0.0f;  // Start with no signals
        attackCooldown[id] = 0.0f;
        speedPenaltyTimer[id] = 0.0f;
        splitCount[id] = 0; killCount[id] = 0;  // Fresh stats for offspring
        brains[id] = brains[parent].mutate(g_config.mutationRate);
        return id;
    }
    
    int findByUniqueId(uint64_t uid) const {
        for (int i = 0; i < count; i++)
            if (alive[i] && uniqueIds[i] == uid) return i;
        return -1;
    }
    
    void compact() {
        int w = 0;
        for (int r = 0; r < count; r++) {
            if (alive[r]) {
                if (w != r) {
                    x[w] = x[r]; y[w] = y[r]; vx[w] = vx[r]; vy[w] = vy[r];
                    angle[w] = angle[r]; energy[w] = energy[r]; health[w] = health[r];
                    reserve[w] = reserve[r]; split[w] = split[r];
                    age[w] = age[r]; type[w] = type[r]; alive[w] = alive[r];
                    growthStage[w] = growthStage[r]; size[w] = size[r];
                    maxSpeed[w] = maxSpeed[r]; visionRays[w] = visionRays[r];
                    visionRange[w] = visionRange[r]; visionAngle[w] = visionAngle[r];
                    brains[w] = std::move(brains[r]); uniqueIds[w] = uniqueIds[r];
                    signalA[w] = signalA[r]; signalB[w] = signalB[r];
                    attackCooldown[w] = attackCooldown[r]; speedPenaltyTimer[w] = speedPenaltyTimer[r];
                    anchorX[w] = anchorX[r]; anchorY[w] = anchorY[r];
                    mass[w] = mass[r];
                    splitCount[w] = splitCount[r]; killCount[w] = killCount[r];
                }
                w++;
            }
        }
        count = w;
    }
};

uint64_t EntityData::nextEntityId = 1;
// ============================================================================
// SIMULATION
// ============================================================================

class Simulation {
public:
    EntityData entities;
    SpatialGrid grid;          // All entities (for vision, interactions)
    SpatialGrid creatureGrid;  // Creatures only (for physics - avoids querying plants)
    PopulationHistory history;
    int simTime = 0, extinctions = 0;
    int predatorCount = 0, preyCount = 0, plantCount = 0, foodCount = 0;
    std::vector<std::vector<int>> threadNearbyBuffers;
    std::vector<std::vector<float>> threadInputBuffers;
    std::mutex spawnMutex;
    std::vector<std::tuple<EntityType, float, float>> pendingSpawns;
    std::vector<std::tuple<int, float, float>> pendingOffspring;
    
    int getTotalMaxEntities() {
        return g_config.maxPredators + g_config.maxPrey + g_config.maxPlants + g_config.maxFood;
    }
    
    bool canSpawnType(EntityType t) {
        switch (t) {
            case EntityType::Predator: return predatorCount < g_config.maxPredators;
            case EntityType::Prey: return preyCount < g_config.maxPrey;
            case EntityType::Plant: return plantCount < g_config.maxPlants;
            case EntityType::Food: return foodCount < g_config.maxFood;
            default: return false;
        }
    }
    
    Simulation() {
        entities.reserve_capacity(getTotalMaxEntities());
        grid.init(g_config.worldWidth, g_config.worldHeight, g_config.gridCellSize);
        creatureGrid.init(g_config.worldWidth, g_config.worldHeight, g_config.gridCellSize);
        int nt = g_config.enableMultithreading ? g_config.numThreads : 1;
        threadNearbyBuffers.resize(nt);
        threadInputBuffers.resize(nt);
        for (int i = 0; i < nt; i++) {
            threadNearbyBuffers[i].reserve(500);
            threadInputBuffers[i].resize(g_config.nnInputSize);
        }
    }
    
    void init() {
        entities.count = 0; simTime = 0; history.clear();
        entities.reserve_capacity(getTotalMaxEntities());  // Re-reserve in case limits changed
        grid.init(g_config.worldWidth, g_config.worldHeight, g_config.gridCellSize);
        creatureGrid.init(g_config.worldWidth, g_config.worldHeight, g_config.gridCellSize);
        
        for (int i = 0; i < g_config.initialPlants; i++) {
            int id = entities.addEntity(EntityType::Plant, 
                g_rng.nextFloat(0, g_config.worldWidth), g_rng.nextFloat(0, g_config.worldHeight));
            if (id >= 0) entities.growthStage[id] = g_rng.nextFloat(0, 100);
        }
        for (int i = 0; i < g_config.initialPrey; i++)
            entities.addEntity(EntityType::Prey,
                g_rng.nextFloat(0, g_config.worldWidth), g_rng.nextFloat(0, g_config.worldHeight));
        for (int i = 0; i < g_config.initialPredators; i++)
            entities.addEntity(EntityType::Predator,
                g_rng.nextFloat(0, g_config.worldWidth), g_rng.nextFloat(0, g_config.worldHeight));
        updateStats();
    }
    
    void getVisionInput(int id, const std::vector<int>& nearby, float* input) {
        float ex = entities.x[id], ey = entities.y[id], ea = entities.angle[id];
        float range = entities.visionRange[id], va = entities.visionAngle[id];
        float rangeSq = range * range;
        float signalRangeSq = g_config.signalRange * g_config.signalRange;
        int idx = 0;
        
        // All 4 entity types tracked for every creature
        // Order: Predator, Prey, Plant, Food
        // The network learns through evolution what's important
        
        // Precompute zone angles (5 zones)
        float zoneWidth = va / 5.0f;
        float halfVa = va / 2.0f;
        
        // Track plant maturity for each zone (maturity of the closest plant)
        float closestPlantMaturity[5] = {0, 0, 0, 0, 0};
        
        // For each zone, find closest entity OF EACH TYPE
        for (int zone = 0; zone < 5; zone++) {
            float zoneMid = ea - halfVa + (zone + 0.5f) * zoneWidth;
            float zoneCos = std::cos(zoneMid);
            float zoneSin = std::sin(zoneMid);
            float sinThreshold = std::sin(zoneWidth * 0.6f);
            
            // Track closest distance for each of the 4 entity types
            // Index: 0=Predator, 1=Prey, 2=Plant, 3=Food
            float closestDistSq[4] = {rangeSq + 1, rangeSq + 1, rangeSq + 1, rangeSq + 1};
            
            for (int oid : nearby) {
                if (oid == id || !entities.alive[oid]) continue;
                
                EntityType ot = entities.type[oid];
                int typeIdx = (int)ot - 1;  // Predator=1, Prey=2, Plant=3, Food=4 -> 0,1,2,3
                if (typeIdx < 0 || typeIdx > 3) continue;
                
                float ox = entities.x[oid] - ex, oy = entities.y[oid] - ey;
                float dsq = ox*ox + oy*oy;
                if (dsq > rangeSq || dsq >= closestDistSq[typeIdx]) continue;
                
                // Check if in this zone
                float dot = ox * zoneCos + oy * zoneSin;
                if (dot <= 0) continue;  // Behind
                
                float dist = std::sqrt(dsq);
                float angleOff = std::abs(ox * zoneSin - oy * zoneCos) / dist;
                if (angleOff > sinThreshold) continue;  // Outside zone
                
                closestDistSq[typeIdx] = dsq;
                
                // Track maturity of closest plant
                if (ot == EntityType::Plant) {
                    closestPlantMaturity[zone] = entities.growthStage[oid] / 100.0f;
                }
            }
            
            // Output: 4 distances per zone (normalized, 1 = close, 0 = far/none)
            for (int t = 0; t < 4; t++) {
                if (closestDistSq[t] <= rangeSq) {
                    input[idx++] = 1.0f - std::sqrt(closestDistSq[t]) / range;
                } else {
                    input[idx++] = 0;
                }
            }
        }
        
        // Plant maturity inputs (5 inputs - one per zone)
        // Shows maturity of the closest plant in each zone (0 = no plant or immature, 1 = fully mature)
        for (int zone = 0; zone < 5; zone++) {
            input[idx++] = closestPlantMaturity[zone];
        }
        
        // Internal state (8 inputs)
        input[idx++] = entities.energy[id] / 100.0f;
        input[idx++] = entities.reserve[id] / g_config.maxReserve;  // Normalized by max reserve
        input[idx++] = entities.health[id] / 100.0f;
        input[idx++] = entities.split[id] / g_config.splitThreshold;  // Normalized by split threshold
        input[idx++] = std::cos(ea); 
        input[idx++] = std::sin(ea);
        float ms = entities.maxSpeed[id];
        input[idx++] = ms > 0 ? entities.vx[id] / ms : 0;
        input[idx++] = ms > 0 ? entities.vy[id] / ms : 0;
        
        // Signal inputs (8 inputs)
        // Aggregate signals from nearby prey and predators
        float preySigA = 0, preySigB = 0, predSigA = 0, predSigB = 0;
        float closestPreySigDistSq = signalRangeSq + 1;
        float closestPredSigDistSq = signalRangeSq + 1;
        int preySigCount = 0, predSigCount = 0;
        
        for (int oid : nearby) {
            if (oid == id || !entities.alive[oid]) continue;
            EntityType ot = entities.type[oid];
            if (ot != EntityType::Predator && ot != EntityType::Prey) continue;
            
            // Check if this entity is signaling
            float sigA = entities.signalA[oid];
            float sigB = entities.signalB[oid];
            if (sigA < 0.01f && sigB < 0.01f) continue;  // Not signaling
            
            float ox = entities.x[oid] - ex, oy = entities.y[oid] - ey;
            float dsq = ox*ox + oy*oy;
            if (dsq > signalRangeSq) continue;  // Out of signal range
            
            // Distance-weighted signal strength (closer = stronger)
            float distFactor = 1.0f - std::sqrt(dsq) / g_config.signalRange;
            
            if (ot == EntityType::Prey) {
                preySigA += sigA * distFactor;
                preySigB += sigB * distFactor;
                preySigCount++;
                if (dsq < closestPreySigDistSq) closestPreySigDistSq = dsq;
            } else {
                predSigA += sigA * distFactor;
                predSigB += sigB * distFactor;
                predSigCount++;
                if (dsq < closestPredSigDistSq) closestPredSigDistSq = dsq;
            }
        }
        
        // Normalize aggregated signals (cap at 1.0)
        input[idx++] = std::min(1.0f, preySigA);
        input[idx++] = std::min(1.0f, preySigB);
        input[idx++] = std::min(1.0f, predSigA);
        input[idx++] = std::min(1.0f, predSigB);
        
        // Distance to closest signaling entity (normalized)
        input[idx++] = closestPreySigDistSq <= signalRangeSq ? 
            1.0f - std::sqrt(closestPreySigDistSq) / g_config.signalRange : 0;
        input[idx++] = closestPredSigDistSq <= signalRangeSq ? 
            1.0f - std::sqrt(closestPredSigDistSq) / g_config.signalRange : 0;
        
        // Own signal feedback (so creature knows what it's emitting)
        input[idx++] = entities.signalA[id];
        input[idx++] = entities.signalB[id];
        
        // Wall distance inputs (5 zones) - detect world boundaries
        // For each vision zone, cast a ray and find distance to nearest wall
        float worldW = g_config.worldWidth;
        float worldH = g_config.worldHeight;
        
        for (int zone = 0; zone < 5; zone++) {
            float zoneMid = ea - halfVa + (zone + 0.5f) * zoneWidth;
            float dirX = std::cos(zoneMid);
            float dirY = std::sin(zoneMid);
            
            // Find distance to wall in this direction using ray-box intersection
            float tMin = range + 1;  // Default: no wall in range
            
            // Check intersection with each of the 4 walls
            // Left wall (x = 0)
            if (dirX < -0.001f) {
                float t = -ex / dirX;
                if (t > 0 && t < tMin) tMin = t;
            }
            // Right wall (x = worldW)
            if (dirX > 0.001f) {
                float t = (worldW - ex) / dirX;
                if (t > 0 && t < tMin) tMin = t;
            }
            // Top wall (y = 0)
            if (dirY < -0.001f) {
                float t = -ey / dirY;
                if (t > 0 && t < tMin) tMin = t;
            }
            // Bottom wall (y = worldH)
            if (dirY > 0.001f) {
                float t = (worldH - ey) / dirY;
                if (t > 0 && t < tMin) tMin = t;
            }
            
            // Convert to normalized input (1 = wall very close, 0 = wall far or not in range)
            if (tMin <= range) {
                input[idx++] = 1.0f - tMin / range;
            } else {
                input[idx++] = 0;
            }
        }
        
        // Total: 20 (vision) + 5 (plant maturity) + 8 (internal) + 8 (signals) + 5 (walls) = 46 inputs
    }
    
    void updateCreature(int id, int tid, bool fullUpdate = true) {
        if (!entities.alive[id]) return;
        EntityType t = entities.type[id];
        if (t != EntityType::Predator && t != EntityType::Prey) return;
        
        entities.age[id]++;
        
        // Decay attack cooldown
        if (entities.attackCooldown[id] > 0) {
            entities.attackCooldown[id] -= Config::FIXED_TIMESTEP;
            if (entities.attackCooldown[id] < 0) entities.attackCooldown[id] = 0;
        }
        
        // Decay speed penalty timer
        if (entities.speedPenaltyTimer[id] > 0) {
            entities.speedPenaltyTimer[id] -= Config::FIXED_TIMESTEP;
            if (entities.speedPenaltyTimer[id] < 0) entities.speedPenaltyTimer[id] = 0;
        }
        
        // In LOD mode, some entities just continue their current trajectory
        if (fullUpdate) {
            auto& nearby = threadNearbyBuffers[tid];
            grid.getNearby(entities.x[id], entities.y[id], 2, nearby);  // Reduced from 3
            
            auto& input = threadInputBuffers[tid];
            getVisionInput(id, nearby, input.data());
            
            float output[4];  // turn, speed, signalA, signalB
            entities.brains[id].forward(input.data(), output);
            
            // Movement outputs - but only if we have energy!
            float ta = entities.angle[id] + output[0] * 0.3f;
            float ts = std::abs(output[1]) * entities.maxSpeed[id];
            
            // If no energy, can't move (speed = 0)
            if (entities.energy[id] <= 0) {
                ts = 0;
            }
            
            // Apply speed penalty if recently hit
            if (entities.speedPenaltyTimer[id] > 0) {
                ts *= g_config.speedPenaltyFactor;
            }
            
            entities.angle[id] = ta;
            entities.vx[id] = std::cos(ta) * ts;
            entities.vy[id] = std::sin(ta) * ts;
            
            // Signal outputs - only emit when output is positive (above 0)
            // tanh output range is [-1, 1], we treat positive values as "signal on"
            // Signal strength is the positive portion: 0 at output=0, 1 at output=1
            float newSigA = std::max(0.0f, output[2]);  // Only positive outputs emit
            float newSigB = std::max(0.0f, output[3]);
            
            // Set signal directly (will decay next frame if not actively emitting)
            entities.signalA[id] = newSigA;
            entities.signalB[id] = newSigB;
        } else {
            // LOD mode - decay signals since we're not running the neural network
            entities.signalA[id] *= (1.0f - g_config.signalDecay * Config::FIXED_TIMESTEP);
            entities.signalB[id] *= (1.0f - g_config.signalDecay * Config::FIXED_TIMESTEP);
            
            // Also check energy for movement in LOD mode
            if (entities.energy[id] <= 0) {
                entities.vx[id] = 0;
                entities.vy[id] = 0;
            }
            // Apply speed penalty in LOD mode too
            else if (entities.speedPenaltyTimer[id] > 0) {
                float penalty = g_config.speedPenaltyFactor;
                entities.vx[id] *= penalty;
                entities.vy[id] *= penalty;
            }
        }
        
        // Movement always happens
        entities.x[id] = std::clamp(entities.x[id] + entities.vx[id], 0.0f, (float)g_config.worldWidth);
        entities.y[id] = std::clamp(entities.y[id] + entities.vy[id], 0.0f, (float)g_config.worldHeight);
        
        // === THREE RESOURCE SYSTEM ===
        // 1. Reserve decays passively over time
        entities.reserve[id] -= g_config.reserveDecayRate * Config::FIXED_TIMESTEP;
        if (entities.reserve[id] < 0) entities.reserve[id] = 0;
        
        // Track how much reserve we can use this frame (rate limited)
        float reserveBudget = g_config.metabolismRate * Config::FIXED_TIMESTEP;
        
        // Calculate what each system needs
        float energyNeeded = std::max(0.0f, 100.0f - entities.energy[id]);
        float healthNeeded = (entities.energy[id] > g_config.healthRegenThreshold) ? 
                             std::max(0.0f, 100.0f - entities.health[id]) : 0.0f;
        bool canFillSplit = entities.health[id] >= g_config.splitHealthThreshold && 
                           entities.energy[id] >= g_config.splitEnergyThreshold;
        float splitNeeded = canFillSplit ? std::max(0.0f, g_config.splitThreshold - entities.split[id]) : 0.0f;
        
        // 2. Metabolism: Reserve converts to Energy, Health, and Split
        // Energy gets absolute priority up to a minimum threshold (30), then shares with others
        if (entities.reserve[id] > 0 && reserveBudget > 0) {
            float maxReserveUse = std::min(reserveBudget, entities.reserve[id]);
            float maxConversion = maxReserveUse / g_config.metabolismCost;
            
            // Priority energy: if energy is critically low (< 30), it gets full priority
            if (entities.energy[id] < 30.0f) {
                float energyGain = std::min(energyNeeded, maxConversion);
                float reserveCost = energyGain * g_config.metabolismCost;
                entities.reserve[id] -= reserveCost;
                entities.energy[id] += energyGain;
                reserveBudget -= reserveCost;
            } else {
                // Share budget between energy, health, and split proportionally
                float totalNeeded = energyNeeded + healthNeeded + splitNeeded;
                if (totalNeeded > 0 && maxConversion > 0) {
                    // Calculate proportional shares, but cap each at what's available
                    float share = std::min(1.0f, maxConversion / totalNeeded);
                    
                    // Energy
                    if (energyNeeded > 0) {
                        float energyGain = energyNeeded * share;
                        float reserveCost = energyGain * g_config.metabolismCost;
                        entities.reserve[id] -= reserveCost;
                        entities.energy[id] += energyGain;
                        reserveBudget -= reserveCost;
                    }
                    
                    // Health (only if energy above threshold)
                    if (healthNeeded > 0) {
                        float healthGain = healthNeeded * share;
                        float reserveCost = healthGain * g_config.metabolismCost;
                        entities.reserve[id] -= reserveCost;
                        entities.health[id] += healthGain;
                        reserveBudget -= reserveCost;
                    }
                    
                    // Split (only if health and energy above thresholds)
                    if (splitNeeded > 0) {
                        float splitGain = splitNeeded * share;
                        float reserveCost = splitGain * g_config.metabolismCost;
                        entities.reserve[id] -= reserveCost;
                        entities.split[id] += splitGain;
                    }
                }
            }
        }
        
        // Clamp values
        entities.energy[id] = std::clamp(entities.energy[id], 0.0f, 100.0f);
        entities.health[id] = std::clamp(entities.health[id], 0.0f, 100.0f);
        
        // 3. Reproduction: When split bar is full, reproduce
        if (entities.split[id] >= g_config.splitThreshold) {
            entities.split[id] = 0;  // Reset split bar
            entities.splitCount[id]++;  // Track lifetime splits
            std::lock_guard<std::mutex> lock(spawnMutex);
            pendingOffspring.push_back({id, g_rng.nextFloat(-15,15), g_rng.nextFloat(-15,15)});
        }
        
        // 4. Energy cost for movement (only if actually moving)
        float currentSpeed = std::sqrt(entities.vx[id]*entities.vx[id] + entities.vy[id]*entities.vy[id]);
        if (currentSpeed > 0) {
            float sf = currentSpeed / entities.maxSpeed[id];
            float baseCost, speedCost;
            if (entities.type[id] == EntityType::Predator) {
                baseCost = g_config.predatorBaseEnergyCost;
                speedCost = g_config.predatorSpeedEnergyCost;
            } else {
                baseCost = g_config.preyBaseEnergyCost;
                speedCost = g_config.preySpeedEnergyCost;
            }
            float energyCost = (baseCost + sf * sf * speedCost) * Config::FIXED_TIMESTEP;
            entities.energy[id] -= energyCost;
            if (entities.energy[id] < 0) entities.energy[id] = 0;
        }
        
        // 5. Starvation: Health drains when reserve is empty (rate depends on creature type)
        if (entities.reserve[id] <= 0) {
            float healthDecay = (entities.type[id] == EntityType::Predator) 
                ? g_config.predatorHealthDecay 
                : g_config.preyHealthDecay;
            entities.health[id] -= healthDecay * Config::FIXED_TIMESTEP;
        }
        
        if (entities.health[id] <= 0) {
            entities.alive[id] = false;
            std::lock_guard<std::mutex> lock(spawnMutex);
            pendingSpawns.push_back({EntityType::Food, entities.x[id], entities.y[id]});
        }
    }
    
    void updatePlant(int id) {
        if (!entities.alive[id] || entities.type[id] != EntityType::Plant) return;
        
        // Growth increases both maturity and reserve value
        float oldGrowth = entities.growthStage[id];
        entities.growthStage[id] = std::min(100.0f, entities.growthStage[id] + g_config.plantGrowthRate * Config::FIXED_TIMESTEP);
        
        // Reserve grows proportionally with maturity (up to plantEnergyValue at 100%)
        float maxReserveForGrowth = g_config.plantEnergyValue * (entities.growthStage[id] / 100.0f);
        if (entities.reserve[id] < maxReserveForGrowth) {
            // Only increase reserve if it's below what current growth allows
            // This means partially eaten plants can regrow their reserve
            float growthDelta = entities.growthStage[id] - oldGrowth;
            float reserveGrowth = g_config.plantEnergyValue * (growthDelta / 100.0f);
            entities.reserve[id] = std::min(maxReserveForGrowth, entities.reserve[id] + reserveGrowth);
        }
        
        entities.size[id] = 3.0f + (entities.growthStage[id] / 100.0f) * 5.0f;
        
        if (entities.growthStage[id] >= 100.0f && g_rng.nextFloat() < g_config.plantSpreadChance * Config::FIXED_TIMESTEP) {
            // Check local plant density before spreading
            float px = entities.x[id], py = entities.y[id];
            float checkRadius = g_config.plantDensityRadius;
            float checkRadiusSq = checkRadius * checkRadius;
            int nearbyPlants = 0;
            
            // Count plants within density radius
            std::vector<int> nearby;
            int gridRange = (int)(checkRadius / grid.cellSize) + 1;
            grid.getNearby(px, py, gridRange, nearby);
            
            for (int oid : nearby) {
                if (oid == id || !entities.alive[oid]) continue;
                if (entities.type[oid] != EntityType::Plant) continue;
                float dx = entities.x[oid] - px, dy = entities.y[oid] - py;
                if (dx*dx + dy*dy <= checkRadiusSq) {
                    nearbyPlants++;
                    if (nearbyPlants >= g_config.plantMaxDensity) break;
                }
            }
            
            // Only spread if under density cap
            if (nearbyPlants < g_config.plantMaxDensity) {
                // Try to find a valid spawn position (not too close to other plants)
                float minSpacingSq = g_config.plantMinSpacing * g_config.plantMinSpacing;
                bool foundValidPos = false;
                float newX, newY;
                
                // Try up to 5 times to find a valid position
                for (int attempt = 0; attempt < 5 && !foundValidPos; attempt++) {
                    float a = g_rng.nextFloat(0, 6.28318f);
                    float d = g_config.plantSpreadRadius * 0.5f + g_rng.nextFloat(0, g_config.plantSpreadRadius * 0.5f);
                    newX = std::clamp(px + std::cos(a)*d, 0.0f, (float)g_config.worldWidth);
                    newY = std::clamp(py + std::sin(a)*d, 0.0f, (float)g_config.worldHeight);
                    
                    // Check if too close to any existing plant
                    foundValidPos = true;
                    for (int oid : nearby) {
                        if (!entities.alive[oid] || entities.type[oid] != EntityType::Plant) continue;
                        float dx = entities.x[oid] - newX, dy = entities.y[oid] - newY;
                        if (dx*dx + dy*dy < minSpacingSq) {
                            foundValidPos = false;
                            break;
                        }
                    }
                }
                
                if (foundValidPos) {
                    std::lock_guard<std::mutex> lock(spawnMutex);
                    pendingSpawns.push_back({EntityType::Plant, newX, newY});
                }
            }
        }
    }
    
    void updateFood(int id) {
        if (!entities.alive[id] || entities.type[id] != EntityType::Food) return;
        
        // Food decays over time (per-second rate * timestep)
        entities.reserve[id] -= g_config.foodDecayRate * Config::FIXED_TIMESTEP;
        
        // Visual feedback: size shrinks as reserve decreases
        float reserveRatio = std::max(0.0f, entities.reserve[id] / g_config.foodEnergyValue);
        entities.size[id] = 2.0f + reserveRatio * 3.0f;  // Size ranges from 2 to 5
        
        // Food disappears when fully decayed
        if (entities.reserve[id] <= 0) {
            entities.alive[id] = false;
        }
    }
    
    void handleCollisions() {
        // Build both grids: full grid for interactions, creature-only grid for physics
        grid.clear();
        creatureGrid.clear();
        for (int i = 0; i < entities.count; i++) {
            if (entities.alive[i]) {
                grid.insert(i, entities.x[i], entities.y[i]);
                // Only add creatures to the physics grid
                EntityType t = entities.type[i];
                if (t == EntityType::Predator || t == EntityType::Prey) {
                    creatureGrid.insert(i, entities.x[i], entities.y[i]);
                }
            }
        }
        
        // === PARALLELIZED PHYSICS PASS ===
        // Use accumulated deltas to avoid race conditions
        // Each entity accumulates position and velocity changes, applied at end
        
        const int n = entities.count;
        
        // Accumulated deltas (zeroed each frame)
        std::vector<float> dvx(n, 0.0f), dvy(n, 0.0f);  // Velocity deltas
        std::vector<float> dpx(n, 0.0f), dpy(n, 0.0f);  // Position deltas
        
#ifndef NO_OPENMP
        #pragma omp parallel if(g_config.enableMultithreading)
        {
            // Thread-local nearby vector to avoid allocations
            std::vector<int> nearby;
            nearby.reserve(64);
            
            #pragma omp for schedule(dynamic, 64)
            for (int i = 0; i < n; i++) {
                if (!entities.alive[i]) continue;
                
                EntityType t1 = entities.type[i];
                if (t1 == EntityType::Plant || t1 == EntityType::Food) continue;
                
                // Use creature-only grid - no plants/food in results!
                creatureGrid.getNearby(entities.x[i], entities.y[i], 1, nearby);
                
                for (int j : nearby) {
                    if (j <= i || !entities.alive[j]) continue;
                    
                    // No need to check type - creatureGrid only contains creatures
                    
                    float dx = entities.x[j] - entities.x[i];
                    float dy = entities.y[j] - entities.y[i];
                    float dsq = dx*dx + dy*dy;
                    float minDist = entities.size[i] + entities.size[j];
                    
                    if (dsq < minDist * minDist && dsq > 0.0001f) {
                        float dist = std::sqrt(dsq);
                        float overlap = minDist - dist;
                        float nx = dx / dist;
                        float ny = dy / dist;
                        
                        // Relative velocity
                        float dvx_rel = entities.vx[j] - entities.vx[i];
                        float dvy_rel = entities.vy[j] - entities.vy[i];
                        float relVelNormal = dvx_rel * nx + dvy_rel * ny;
                        
                        float m1 = entities.mass[i];
                        float m2 = entities.mass[j];
                        float totalMass = m1 + m2;
                        
                        // Velocity impulse (only if approaching)
                        if (relVelNormal < 0) {
                            float impulse = -(1.0f + g_config.collisionElasticity) * relVelNormal / totalMass;
                            
                            // Use atomic adds for velocity deltas
                            #pragma omp atomic
                            dvx[i] -= impulse * m2 * nx;
                            #pragma omp atomic
                            dvy[i] -= impulse * m2 * ny;
                            #pragma omp atomic
                            dvx[j] += impulse * m1 * nx;
                            #pragma omp atomic
                            dvy[j] += impulse * m1 * ny;
                        }
                        
                        // Separation
                        float sepForce = overlap * g_config.collisionSeparation;
                        float move1 = sepForce * (m2 / totalMass);
                        float move2 = sepForce * (m1 / totalMass);
                        
                        // Use atomic adds for position deltas
                        #pragma omp atomic
                        dpx[i] -= nx * move1;
                        #pragma omp atomic
                        dpy[i] -= ny * move1;
                        #pragma omp atomic
                        dpx[j] += nx * move2;
                        #pragma omp atomic
                        dpy[j] += ny * move2;
                    }
                }
            }
        }
        
        // Apply accumulated deltas
        #pragma omp parallel for if(g_config.enableMultithreading)
        for (int i = 0; i < n; i++) {
            entities.vx[i] += dvx[i];
            entities.vy[i] += dvy[i];
            entities.x[i] += dpx[i];
            entities.y[i] += dpy[i];
        }
        
#else
        // Non-OpenMP fallback
        std::vector<int> nearby;
        nearby.reserve(64);
        
        for (int i = 0; i < n; i++) {
            if (!entities.alive[i]) continue;
            
            EntityType t1 = entities.type[i];
            if (t1 == EntityType::Plant || t1 == EntityType::Food) continue;
            
            // Use creature-only grid - no plants/food in results!
            creatureGrid.getNearby(entities.x[i], entities.y[i], 1, nearby);
            
            for (int j : nearby) {
                if (j <= i || !entities.alive[j]) continue;
                
                // No need to check type - creatureGrid only contains creatures
                
                float dx = entities.x[j] - entities.x[i];
                float dy = entities.y[j] - entities.y[i];
                float dsq = dx*dx + dy*dy;
                float minDist = entities.size[i] + entities.size[j];
                
                if (dsq < minDist * minDist && dsq > 0.0001f) {
                    float dist = std::sqrt(dsq);
                    float overlap = minDist - dist;
                    float nx = dx / dist;
                    float ny = dy / dist;
                    
                    float dvx_rel = entities.vx[j] - entities.vx[i];
                    float dvy_rel = entities.vy[j] - entities.vy[i];
                    float relVelNormal = dvx_rel * nx + dvy_rel * ny;
                    
                    float m1 = entities.mass[i];
                    float m2 = entities.mass[j];
                    float totalMass = m1 + m2;
                    
                    if (relVelNormal < 0) {
                        float impulse = -(1.0f + g_config.collisionElasticity) * relVelNormal / totalMass;
                        entities.vx[i] -= impulse * m2 * nx;
                        entities.vy[i] -= impulse * m2 * ny;
                        entities.vx[j] += impulse * m1 * nx;
                        entities.vy[j] += impulse * m1 * ny;
                    }
                    
                    float sepForce = overlap * g_config.collisionSeparation;
                    float move1 = sepForce * (m2 / totalMass);
                    float move2 = sepForce * (m1 / totalMass);
                    
                    entities.x[i] -= nx * move1;
                    entities.y[i] -= ny * move1;
                    entities.x[j] += nx * move2;
                    entities.y[j] += ny * move2;
                }
            }
        }
#endif
        
        // Second pass: Handle interactions (combat, eating) - only for predators and prey
        std::vector<int> nearby;
        nearby.reserve(100);
        for (int i = 0; i < entities.count; i++) {
            if (!entities.alive[i]) continue;
            EntityType t1 = entities.type[i];
            if (t1 == EntityType::Plant || t1 == EntityType::Food) continue;
            
            grid.getNearby(entities.x[i], entities.y[i], 1, nearby);  // Reduced range
            
            for (int j : nearby) {
                if (j == i || !entities.alive[j]) continue;
                float dx = entities.x[i] - entities.x[j], dy = entities.y[i] - entities.y[j];
                float dsq = dx*dx + dy*dy;
                float md = entities.size[i] + entities.size[j];
                if (dsq >= md*md) continue;
                
                EntityType t2 = entities.type[j];
                
                // Predator vs Prey - Burst damage combat with directional attacks
                if ((t1 == EntityType::Predator && t2 == EntityType::Prey) ||
                    (t1 == EntityType::Prey && t2 == EntityType::Predator)) {
                    int pred = t1 == EntityType::Predator ? i : j;
                    int prey = t1 == EntityType::Prey ? i : j;
                    
                    float predX = entities.x[pred], predY = entities.y[pred];
                    float preyX = entities.x[prey], preyY = entities.y[prey];
                    float predAngle = entities.angle[pred], preyAngle = entities.angle[prey];
                    
                    float toPrey_x = preyX - predX, toPrey_y = preyY - predY;
                    float toPreyLen = std::sqrt(toPrey_x*toPrey_x + toPrey_y*toPrey_y);
                    if (toPreyLen > 0.001f) { toPrey_x /= toPreyLen; toPrey_y /= toPreyLen; }
                    
                    float predFace_x = std::cos(predAngle), predFace_y = std::sin(predAngle);
                    float toPred_x = -toPrey_x, toPred_y = -toPrey_y;
                    float preyFace_x = std::cos(preyAngle), preyFace_y = std::sin(preyAngle);
                    
                    float predDot = predFace_x * toPrey_x + predFace_y * toPrey_y;
                    float preyDot = preyFace_x * toPred_x + preyFace_y * toPred_y;
                    
                    if (predDot >= g_config.predatorAttackThreshold && entities.attackCooldown[pred] <= 0) {
                        entities.health[prey] -= g_config.predatorAttackDamage;
                        entities.attackCooldown[pred] = g_config.predatorAttackCooldown;
                        entities.speedPenaltyTimer[prey] = g_config.speedPenaltyTime;
                        
                        if (entities.health[prey] <= 0 && entities.alive[prey]) {
                            entities.alive[prey] = false;
                            entities.killCount[pred]++;  // Track lifetime kills
                            float killEnergy = g_config.preyEnergyValue;
                            entities.reserve[pred] = std::min(g_config.maxReserve, entities.reserve[pred] + killEnergy);
                            
                            if (g_config.killSharePercent > 0 && g_config.killShareRange > 0) {
                                float shareRangeSq = g_config.killShareRange * g_config.killShareRange;
                                float shareAmount = killEnergy * g_config.killSharePercent;
                                for (int k : nearby) {
                                    if (k != pred && entities.alive[k] && entities.type[k] == EntityType::Predator) {
                                        float sdx = entities.x[k] - predX, sdy = entities.y[k] - predY;
                                        if (sdx*sdx + sdy*sdy < shareRangeSq) {
                                            entities.reserve[k] = std::min(g_config.maxReserve, entities.reserve[k] + shareAmount);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    
                    if (preyDot >= g_config.preyAttackThreshold && entities.attackCooldown[prey] <= 0 && entities.alive[prey]) {
                        int preyAllies = 0;
                        float allyRadiusSq = g_config.preyAllyRadius * g_config.preyAllyRadius;
                        for (int k : nearby) {
                            if (k != prey && entities.alive[k] && entities.type[k] == EntityType::Prey) {
                                float adx = entities.x[k] - preyX, ady = entities.y[k] - preyY;
                                if (adx*adx + ady*ady < allyRadiusSq) preyAllies++;
                            }
                        }
                        
                        float damage = g_config.preyAttackDamage + preyAllies * g_config.preyAllyDamageBonus;
                        entities.health[pred] -= damage;
                        entities.attackCooldown[prey] = g_config.preyAttackCooldown;
                        entities.speedPenaltyTimer[pred] = g_config.speedPenaltyTime;
                        
                        if (entities.health[pred] <= 0 && entities.alive[pred]) {
                            entities.alive[pred] = false;
                            entities.killCount[prey]++;  // Track lifetime kills (prey killed predator)
                            std::lock_guard<std::mutex> lock(spawnMutex);
                            pendingSpawns.push_back({EntityType::Food, predX, predY});
                        }
                    }
                }
                // Prey vs Plant - rate-limited eating
                else if ((t1 == EntityType::Prey && t2 == EntityType::Plant) ||
                         (t1 == EntityType::Plant && t2 == EntityType::Prey)) {
                    int prey = t1 == EntityType::Prey ? i : j;
                    int plant = t1 == EntityType::Plant ? i : j;
                    
                    // Only eat if prey has room in reserve and plant is edible
                    float roomInReserve = g_config.maxReserve - entities.reserve[prey];
                    if (roomInReserve > 0 && entities.growthStage[plant] >= g_config.plantMinGrowthToEat && entities.reserve[plant] > 0) {
                        float eatAmount = g_config.preyEatRate * Config::FIXED_TIMESTEP;
                        // Can only eat up to available room in reserve
                        float actualEat = std::min({eatAmount, entities.reserve[plant], roomInReserve});
                        entities.reserve[plant] -= actualEat;
                        entities.reserve[prey] += actualEat;
                        if (entities.reserve[plant] <= 0) {
                            entities.alive[plant] = false;
                        }
                    }
                }
                // Predator vs Food - rate-limited eating
                else if ((t1 == EntityType::Predator && t2 == EntityType::Food) ||
                         (t1 == EntityType::Food && t2 == EntityType::Predator)) {
                    int pred = t1 == EntityType::Predator ? i : j;
                    int food = t1 == EntityType::Food ? i : j;
                    
                    // Only eat if predator has room in reserve
                    float roomInReserve = g_config.maxReserve - entities.reserve[pred];
                    if (roomInReserve > 0 && entities.reserve[food] > 0) {
                        float eatAmount = g_config.predatorEatRate * Config::FIXED_TIMESTEP;
                        // Can only eat up to available room in reserve
                        float actualEat = std::min({eatAmount, entities.reserve[food], roomInReserve});
                        entities.reserve[food] -= actualEat;
                        entities.reserve[pred] += actualEat;
                        if (entities.reserve[food] <= 0) {
                            entities.alive[food] = false;
                        }
                    }
                }
            }
        }
        
        // Third pass: Apply friction to creatures only (plants/food don't move from collisions anymore)
        for (int i = 0; i < entities.count; i++) {
            if (!entities.alive[i]) continue;
            EntityType t = entities.type[i];
            if (t == EntityType::Predator || t == EntityType::Prey) {
                entities.vx[i] *= g_config.frictionCoefficient;
                entities.vy[i] *= g_config.frictionCoefficient;
            }
            // Clamp to world bounds
            entities.x[i] = std::clamp(entities.x[i], 0.0f, (float)g_config.worldWidth);
            entities.y[i] = std::clamp(entities.y[i], 0.0f, (float)g_config.worldHeight);
        }
    }
    
    void update() {
        simTime++;
        pendingSpawns.clear();
        pendingOffspring.clear();
        
        grid.clear();
        for (int i = 0; i < entities.count; i++)
            if (entities.alive[i]) grid.insert(i, entities.x[i], entities.y[i]);
        
        // Determine if we should use LOD mode for performance
        int creatureCount = predatorCount + preyCount;
        bool useLOD = creatureCount > g_config.creatureLODThreshold;
        int skipMod = g_config.nnUpdateSkip;
        
#ifndef NO_OPENMP
        if (g_config.enableMultithreading) {
            #pragma omp parallel for num_threads(g_config.numThreads) schedule(dynamic, 64)
            for (int i = 0; i < entities.count; i++) {
                bool fullUpdate = !useLOD || ((i + simTime) % skipMod == 0);
                updateCreature(i, omp_get_thread_num(), fullUpdate);
            }
        } else
#endif
        for (int i = 0; i < entities.count; i++) {
            bool fullUpdate = !useLOD || ((i + simTime) % skipMod == 0);
            updateCreature(i, 0, fullUpdate);
        }
        
        for (int i = 0; i < entities.count; i++) updatePlant(i);
        for (int i = 0; i < entities.count; i++) updateFood(i);
        handleCollisions();
        
        // Random plant spawning (per-second rate * timestep)
        if (g_rng.nextFloat() < g_config.randomPlantSpawnChance * Config::FIXED_TIMESTEP && canSpawnType(EntityType::Plant)) {
            // Try to find a valid random position for the plant
            float newX = g_rng.nextFloat(0, g_config.worldWidth);
            float newY = g_rng.nextFloat(0, g_config.worldHeight);
            pendingSpawns.push_back({EntityType::Plant, newX, newY});
        }
        
        // Process pending spawns with per-type limits
        float minSpacingSq = g_config.plantMinSpacing * g_config.plantMinSpacing;
        for (auto& [t, px, py] : pendingSpawns) {
            if (!canSpawnType(t)) continue;  // Skip if at capacity for this type
            
            // For plants, check minimum spacing from existing plants
            if (t == EntityType::Plant) {
                bool tooClose = false;
                std::vector<int> nearby;
                int gridRange = (int)(g_config.plantMinSpacing / grid.cellSize) + 1;
                grid.getNearby(px, py, gridRange, nearby);
                
                for (int oid : nearby) {
                    if (!entities.alive[oid] || entities.type[oid] != EntityType::Plant) continue;
                    float dx = entities.x[oid] - px, dy = entities.y[oid] - py;
                    if (dx*dx + dy*dy < minSpacingSq) {
                        tooClose = true;
                        break;
                    }
                }
                if (tooClose) continue;  // Skip this spawn
            }
            
            int id = entities.addEntity(t, px, py);
            if (id >= 0) {
                if (t == EntityType::Food) entities.reserve[id] = g_config.foodEnergyValue;
                // Update counts immediately so subsequent spawns respect limits
                switch (t) {
                    case EntityType::Predator: predatorCount++; break;
                    case EntityType::Prey: preyCount++; break;
                    case EntityType::Plant: plantCount++; break;
                    case EntityType::Food: foodCount++; break;
                    default: break;
                }
                // Update grid for subsequent spacing checks in same frame
                if (t == EntityType::Plant) {
                    grid.insert(id, px, py);
                }
            }
        }
        // Process offspring with per-type limits
        for (auto& [p, ox, oy] : pendingOffspring) {
            EntityType t = entities.type[p];
            if (!canSpawnType(t)) continue;  // Skip if at capacity for this type
            int id = entities.addOffspring(p, ox, oy);
            if (id >= 0) {
                switch (t) {
                    case EntityType::Predator: predatorCount++; break;
                    case EntityType::Prey: preyCount++; break;
                    default: break;
                }
            }
        }
        
        if (simTime % 100 == 0) entities.compact();
        updateStats();
        if (simTime % 10 == 0) history.add(predatorCount, preyCount, plantCount, foodCount, simTime);
        
        if (g_config.autoResetOnExtinction &&
            (predatorCount <= g_config.minPredatorsForReset || preyCount <= g_config.minPreyForReset)) {
            extinctions++;
            std::cout << "\nExtinction at " << simTime << ": P=" << predatorCount << " Y=" << preyCount << std::endl;
            init();
        }
    }
    
    void updateStats() {
        predatorCount = preyCount = plantCount = foodCount = 0;
        for (int i = 0; i < entities.count; i++) {
            if (!entities.alive[i]) continue;
            switch (entities.type[i]) {
                case EntityType::Predator: predatorCount++; break;
                case EntityType::Prey: preyCount++; break;
                case EntityType::Plant: plantCount++; break;
                case EntityType::Food: foodCount++; break;
                default: break;
            }
        }
    }
    
    bool saveToFile(const std::string& filename) {
        std::ofstream file(filename, std::ios::binary);
        if (!file.is_open()) return false;
        
        // Write header/magic number and version
        const char magic[] = "EVOLSIM1";
        file.write(magic, 8);
        
        // Write simulation state
        file.write(reinterpret_cast<const char*>(&simTime), sizeof(simTime));
        file.write(reinterpret_cast<const char*>(&extinctions), sizeof(extinctions));
        
        // Write config
        file.write(reinterpret_cast<const char*>(&g_config), sizeof(Config));
        
        // Write entity count
        int aliveCount = 0;
        for (int i = 0; i < entities.count; i++) {
            if (entities.alive[i]) aliveCount++;
        }
        file.write(reinterpret_cast<const char*>(&aliveCount), sizeof(aliveCount));
        
        // Write each alive entity
        for (int i = 0; i < entities.count; i++) {
            if (!entities.alive[i]) continue;
            
            // Basic entity data
            file.write(reinterpret_cast<const char*>(&entities.type[i]), sizeof(EntityType));
            file.write(reinterpret_cast<const char*>(&entities.x[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.y[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.vx[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.vy[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.angle[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.energy[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.health[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.reserve[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.growthStage[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.size[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.maxSpeed[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.visionRange[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.visionAngle[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.signalA[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.signalB[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.attackCooldown[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.speedPenaltyTimer[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.anchorX[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.anchorY[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.mass[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.age[i]), sizeof(int));
            file.write(reinterpret_cast<const char*>(&entities.visionRays[i]), sizeof(int));
            file.write(reinterpret_cast<const char*>(&entities.split[i]), sizeof(float));
            file.write(reinterpret_cast<const char*>(&entities.splitCount[i]), sizeof(int));
            file.write(reinterpret_cast<const char*>(&entities.killCount[i]), sizeof(int));
            file.write(reinterpret_cast<const char*>(&entities.uniqueIds[i]), sizeof(uint64_t));
            
            // Write neural network for creatures
            if (entities.type[i] == EntityType::Predator || entities.type[i] == EntityType::Prey) {
                const auto& nn = entities.brains[i];
                file.write(reinterpret_cast<const char*>(&nn.numInputs), sizeof(int));
                file.write(reinterpret_cast<const char*>(&nn.numOutputs), sizeof(int));
                file.write(reinterpret_cast<const char*>(&nn.numHidden), sizeof(int));
                file.write(reinterpret_cast<const char*>(&nn.numConnections), sizeof(int));
                file.write(reinterpret_cast<const char*>(&nn.uniqueId), sizeof(uint64_t));
                file.write(reinterpret_cast<const char*>(nn.connections), sizeof(NeuralNetwork::Connection) * nn.numConnections);
                file.write(reinterpret_cast<const char*>(nn.biases), sizeof(nn.biases));
            }
        }
        
        // Write next entity ID to preserve uniqueness
        file.write(reinterpret_cast<const char*>(&EntityData::nextEntityId), sizeof(uint64_t));
        file.write(reinterpret_cast<const char*>(&NeuralNetwork::nextUniqueId), sizeof(uint64_t));
        
        file.close();
        return true;
    }
    
    bool loadFromFile(const std::string& filename) {
        std::ifstream file(filename, std::ios::binary);
        if (!file.is_open()) return false;
        
        // Check magic number
        char magic[8];
        file.read(magic, 8);
        if (std::string(magic, 8) != "EVOLSIM1") {
            file.close();
            return false;
        }
        
        // Read simulation state
        file.read(reinterpret_cast<char*>(&simTime), sizeof(simTime));
        file.read(reinterpret_cast<char*>(&extinctions), sizeof(extinctions));
        
        // Read config
        file.read(reinterpret_cast<char*>(&g_config), sizeof(Config));
        g_config.updateSimViewWidth();
        
        // Reinitialize grid for potentially new world size
        grid.init(g_config.worldWidth, g_config.worldHeight, g_config.gridCellSize);
        
        // Read entity count
        int aliveCount;
        file.read(reinterpret_cast<char*>(&aliveCount), sizeof(aliveCount));
        
        // Clear and reserve entities
        entities.count = 0;
        entities.reserve_capacity(getTotalMaxEntities());
        
        // Read each entity
        for (int e = 0; e < aliveCount; e++) {
            EntityType type;
            file.read(reinterpret_cast<char*>(&type), sizeof(EntityType));
            
            float x, y;
            file.read(reinterpret_cast<char*>(&x), sizeof(float));
            file.read(reinterpret_cast<char*>(&y), sizeof(float));
            
            int id = entities.count++;
            entities.type[id] = type;
            entities.x[id] = x;
            entities.y[id] = y;
            entities.alive[id] = true;
            
            file.read(reinterpret_cast<char*>(&entities.vx[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.vy[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.angle[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.energy[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.health[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.reserve[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.growthStage[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.size[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.maxSpeed[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.visionRange[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.visionAngle[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.signalA[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.signalB[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.attackCooldown[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.speedPenaltyTimer[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.anchorX[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.anchorY[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.mass[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.age[id]), sizeof(int));
            file.read(reinterpret_cast<char*>(&entities.visionRays[id]), sizeof(int));
            file.read(reinterpret_cast<char*>(&entities.split[id]), sizeof(float));
            file.read(reinterpret_cast<char*>(&entities.splitCount[id]), sizeof(int));
            file.read(reinterpret_cast<char*>(&entities.killCount[id]), sizeof(int));
            file.read(reinterpret_cast<char*>(&entities.uniqueIds[id]), sizeof(uint64_t));
            
            // Read neural network for creatures
            if (type == EntityType::Predator || type == EntityType::Prey) {
                auto& nn = entities.brains[id];
                file.read(reinterpret_cast<char*>(&nn.numInputs), sizeof(int));
                file.read(reinterpret_cast<char*>(&nn.numOutputs), sizeof(int));
                file.read(reinterpret_cast<char*>(&nn.numHidden), sizeof(int));
                file.read(reinterpret_cast<char*>(&nn.numConnections), sizeof(int));
                file.read(reinterpret_cast<char*>(&nn.uniqueId), sizeof(uint64_t));
                file.read(reinterpret_cast<char*>(nn.connections), sizeof(NeuralNetwork::Connection) * nn.numConnections);
                file.read(reinterpret_cast<char*>(nn.biases), sizeof(nn.biases));
                memset(nn.activations, 0, sizeof(nn.activations));
            }
        }
        
        // Read next IDs
        file.read(reinterpret_cast<char*>(&EntityData::nextEntityId), sizeof(uint64_t));
        file.read(reinterpret_cast<char*>(&NeuralNetwork::nextUniqueId), sizeof(uint64_t));
        
        file.close();
        
        // Clear history and update stats
        history.clear();
        updateStats();
        
        return true;
    }
};
// ============================================================================
// RENDERER
// ============================================================================

class Renderer {
public:
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;
    TTF_Font *font = nullptr, *smallFont = nullptr, *tinyFont = nullptr;
    float cameraX = 0, cameraY = 0, zoom = 1.0f;
    bool isDragging = false;
    int dragStartX = 0, dragStartY = 0;
    float dragStartCamX = 0, dragStartCamY = 0;
    uint64_t selectedEntityUniqueId = 0;
    float simulationSpeed = 1.0f;
    int mouseX = 0, mouseY = 0;  // Current mouse position for tooltips
    
    // Config sliders
    float cfgPredators, cfgPrey, cfgPlants, cfgWorldSize;
    float cfgMaxPredators, cfgMaxPrey, cfgMaxPlants, cfgMaxFood;
    float cfgPredAttackDamage, cfgPredAttackCooldown, cfgPredAttackThreshold;
    float cfgPreyAttackDamage, cfgPreyAttackCooldown, cfgPreyAttackThreshold;
    float cfgSpeedPenaltyTime, cfgSpeedPenaltyFactor;
    float cfgPreyAllyRadius, cfgPreyAllyDamageBonus, cfgKillShareRange, cfgKillSharePercent;
    float cfgPreyEnergyValue;
    float cfgPlantGrowthRate, cfgPlantSpreadChance, cfgPlantEnergyValue, cfgPlantMinGrowth, cfgRandomPlantSpawn;
    float cfgPlantDensityRadius, cfgPlantMaxDensity, cfgPlantSpreadRadius;
    float cfgFoodDecayRate, cfgFoodEnergyValue;
    float cfgPreyEatRate, cfgPredatorEatRate;
    float cfgSplitThreshold, cfgSplitHealthThresh, cfgSplitEnergyThresh, cfgOffspringEnergy, cfgOffspringReserve;
    float cfgMutationRate, cfgWeightMutStrength, cfgStructuralMutChance, cfgNeuronAddChance;
    float cfgHealthRegenThreshold;
    float cfgMaxReserve, cfgReserveDecay, cfgMetabolismRate, cfgMetabolismCost;
    float cfgPredHealthDecay, cfgPreyHealthDecay;  // Starvation health decay rates
    float cfgPredBaseEnergy, cfgPredSpeedEnergy, cfgPreyBaseEnergy, cfgPreySpeedEnergy;
    float cfgPredVisionRange, cfgPreyVisionRange;  // Vision range config
    
    ConfigTab currentTab = ConfigTab::Population;
    std::vector<std::vector<Slider>> tabSliders;
    int tabBarY = 260;  // Will be updated during render
    
    SDL_Color predatorColor = {239, 68, 68, 255}, preyColor = {59, 130, 246, 255};
    SDL_Color plantColor = {34, 197, 94, 255}, foodColor = {168, 85, 247, 255};
    SDL_Color bgColor = {10, 14, 26, 255}, gridColor = {26, 31, 46, 255};
    SDL_Color panelColor = {20, 24, 36, 255}, panelBorderColor = {50, 60, 80, 255};
    SDL_Color tabActiveColor = {60, 80, 120, 255}, tabInactiveColor = {35, 40, 55, 255};
    
    bool init() {
        if (SDL_Init(SDL_INIT_VIDEO) < 0) return false;
        if (TTF_Init() < 0) return false;
        
        window = SDL_CreateWindow("Evolving AIs v3.0", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
            g_config.viewportWidth, g_config.viewportHeight, SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE);
        if (!window) return false;
        
        renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
        if (!renderer) return false;
        SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_BLEND);
        
        const char* paths[] = {"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc", "/opt/homebrew/share/fonts/dejavu/DejaVuSans.ttf",
            "C:\\Windows\\Fonts\\arial.ttf"};
        for (auto p : paths) {
            font = TTF_OpenFont(p, 14);
            if (font) { smallFont = TTF_OpenFont(p, 11); tinyFont = TTF_OpenFont(p, 9); break; }
        }
        
        initConfigValues();
        initSliders();
        return true;
    }
    
    void initConfigValues() {
        cfgPredators = g_config.initialPredators; cfgPrey = g_config.initialPrey;
        cfgPlants = g_config.initialPlants; cfgWorldSize = g_config.worldWidth;
        cfgMaxPredators = g_config.maxPredators; cfgMaxPrey = g_config.maxPrey;
        cfgMaxPlants = g_config.maxPlants; cfgMaxFood = g_config.maxFood;
        cfgPredAttackDamage = g_config.predatorAttackDamage;
        cfgPredAttackCooldown = g_config.predatorAttackCooldown;
        cfgPredAttackThreshold = g_config.predatorAttackThreshold;
        cfgPreyAttackDamage = g_config.preyAttackDamage;
        cfgPreyAttackCooldown = g_config.preyAttackCooldown;
        cfgPreyAttackThreshold = g_config.preyAttackThreshold;
        cfgSpeedPenaltyTime = g_config.speedPenaltyTime;
        cfgSpeedPenaltyFactor = g_config.speedPenaltyFactor;
        cfgPreyAllyRadius = g_config.preyAllyRadius;
        cfgPreyAllyDamageBonus = g_config.preyAllyDamageBonus;
        cfgKillShareRange = g_config.killShareRange;
        cfgKillSharePercent = g_config.killSharePercent;
        cfgPreyEnergyValue = g_config.preyEnergyValue;
        cfgPlantGrowthRate = g_config.plantGrowthRate; cfgPlantSpreadChance = g_config.plantSpreadChance;
        cfgPlantEnergyValue = g_config.plantEnergyValue; cfgPlantMinGrowth = g_config.plantMinGrowthToEat;
        cfgRandomPlantSpawn = g_config.randomPlantSpawnChance;
        cfgPlantDensityRadius = g_config.plantDensityRadius;
        cfgPlantMaxDensity = g_config.plantMaxDensity;
        cfgPlantSpreadRadius = g_config.plantSpreadRadius;
        cfgFoodDecayRate = g_config.foodDecayRate;
        cfgFoodEnergyValue = g_config.foodEnergyValue;
        cfgPreyEatRate = g_config.preyEatRate;
        cfgPredatorEatRate = g_config.predatorEatRate;
        cfgSplitThreshold = g_config.splitThreshold;
        cfgSplitHealthThresh = g_config.splitHealthThreshold;
        cfgSplitEnergyThresh = g_config.splitEnergyThreshold;
        cfgOffspringEnergy = g_config.offspringEnergyBonus;
        cfgOffspringReserve = g_config.offspringReserve;
        cfgMutationRate = g_config.mutationRate; cfgWeightMutStrength = g_config.weightMutationStrength;
        cfgStructuralMutChance = g_config.structuralMutationChance; cfgNeuronAddChance = g_config.neuronAddChance;
        cfgHealthRegenThreshold = g_config.healthRegenThreshold;
        cfgMaxReserve = g_config.maxReserve; cfgReserveDecay = g_config.reserveDecayRate;
        cfgMetabolismRate = g_config.metabolismRate;
        cfgMetabolismCost = g_config.metabolismCost;
        cfgPredHealthDecay = g_config.predatorHealthDecay;
        cfgPreyHealthDecay = g_config.preyHealthDecay;
        cfgPredBaseEnergy = g_config.predatorBaseEnergyCost; cfgPredSpeedEnergy = g_config.predatorSpeedEnergyCost;
        cfgPreyBaseEnergy = g_config.preyBaseEnergyCost; cfgPreySpeedEnergy = g_config.preySpeedEnergyCost;
        cfgPredVisionRange = g_config.predatorVisionRange;
        cfgPreyVisionRange = g_config.preyVisionRange;
    }
    
    void initSliders() {
        tabSliders.clear();
        tabSliders.resize(6);
        int px = g_config.simViewWidth + 10, sy = 290, sw = g_config.sidePanelWidth - 20, sp = 34;
        
        // Population tab - initial counts and max pool sizes
        tabSliders[0].emplace_back(px, sy, sw, 20, 1, 10, &simulationSpeed, "Sim Speed", true);
        tabSliders[0].emplace_back(px, sy+sp, sw, 20, 10, 500, &cfgPredators, "Init Pred", true);
        tabSliders[0].emplace_back(px, sy+sp*2, sw, 20, 20, 2000, &cfgPrey, "Init Prey", true);
        tabSliders[0].emplace_back(px, sy+sp*3, sw, 20, 50, 3000, &cfgPlants, "Init Plants", true);
        tabSliders[0].emplace_back(px, sy+sp*4, sw, 20, 500, 5000, &cfgWorldSize, "World Size", true);
        tabSliders[0].emplace_back(px, sy+sp*5, sw, 20, 100, 100000, &cfgMaxPredators, "Max Pred", true);
        tabSliders[0].emplace_back(px, sy+sp*6, sw, 20, 100, 100000, &cfgMaxPrey, "Max Prey", true);
        tabSliders[0].emplace_back(px, sy+sp*7, sw, 20, 100, 100000, &cfgMaxPlants, "Max Plants", true);
        tabSliders[0].emplace_back(px, sy+sp*8, sw, 20, 100, 100000, &cfgMaxFood, "Max Food", true);
        
        // Combat tab - burst damage with directional attacks
        tabSliders[1].emplace_back(px, sy, sw, 20, 10, 150, &cfgPredAttackDamage, "Pred Damage", false, 0);
        tabSliders[1].emplace_back(px, sy+sp, sw, 20, 0.1f, 2.0f, &cfgPredAttackCooldown, "Pred Cooldown", false, 2);
        tabSliders[1].emplace_back(px, sy+sp*2, sw, 20, 0.0f, 1.0f, &cfgPredAttackThreshold, "Pred Aim (dot)", false, 2);
        tabSliders[1].emplace_back(px, sy+sp*3, sw, 20, 5, 50, &cfgPreyAttackDamage, "Prey Damage", false, 0);
        tabSliders[1].emplace_back(px, sy+sp*4, sw, 20, 0.1f, 3.0f, &cfgPreyAttackCooldown, "Prey Cooldown", false, 2);
        tabSliders[1].emplace_back(px, sy+sp*5, sw, 20, 0.0f, 1.0f, &cfgPreyAttackThreshold, "Prey Aim (dot)", false, 2);
        tabSliders[1].emplace_back(px, sy+sp*6, sw, 20, 0.0f, 5.0f, &cfgSpeedPenaltyTime, "Hit Slow Time", false, 1);
        tabSliders[1].emplace_back(px, sy+sp*7, sw, 20, 0.0f, 1.0f, &cfgSpeedPenaltyFactor, "Hit Slow %", false, 2);
        tabSliders[1].emplace_back(px, sy+sp*8, sw, 20, 10, 150, &cfgPreyAllyRadius, "Prey Ally Radius", false, 0);
        tabSliders[1].emplace_back(px, sy+sp*9, sw, 20, 0, 20, &cfgPreyAllyDamageBonus, "Prey Ally Dmg+", false, 0);
        tabSliders[1].emplace_back(px, sy+sp*10, sw, 20, 10, 150, &cfgPreyEnergyValue, "Prey Kill Reserve", false, 0);
        tabSliders[1].emplace_back(px, sy+sp*11, sw, 20, 0, 150, &cfgKillShareRange, "Kill Share Range", false, 0);
        tabSliders[1].emplace_back(px, sy+sp*12, sw, 20, 0, 1.0f, &cfgKillSharePercent, "Kill Share %", false, 2);
        
        // Plants tab (per second values)
        tabSliders[2].emplace_back(px, sy, sw, 20, 0, 100, &cfgPlantGrowthRate, "Growth/s", false, 0);
        tabSliders[2].emplace_back(px, sy+sp, sw, 20, 0, 5, &cfgPlantSpreadChance, "Spread/s", false, 1);
        tabSliders[2].emplace_back(px, sy+sp*2, sw, 20, 10, 80, &cfgPlantEnergyValue, "Plant Reserve", false, 0);
        tabSliders[2].emplace_back(px, sy+sp*3, sw, 20, 0, 80, &cfgPlantMinGrowth, "Min Growth", false, 0);
        tabSliders[2].emplace_back(px, sy+sp*4, sw, 20, 0, 30, &cfgRandomPlantSpawn, "Random Spawn/s", false, 0);
        tabSliders[2].emplace_back(px, sy+sp*5, sw, 20, 10, 200, &cfgPreyEatRate, "Prey Eat/s", false, 0);
        tabSliders[2].emplace_back(px, sy+sp*6, sw, 20, 10, 100, &cfgFoodEnergyValue, "Food Reserve", false, 0);
        tabSliders[2].emplace_back(px, sy+sp*7, sw, 20, 0, 30, &cfgFoodDecayRate, "Food Decay/s", false, 0);
        tabSliders[2].emplace_back(px, sy+sp*8, sw, 20, 10, 200, &cfgPredatorEatRate, "Pred Eat/s", false, 0);
        tabSliders[2].emplace_back(px, sy+sp*9, sw, 20, 10, 100, &cfgPlantDensityRadius, "Density Radius", false, 0);
        tabSliders[2].emplace_back(px, sy+sp*10, sw, 20, 1, 30, &cfgPlantMaxDensity, "Max Density", false, 0);
        tabSliders[2].emplace_back(px, sy+sp*11, sw, 20, 10, 100, &cfgPlantSpreadRadius, "Spread Radius", false, 0);
        
        // Repro tab - split-based reproduction
        tabSliders[3].emplace_back(px, sy, sw, 20, 1, 200, &cfgSplitThreshold, "Split Capacity", false, 0);
        tabSliders[3].emplace_back(px, sy+sp, sw, 20, 0, 100, &cfgSplitHealthThresh, "Split Health Req", false, 0);
        tabSliders[3].emplace_back(px, sy+sp*2, sw, 20, 0, 100, &cfgSplitEnergyThresh, "Split Energy Req", false, 0);
        tabSliders[3].emplace_back(px, sy+sp*3, sw, 20, 0, 50, &cfgOffspringEnergy, "Offspring E+", false, 0);
        tabSliders[3].emplace_back(px, sy+sp*4, sw, 20, 10, 150, &cfgOffspringReserve, "Offspring Reserve", false, 0);
        
        tabSliders[4].emplace_back(px, sy, sw, 20, 0.01f, 0.5f, &cfgMutationRate, "Mutation Rate", false, 2);
        tabSliders[4].emplace_back(px, sy+sp, sw, 20, 0.05f, 0.5f, &cfgWeightMutStrength, "Weight Str", false, 2);
        tabSliders[4].emplace_back(px, sy+sp*2, sw, 20, 0, 0.2f, &cfgStructuralMutChance, "Struct Mut %", false, 2);
        tabSliders[4].emplace_back(px, sy+sp*3, sw, 20, 0, 0.5f, &cfgNeuronAddChance, "Neuron Add %", false, 2);
        
        // Energy tab - three resource system and movement costs
        tabSliders[5].emplace_back(px, sy, sw, 20, 50, 300, &cfgMaxReserve, "Max Reserve", false, 0);
        tabSliders[5].emplace_back(px, sy+sp, sw, 20, 0, 10, &cfgReserveDecay, "Reserve Decay/s", false, 1);
        tabSliders[5].emplace_back(px, sy+sp*2, sw, 20, 5, 100, &cfgMetabolismRate, "Metabolism/s", false, 0);
        tabSliders[5].emplace_back(px, sy+sp*3, sw, 20, 0.1f, 5, &cfgMetabolismCost, "Metabolism Cost", false, 1);
        tabSliders[5].emplace_back(px, sy+sp*4, sw, 20, 0, 100, &cfgHealthRegenThreshold, "Regen E Thresh", false, 0);
        tabSliders[5].emplace_back(px, sy+sp*5, sw, 20, 0, 10, &cfgPredHealthDecay, "Pred Starve/s", false, 1);
        tabSliders[5].emplace_back(px, sy+sp*6, sw, 20, 0, 10, &cfgPreyHealthDecay, "Prey Starve/s", false, 1);
        tabSliders[5].emplace_back(px, sy+sp*7, sw, 20, 0, 5, &cfgPredBaseEnergy, "Pred Base/s", false, 1);
        tabSliders[5].emplace_back(px, sy+sp*8, sw, 20, 0, 15, &cfgPredSpeedEnergy, "Pred Speed/s", false, 1);
        tabSliders[5].emplace_back(px, sy+sp*9, sw, 20, 0, 5, &cfgPreyBaseEnergy, "Prey Base/s", false, 1);
        tabSliders[5].emplace_back(px, sy+sp*10, sw, 20, 0, 15, &cfgPreySpeedEnergy, "Prey Speed/s", false, 1);
        tabSliders[5].emplace_back(px, sy+sp*11, sw, 20, 50, 400, &cfgPredVisionRange, "Pred Vision", false, 0);
        tabSliders[5].emplace_back(px, sy+sp*12, sw, 20, 50, 400, &cfgPreyVisionRange, "Prey Vision", false, 0);
    }
    
    void applyConfig() {
        g_config.initialPredators = cfgPredators; g_config.initialPrey = cfgPrey;
        g_config.initialPlants = cfgPlants; g_config.worldWidth = g_config.worldHeight = cfgWorldSize;
        g_config.maxPredators = static_cast<int>(cfgMaxPredators);
        g_config.maxPrey = static_cast<int>(cfgMaxPrey);
        g_config.maxPlants = static_cast<int>(cfgMaxPlants);
        g_config.maxFood = static_cast<int>(cfgMaxFood);
        applyLiveConfig();
    }
    
    void applyLiveConfig() {
        // Burst damage combat system
        g_config.predatorAttackDamage = cfgPredAttackDamage;
        g_config.predatorAttackCooldown = cfgPredAttackCooldown;
        g_config.predatorAttackThreshold = cfgPredAttackThreshold;
        g_config.preyAttackDamage = cfgPreyAttackDamage;
        g_config.preyAttackCooldown = cfgPreyAttackCooldown;
        g_config.preyAttackThreshold = cfgPreyAttackThreshold;
        g_config.speedPenaltyTime = cfgSpeedPenaltyTime;
        g_config.speedPenaltyFactor = cfgSpeedPenaltyFactor;
        g_config.preyAllyRadius = cfgPreyAllyRadius;
        g_config.preyAllyDamageBonus = cfgPreyAllyDamageBonus;
        g_config.killShareRange = cfgKillShareRange;
        g_config.killSharePercent = cfgKillSharePercent;
        g_config.preyEnergyValue = cfgPreyEnergyValue;
        g_config.plantGrowthRate = cfgPlantGrowthRate; g_config.plantSpreadChance = cfgPlantSpreadChance;
        g_config.plantEnergyValue = cfgPlantEnergyValue; g_config.plantMinGrowthToEat = cfgPlantMinGrowth;
        g_config.randomPlantSpawnChance = cfgRandomPlantSpawn;
        g_config.plantDensityRadius = cfgPlantDensityRadius;
        g_config.plantMaxDensity = static_cast<int>(cfgPlantMaxDensity);
        g_config.plantSpreadRadius = cfgPlantSpreadRadius;
        g_config.foodDecayRate = cfgFoodDecayRate;
        g_config.foodEnergyValue = cfgFoodEnergyValue;
        g_config.preyEatRate = cfgPreyEatRate;
        g_config.predatorEatRate = cfgPredatorEatRate;
        // Split-based reproduction
        g_config.splitThreshold = cfgSplitThreshold;
        g_config.splitHealthThreshold = cfgSplitHealthThresh;
        g_config.splitEnergyThreshold = cfgSplitEnergyThresh;
        g_config.offspringEnergyBonus = cfgOffspringEnergy;
        g_config.offspringReserve = cfgOffspringReserve;
        g_config.mutationRate = cfgMutationRate; g_config.weightMutationStrength = cfgWeightMutStrength;
        g_config.structuralMutationChance = cfgStructuralMutChance; g_config.neuronAddChance = cfgNeuronAddChance;
        // Reserve system
        g_config.maxReserve = cfgMaxReserve; g_config.reserveDecayRate = cfgReserveDecay;
        g_config.metabolismRate = cfgMetabolismRate;
        g_config.metabolismCost = cfgMetabolismCost;
        g_config.healthRegenThreshold = cfgHealthRegenThreshold;
        g_config.predatorHealthDecay = cfgPredHealthDecay;
        g_config.preyHealthDecay = cfgPreyHealthDecay;
        // Energy costs
        g_config.predatorBaseEnergyCost = cfgPredBaseEnergy; g_config.predatorSpeedEnergyCost = cfgPredSpeedEnergy;
        g_config.preyBaseEnergyCost = cfgPreyBaseEnergy; g_config.preySpeedEnergyCost = cfgPreySpeedEnergy;
        // Vision range
        g_config.predatorVisionRange = cfgPredVisionRange;
        g_config.preyVisionRange = cfgPreyVisionRange;
        // Max pool sizes update live (affects spawning immediately)
        g_config.maxPredators = static_cast<int>(cfgMaxPredators);
        g_config.maxPrey = static_cast<int>(cfgMaxPrey);
        g_config.maxPlants = static_cast<int>(cfgMaxPlants);
        g_config.maxFood = static_cast<int>(cfgMaxFood);
    }
    
    void cleanup() {
        if (tinyFont) TTF_CloseFont(tinyFont);
        if (smallFont) TTF_CloseFont(smallFont);
        if (font) TTF_CloseFont(font);
        if (renderer) SDL_DestroyRenderer(renderer);
        if (window) SDL_DestroyWindow(window);
        TTF_Quit(); SDL_Quit();
    }
    
    void worldToScreen(float wx, float wy, int& sx, int& sy) {
        sx = g_config.simViewWidth/2 + (wx - cameraX) * zoom;
        sy = g_config.viewportHeight/2 + (wy - cameraY) * zoom;
    }
    void screenToWorld(int sx, int sy, float& wx, float& wy) {
        wx = cameraX + (sx - g_config.simViewWidth/2) / zoom;
        wy = cameraY + (sy - g_config.viewportHeight/2) / zoom;
    }
    
    int findEntityAt(int sx, int sy, Simulation& sim) {
        float wx, wy; screenToWorld(sx, sy, wx, wy);
        int best = -1; float bd = 20;
        for (int i = 0; i < sim.entities.count; i++) {
            if (!sim.entities.alive[i]) continue;
            auto t = sim.entities.type[i];
            if (t != EntityType::Predator && t != EntityType::Prey) continue;
            float d = std::sqrt((sim.entities.x[i]-wx)*(sim.entities.x[i]-wx) + 
                               (sim.entities.y[i]-wy)*(sim.entities.y[i]-wy));
            if (d < bd) { bd = d; best = i; }
        }
        return best;
    }
    
    void handleEvent(SDL_Event& e, Simulation& sim, bool& paused) {
        if (e.type == SDL_MOUSEBUTTONDOWN && e.button.button == SDL_BUTTON_LEFT) {
            int mx = e.button.x, my = e.button.y;
            // Tab click detection - use stored Y position with generous hit area
            int tabH = 28;
            if (my >= tabBarY - 5 && my <= tabBarY + tabH && mx >= g_config.simViewWidth) {
                int tw = g_config.sidePanelWidth / 6;
                int ti = (mx - g_config.simViewWidth) / tw;
                if (ti >= 0 && ti < 6) { currentTab = (ConfigTab)ti; return; }
            } else if (mx < g_config.simViewWidth) {
                int ce = findEntityAt(mx, my, sim);
                if (ce >= 0) selectedEntityUniqueId = sim.entities.uniqueIds[ce];
                else { selectedEntityUniqueId = 0; isDragging = true;
                    dragStartX = mx; dragStartY = my; dragStartCamX = cameraX; dragStartCamY = cameraY; }
            }
            for (auto& s : tabSliders[(int)currentTab]) s.handleMouse(mx, my, true);
        }
        else if (e.type == SDL_MOUSEBUTTONUP && e.button.button == SDL_BUTTON_LEFT) {
            isDragging = false;
            for (auto& s : tabSliders[(int)currentTab]) s.handleMouse(e.button.x, e.button.y, false);
            applyLiveConfig();
        }
        else if (e.type == SDL_MOUSEMOTION) {
            mouseX = e.motion.x;
            mouseY = e.motion.y;
            if (isDragging) {
                cameraX = dragStartCamX - (e.motion.x - dragStartX) / zoom;
                cameraY = dragStartCamY - (e.motion.y - dragStartY) / zoom;
            }
            for (auto& s : tabSliders[(int)currentTab]) if (s.dragging) s.handleMouse(e.motion.x, e.motion.y, true);
        }
        else if (e.type == SDL_MOUSEWHEEL) {
            int mx, my; SDL_GetMouseState(&mx, &my);
            if (mx < g_config.simViewWidth) {
                float wx, wy; screenToWorld(mx, my, wx, wy);
                zoom *= e.wheel.y > 0 ? 1.15f : 0.87f;
                zoom = std::clamp(zoom, 0.1f, 5.0f);
                float nwx, nwy; screenToWorld(mx, my, nwx, nwy);
                cameraX += wx - nwx; cameraY += wy - nwy;
            }
        }
        else if (e.type == SDL_WINDOWEVENT && e.window.event == SDL_WINDOWEVENT_RESIZED) {
            g_config.viewportWidth = e.window.data1; g_config.viewportHeight = e.window.data2;
            g_config.updateSimViewWidth(); initSliders();
        }
    }
    
    void drawText(const char* t, int x, int y, SDL_Color c, TTF_Font* f) {
        if (!f) return;
        SDL_Surface* s = TTF_RenderText_Blended(f, t, c);
        if (s) {
            SDL_Texture* tx = SDL_CreateTextureFromSurface(renderer, s);
            if (tx) { SDL_Rect r = {x, y, s->w, s->h}; SDL_RenderCopy(renderer, tx, nullptr, &r); SDL_DestroyTexture(tx); }
            SDL_FreeSurface(s);
        }
    }
    
    void drawCircle(int cx, int cy, int r, SDL_Color c) {
        SDL_SetRenderDrawColor(renderer, c.r, c.g, c.b, c.a);
        for (int y = -r; y <= r; y++) {
            int x = std::sqrt(r*r - y*y);
            SDL_RenderDrawLine(renderer, cx-x, cy+y, cx+x, cy+y);
        }
    }
    
    void drawCircleOutline(int cx, int cy, int r) {
        for (int i = 0; i < 32; i++) {
            float a1 = i * 6.28318f / 32, a2 = (i+1) * 6.28318f / 32;
            SDL_RenderDrawLine(renderer, cx + r*std::cos(a1), cy + r*std::sin(a1),
                              cx + r*std::cos(a2), cy + r*std::sin(a2));
        }
    }
    
    void drawTriangle(int cx, int cy, int sz, float a, SDL_Color c) {
        SDL_SetRenderDrawColor(renderer, c.r, c.g, c.b, c.a);
        int x1 = cx + sz*std::cos(a), y1 = cy + sz*std::sin(a);
        int x2 = cx + sz*std::cos(a+2.356f), y2 = cy + sz*std::sin(a+2.356f);
        int x3 = cx + sz*std::cos(a-2.356f), y3 = cy + sz*std::sin(a-2.356f);
        int minY = std::min({y1,y2,y3}), maxY = std::max({y1,y2,y3});
        for (int y = minY; y <= maxY; y++) {
            int minX = 10000, maxX = -10000;
            auto edge = [&](int ax, int ay, int bx, int by) {
                if ((ay <= y && by > y) || (by <= y && ay > y)) {
                    int x = ax + (y-ay) * (bx-ax) / (by-ay);
                    minX = std::min(minX, x); maxX = std::max(maxX, x);
                }
            };
            edge(x1,y1,x2,y2); edge(x2,y2,x3,y3); edge(x3,y3,x1,y1);
            if (minX <= maxX) SDL_RenderDrawLine(renderer, minX, y, maxX, y);
        }
    }
    
    void renderSlider(Slider& s) {
        SDL_SetRenderDrawColor(renderer, 40, 45, 60, 255);
        SDL_Rect tr = {s.x, s.y + 8, s.width, 4}; SDL_RenderFillRect(renderer, &tr);
        int fw = s.getNormalized() * s.width;
        SDL_SetRenderDrawColor(renderer, 80, 140, 200, 255);
        SDL_Rect fr = {s.x, s.y + 8, fw, 4}; SDL_RenderFillRect(renderer, &fr);
        SDL_SetRenderDrawColor(renderer, 200, 200, 200, 255);
        SDL_Rect hr = {s.x + fw - 6, s.y + 4, 12, 12}; SDL_RenderFillRect(renderer, &hr);
        char buf[64];
        if (s.isInteger) snprintf(buf, 64, "%s: %d", s.label.c_str(), (int)*s.value);
        else if (s.decimals == 0) snprintf(buf, 64, "%s: %.0f", s.label.c_str(), *s.value);
        else if (s.decimals == 1) snprintf(buf, 64, "%s: %.1f", s.label.c_str(), *s.value);
        else if (s.decimals == 3) snprintf(buf, 64, "%s: %.3f", s.label.c_str(), *s.value);
        else snprintf(buf, 64, "%s: %.2f", s.label.c_str(), *s.value);
        drawText(buf, s.x, s.y - 15, {200,200,200,255}, tinyFont);
    }
    
    void render(Simulation& sim, bool paused, float fps, const std::string& message = "") {
        SDL_SetRenderDrawColor(renderer, bgColor.r, bgColor.g, bgColor.b, 255);
        SDL_RenderClear(renderer);
        renderSimulation(sim);
        renderNeuralNetworkOverlay(sim);
        renderSidePanel(sim, paused, fps);
        
        // Display save/load message if present
        if (!message.empty()) {
            // Draw semi-transparent background
            SDL_SetRenderDrawColor(renderer, 0, 0, 0, 180);
            SDL_Rect msgBg = {10, g_config.viewportHeight - 40, 350, 30};
            SDL_RenderFillRect(renderer, &msgBg);
            
            // Draw message
            SDL_Color msgColor = {100, 255, 150, 255};
            if (message.find("Failed") != std::string::npos) {
                msgColor = {255, 100, 100, 255};
            }
            drawText(message.c_str(), 20, g_config.viewportHeight - 32, msgColor, font);
        }
        
        SDL_RenderPresent(renderer);
    }
    
    void renderSimulation(Simulation& sim) {
        SDL_Rect clip = {0, 0, g_config.simViewWidth, g_config.viewportHeight};
        SDL_RenderSetClipRect(renderer, &clip);
        
        SDL_SetRenderDrawColor(renderer, gridColor.r, gridColor.g, gridColor.b, 255);
        for (int x = 0; x <= g_config.worldWidth; x += 100) {
            int sx1, sy1, sx2, sy2;
            worldToScreen(x, 0, sx1, sy1); worldToScreen(x, g_config.worldHeight, sx2, sy2);
            SDL_RenderDrawLine(renderer, sx1, sy1, sx2, sy2);
        }
        for (int y = 0; y <= g_config.worldHeight; y += 100) {
            int sx1, sy1, sx2, sy2;
            worldToScreen(0, y, sx1, sy1); worldToScreen(g_config.worldWidth, y, sx2, sy2);
            SDL_RenderDrawLine(renderer, sx1, sy1, sx2, sy2);
        }
        
        SDL_SetRenderDrawColor(renderer, 100, 100, 100, 255);
        int bx1, by1, bx2, by2;
        worldToScreen(0, 0, bx1, by1); worldToScreen(g_config.worldWidth, g_config.worldHeight, bx2, by2);
        SDL_Rect wr = {bx1, by1, bx2-bx1, by2-by1}; SDL_RenderDrawRect(renderer, &wr);
        
        int selIdx = selectedEntityUniqueId ? sim.entities.findByUniqueId(selectedEntityUniqueId) : -1;
        
        // Render vision cone for selected entity BEFORE drawing entities
        if (selIdx >= 0) {
            renderVisionCone(sim, selIdx);
        }
        
        for (int i = 0; i < sim.entities.count; i++) {
            if (!sim.entities.alive[i]) continue;
            int sx, sy; worldToScreen(sim.entities.x[i], sim.entities.y[i], sx, sy);
            int sz = std::max(2, (int)(sim.entities.size[i] * zoom));
            if (sx < -sz || sx > g_config.simViewWidth + sz || sy < -sz || sy > g_config.viewportHeight + sz) continue;
            
            if (i == selIdx) { SDL_SetRenderDrawColor(renderer, 255, 255, 0, 255); drawCircleOutline(sx, sy, sz + 4); }
            
            SDL_Color c;
            EntityType et = sim.entities.type[i];
            switch (et) {
                case EntityType::Predator: c = predatorColor; c.a = std::max(50, (int)(sim.entities.health[i]*2.55f));
                    drawTriangle(sx, sy, sz, sim.entities.angle[i], c); break;
                case EntityType::Prey: c = preyColor; c.a = std::max(50, (int)(sim.entities.health[i]*2.55f));
                    drawCircle(sx, sy, sz, c); break;
                case EntityType::Plant: c = plantColor; c.a = 100 + sim.entities.growthStage[i]*1.55f;
                    drawCircle(sx, sy, sz, c); break;
                case EntityType::Food: drawCircle(sx, sy, sz, foodColor); break;
                default: break;
            }
            
            // Draw signal indicators AFTER entity - small colored dots beside the entity
            // Only show when zoomed in enough (zoom > 0.5) and signal is strong (> 0.3)
            if ((et == EntityType::Predator || et == EntityType::Prey) && zoom > 0.5f) {
                float sigA = sim.entities.signalA[i];
                float sigB = sim.entities.signalB[i];
                
                // Signal A - small cyan dot to the upper-left
                if (sigA > 0.3f) {
                    int dotSize = std::max(2, (int)(3 * zoom));
                    int alpha = (int)(100 + sigA * 155);
                    drawCircle(sx - sz - 3, sy - sz - 3, dotSize, {0, 220, 220, (Uint8)alpha});
                }
                
                // Signal B - small magenta dot to the upper-right
                if (sigB > 0.3f) {
                    int dotSize = std::max(2, (int)(3 * zoom));
                    int alpha = (int)(100 + sigB * 155);
                    drawCircle(sx + sz + 3, sy - sz - 3, dotSize, {255, 80, 220, (Uint8)alpha});
                }
            }
        }
        SDL_RenderSetClipRect(renderer, nullptr);
    }
    
    void renderVisionCone(Simulation& sim, int idx) {
        if (sim.entities.type[idx] != EntityType::Predator && sim.entities.type[idx] != EntityType::Prey) return;
        
        float ex = sim.entities.x[idx], ey = sim.entities.y[idx];
        float ea = sim.entities.angle[idx];
        float range = sim.entities.visionRange[idx];
        float va = sim.entities.visionAngle[idx];
        float halfVa = va / 2.0f;
        
        int sx, sy;
        worldToScreen(ex, ey, sx, sy);
        
        // Draw the overall vision cone arc (subtle background)
        float leftAngle = ea - halfVa;
        float rightAngle = ea + halfVa;
        
        // Draw cone edges
        int edgeAlpha = 40;
        SDL_SetRenderDrawColor(renderer, 255, 255, 255, edgeAlpha);
        
        // Left edge of vision cone
        int lx, ly;
        worldToScreen(ex + std::cos(leftAngle) * range, ey + std::sin(leftAngle) * range, lx, ly);
        SDL_RenderDrawLine(renderer, sx, sy, lx, ly);
        
        // Right edge of vision cone
        int rx, ry;
        worldToScreen(ex + std::cos(rightAngle) * range, ey + std::sin(rightAngle) * range, rx, ry);
        SDL_RenderDrawLine(renderer, sx, sy, rx, ry);
        
        // Draw arc at the end of the cone
        int arcSegments = 20;
        for (int i = 0; i < arcSegments; i++) {
            float a1 = leftAngle + (rightAngle - leftAngle) * i / arcSegments;
            float a2 = leftAngle + (rightAngle - leftAngle) * (i + 1) / arcSegments;
            int ax1, ay1, ax2, ay2;
            worldToScreen(ex + std::cos(a1) * range, ey + std::sin(a1) * range, ax1, ay1);
            worldToScreen(ex + std::cos(a2) * range, ey + std::sin(a2) * range, ax2, ay2);
            SDL_RenderDrawLine(renderer, ax1, ay1, ax2, ay2);
        }
        
        // Draw 5 zone dividers and zone center rays
        float zoneWidth = va / 5.0f;
        
        // Get nearby entities to show what's detected
        std::vector<int> nearby;
        int gridRange = (int)(range / sim.grid.cellSize) + 1;
        sim.grid.getNearby(ex, ey, gridRange, nearby);
        
        // Colors for each entity type
        SDL_Color typeColors[4] = {
            predatorColor,  // Predator
            preyColor,      // Prey
            plantColor,     // Plant
            foodColor       // Food
        };
        
        for (int zone = 0; zone < 5; zone++) {
            float zoneMid = ea - halfVa + (zone + 0.5f) * zoneWidth;
            float zoneLeft = ea - halfVa + zone * zoneWidth;
            float zoneRight = ea - halfVa + (zone + 1) * zoneWidth;
            
            // Draw zone divider lines (subtle)
            if (zone > 0) {
                SDL_SetRenderDrawColor(renderer, 100, 100, 100, 30);
                int dx, dy;
                worldToScreen(ex + std::cos(zoneLeft) * range, ey + std::sin(zoneLeft) * range, dx, dy);
                SDL_RenderDrawLine(renderer, sx, sy, dx, dy);
            }
            
            // Find closest entity of each type in this zone
            float rangeSq = range * range;
            float sinThreshold = std::sin(zoneWidth * 0.6f);
            float zoneCos = std::cos(zoneMid);
            float zoneSin = std::sin(zoneMid);
            
            float closestDistSq[4] = {rangeSq + 1, rangeSq + 1, rangeSq + 1, rangeSq + 1};
            int closestId[4] = {-1, -1, -1, -1};
            
            for (int oid : nearby) {
                if (oid == idx || !sim.entities.alive[oid]) continue;
                
                EntityType ot = sim.entities.type[oid];
                int typeIdx = (int)ot - 1;
                if (typeIdx < 0 || typeIdx > 3) continue;
                
                float ox = sim.entities.x[oid] - ex, oy = sim.entities.y[oid] - ey;
                float dsq = ox*ox + oy*oy;
                if (dsq > rangeSq || dsq >= closestDistSq[typeIdx]) continue;
                
                float dot = ox * zoneCos + oy * zoneSin;
                if (dot <= 0) continue;
                
                float dist = std::sqrt(dsq);
                float angleOff = std::abs(ox * zoneSin - oy * zoneCos) / dist;
                if (angleOff > sinThreshold) continue;
                
                closestDistSq[typeIdx] = dsq;
                closestId[typeIdx] = oid;
            }
            
            // Draw rays to detected entities
            for (int t = 0; t < 4; t++) {
                if (closestId[t] >= 0) {
                    float dist = std::sqrt(closestDistSq[t]);
                    float intensity = 1.0f - dist / range;  // Closer = brighter
                    
                    int tx, ty;
                    worldToScreen(sim.entities.x[closestId[t]], sim.entities.y[closestId[t]], tx, ty);
                    
                    // Draw detection ray with type color
                    SDL_Color c = typeColors[t];
                    int alpha = (int)(60 + intensity * 140);
                    
                    // Draw a slightly thick ray (3 lines)
                    SDL_SetRenderDrawColor(renderer, c.r, c.g, c.b, alpha / 2);
                    SDL_RenderDrawLine(renderer, sx-1, sy, tx-1, ty);
                    SDL_RenderDrawLine(renderer, sx+1, sy, tx+1, ty);
                    SDL_SetRenderDrawColor(renderer, c.r, c.g, c.b, alpha);
                    SDL_RenderDrawLine(renderer, sx, sy, tx, ty);
                    
                    // Draw a small circle at the detection point
                    drawCircle(tx, ty, 4, {c.r, c.g, c.b, (Uint8)alpha});
                }
            }
            
            // Draw center ray for zone (very subtle, shows zone direction)
            SDL_SetRenderDrawColor(renderer, 80, 80, 80, 20);
            int cx, cy;
            worldToScreen(ex + std::cos(zoneMid) * range * 0.3f, ey + std::sin(zoneMid) * range * 0.3f, cx, cy);
            SDL_RenderDrawLine(renderer, sx, sy, cx, cy);
        }
    }
    
    void renderSidePanel(Simulation& sim, bool paused, float fps) {
        int px = g_config.simViewWidth;
        SDL_SetRenderDrawColor(renderer, panelColor.r, panelColor.g, panelColor.b, 255);
        SDL_Rect pr = {px, 0, g_config.sidePanelWidth, g_config.viewportHeight};
        SDL_RenderFillRect(renderer, &pr);
        SDL_SetRenderDrawColor(renderer, panelBorderColor.r, panelBorderColor.g, panelBorderColor.b, 255);
        SDL_RenderDrawLine(renderer, px, 0, px, g_config.viewportHeight);
        
        int y = 8; char buf[128];
        drawText("Statistics", px + 10, y, {255,255,255,255}, font); y += 20;
        snprintf(buf, 128, "Predators: %d", sim.predatorCount); drawText(buf, px+10, y, predatorColor, smallFont);
        snprintf(buf, 128, "Prey: %d", sim.preyCount); drawText(buf, px+170, y, preyColor, smallFont); y += 14;
        snprintf(buf, 128, "Plants: %d", sim.plantCount); drawText(buf, px+10, y, plantColor, smallFont);
        snprintf(buf, 128, "Food: %d", sim.foodCount); drawText(buf, px+170, y, foodColor, smallFont); y += 18;
        float simTimeSec = sim.simTime * Config::FIXED_TIMESTEP;
        snprintf(buf, 128, "Time: %.1fs  Resets: %d  FPS: %.0f", simTimeSec, sim.extinctions, fps);
        drawText(buf, px+10, y, {180,180,180,255}, tinyFont); y += 14;
        bool lodActive = (sim.predatorCount + sim.preyCount) > g_config.creatureLODThreshold;
        snprintf(buf, 128, "Status: %s  Speed: %dx%s", paused ? "PAUSED" : "RUNNING", (int)simulationSpeed,
                 lodActive ? "  [LOD]" : "");
        drawText(buf, px+10, y, paused ? SDL_Color{255,200,100,255} : 
                 (lodActive ? SDL_Color{255,180,100,255} : SDL_Color{100,255,100,255}), tinyFont); y += 20;
        
        drawText("Population History", px+10, y, {255,255,255,255}, font); y += 16;
        renderPopulationPlot(sim, px+10, y, g_config.sidePanelWidth-20, 100); y += 115;
        
        drawText("Config (live update, R=reset)", px+10, y, {200,200,200,255}, tinyFont); y += 14;
        tabBarY = y;  // Store actual tab position for click detection
        int tw = g_config.sidePanelWidth / 6;
        for (int i = 0; i < 6; i++) {
            SDL_Rect tr = {px + i*tw, y, tw-2, 22};
            SDL_SetRenderDrawColor(renderer, i == (int)currentTab ? tabActiveColor.r : tabInactiveColor.r,
                i == (int)currentTab ? tabActiveColor.g : tabInactiveColor.g,
                i == (int)currentTab ? tabActiveColor.b : tabInactiveColor.b, 255);
            SDL_RenderFillRect(renderer, &tr);
            drawText(tabNames[i], px + i*tw + 4, y + 4, {200,200,200,255}, tinyFont);
        }
        y += 28;
        
        for (auto& s : tabSliders[(int)currentTab]) renderSlider(s);
        
        int by = g_config.viewportHeight - 30;
        drawText("Drag:Pan | Scroll:Zoom | WASD:Move | Space:Pause | R:Reset", px+10, by, {100,100,100,255}, tinyFont);
        drawText("F5:Save | F9:Load | Click entity to inspect", px+10, by+12, {100,100,100,255}, tinyFont);
    }
    
    void renderPopulationPlot(Simulation& sim, int x, int y, int w, int h) {
        SDL_SetRenderDrawColor(renderer, 15, 18, 28, 255);
        SDL_Rect pr = {x, y, w, h}; SDL_RenderFillRect(renderer, &pr);
        SDL_SetRenderDrawColor(renderer, 50, 60, 80, 255); SDL_RenderDrawRect(renderer, &pr);
        
        auto& hist = sim.history;
        if (hist.predators.size() < 2) return;
        int maxV = hist.getMax(); if (maxV == 0) maxV = 1;
        
        auto drawLine = [&](const std::deque<int>& data, SDL_Color c) {
            SDL_SetRenderDrawColor(renderer, c.r, c.g, c.b, c.a);
            for (size_t i = 1; i < data.size(); i++) {
                int x1 = x + (i-1) * w / data.size(), y1 = y + h - data[i-1] * h / maxV;
                int x2 = x + i * w / data.size(), y2 = y + h - data[i] * h / maxV;
                SDL_RenderDrawLine(renderer, x1, y1, x2, y2);
            }
        };
        drawLine(hist.plants, plantColor); drawLine(hist.prey, preyColor);
        drawLine(hist.predators, predatorColor); drawLine(hist.food, foodColor);
        char buf[16]; snprintf(buf, 16, "%d", maxV); drawText(buf, x+2, y+2, {100,100,100,255}, tinyFont);
    }
    
    void renderNeuralNetworkOverlay(Simulation& sim) {
        if (!selectedEntityUniqueId) return;
        int idx = sim.entities.findByUniqueId(selectedEntityUniqueId);
        if (idx < 0) { selectedEntityUniqueId = 0; return; }
        
        // Taller overlay for better NN visualization (46 inputs need space)
        int ox = 10, oy = 10, ow = 420, oh = 680;
        
        // Draw semi-transparent background with gradient effect
        SDL_SetRenderDrawColor(renderer, 12, 16, 24, 245);
        SDL_Rect bg = {ox, oy, ow, oh}; SDL_RenderFillRect(renderer, &bg);
        
        // Draw border with glow effect
        SDL_SetRenderDrawColor(renderer, 40, 60, 90, 255);
        SDL_Rect border1 = {ox-1, oy-1, ow+2, oh+2}; SDL_RenderDrawRect(renderer, &border1);
        SDL_SetRenderDrawColor(renderer, 70, 100, 140, 255);
        SDL_RenderDrawRect(renderer, &bg);
        
        // Header section with entity info
        auto t = sim.entities.type[idx];
        SDL_Color tc = t == EntityType::Predator ? predatorColor : preyColor;
        
        // Draw header background
        SDL_SetRenderDrawColor(renderer, tc.r/4, tc.g/4, tc.b/4, 200);
        SDL_Rect headerBg = {ox+2, oy+2, ow-4, 58};
        SDL_RenderFillRect(renderer, &headerBg);
        
        char buf[128]; int y = oy + 8;
        
        // Entity type and ID with larger, clearer text
        snprintf(buf, 128, "%s #%llu", t == EntityType::Predator ? "PREDATOR" : "PREY",
                 (unsigned long long)sim.entities.uniqueIds[idx]);
        drawText(buf, ox+12, y, tc, font); y += 22;
        
        // Stats in three columns: Energy, Reserve, Health
        snprintf(buf, 128, "Energy: %.1f", sim.entities.energy[idx]);
        drawText(buf, ox+12, y, {220,220,220,255}, smallFont);
        snprintf(buf, 128, "Reserve: %.1f", sim.entities.reserve[idx]);
        drawText(buf, ox+110, y, {255,200,100,255}, smallFont);
        snprintf(buf, 128, "Health: %.1f", sim.entities.health[idx]);
        drawText(buf, ox+220, y, {220,220,220,255}, smallFont);
        y += 16;
        
        snprintf(buf, 128, "Age: %.1fs", sim.entities.age[idx] / 60.0f);  // Convert ticks to seconds
        drawText(buf, ox+12, y, {180,180,180,255}, smallFont);
        float spd = std::sqrt(sim.entities.vx[idx]*sim.entities.vx[idx] + sim.entities.vy[idx]*sim.entities.vy[idx]);
        snprintf(buf, 128, "Speed: %.2f", spd);
        drawText(buf, ox+90, y, {180,180,180,255}, smallFont);
        snprintf(buf, 128, "Splits: %d", sim.entities.splitCount[idx]);
        drawText(buf, ox+170, y, {100,220,100,255}, smallFont);
        snprintf(buf, 128, "Kills: %d", sim.entities.killCount[idx]);
        drawText(buf, ox+260, y, {220,100,100,255}, smallFont);
        y += 18;
        
        // Split bar display
        float splitProgress = sim.entities.split[idx] / g_config.splitThreshold;
        SDL_Color splitColor;
        bool canFillSplit = sim.entities.health[idx] >= g_config.splitHealthThreshold && 
                           sim.entities.energy[idx] >= g_config.splitEnergyThreshold &&
                           sim.entities.reserve[idx] > 0;
        
        if (splitProgress >= 0.99f) {
            snprintf(buf, 128, "SPLITTING!");
            splitColor = {80, 220, 80, 255};
        } else if (canFillSplit) {
            snprintf(buf, 128, "Split: %.0f%%", splitProgress * 100);
            splitColor = {255, 200, 80, 255};
        } else {
            snprintf(buf, 128, "Split: %.0f%% (paused)", splitProgress * 100);
            splitColor = {120, 120, 120, 255};
        }
        
        // Draw split bar background
        SDL_SetRenderDrawColor(renderer, 30, 30, 40, 200);
        SDL_Rect splitBg = {ox+8, y-2, ow-16, 18};
        SDL_RenderFillRect(renderer, &splitBg);
        
        // Draw split bar fill
        int fillWidth = (int)((ow-20) * splitProgress);
        SDL_SetRenderDrawColor(renderer, splitColor.r/2, splitColor.g/2, splitColor.b/2, 200);
        SDL_Rect splitFill = {ox+10, y, fillWidth, 14};
        SDL_RenderFillRect(renderer, &splitFill);
        
        // Draw split bar border
        SDL_SetRenderDrawColor(renderer, splitColor.r, splitColor.g, splitColor.b, 255);
        SDL_RenderDrawRect(renderer, &splitBg);
        drawText(buf, ox+14, y, splitColor, smallFont);
        y += 24;
        
        // Neural network section
        renderNeuralNetwork(sim, idx, ox+6, y, ow-12, oh-(y-oy)-24);
        
        // Footer
        drawText("Click elsewhere to deselect", ox + ow/2 - 80, oy+oh-16, {90,90,90,255}, tinyFont);
    }
    
    void renderNeuralNetwork(Simulation& sim, int eid, int x, int y, int w, int h) {
        NeuralNetwork& nn = sim.entities.brains[eid];
        
        // Dark background for network area
        SDL_SetRenderDrawColor(renderer, 8, 10, 16, 255);
        SDL_Rect r = {x, y, w, h}; SDL_RenderFillRect(renderer, &r);
        SDL_SetRenderDrawColor(renderer, 40, 50, 70, 255);
        SDL_RenderDrawRect(renderer, &r);
        
        int pad = 12, uw = w - pad*2, uh = h - pad*2 - 18;  // Reserve space for stats at bottom
        
        // Calculate neuron positions
        std::vector<std::pair<int,int>> neuronPos(nn.totalNeurons());
        
        // INPUTS: Single column for all 46 inputs with comfortable spacing
        int inputX = x + pad + 10;
        int inputSpacing = uh / std::max(1, nn.numInputs + 1);  // +1 for padding
        int inputStartY = y + pad + inputSpacing / 2;
        
        for (int i = 0; i < nn.numInputs; i++) {
            neuronPos[i] = {inputX, inputStartY + i * inputSpacing};
        }
        
        // HIDDEN: Organize into columns (layers) based on network topology
        // Analyze connections to determine effective "depth" of each hidden neuron
        std::vector<int> hiddenDepth(nn.numHidden, 0);
        if (nn.numHidden > 0) {
            // Calculate depth: how many hidden neurons precede this one in the chain
            for (int h = 0; h < nn.numHidden; h++) {
                int hIdx = nn.numInputs + h;
                int maxPredDepth = 0;
                for (int c = 0; c < nn.numConnections; c++) {
                    if (nn.connections[c].to == hIdx && nn.connections[c].from >= nn.numInputs 
                        && nn.connections[c].from < nn.outputStart()) {
                        int predH = nn.connections[c].from - nn.numInputs;
                        if (predH < h) maxPredDepth = std::max(maxPredDepth, hiddenDepth[predH] + 1);
                    }
                }
                hiddenDepth[h] = maxPredDepth;
            }
            
            // Find max depth and count neurons per depth
            int maxDepth = 0;
            for (int h = 0; h < nn.numHidden; h++) maxDepth = std::max(maxDepth, hiddenDepth[h]);
            
            std::vector<std::vector<int>> hiddenByDepth(maxDepth + 1);
            for (int h = 0; h < nn.numHidden; h++) {
                hiddenByDepth[hiddenDepth[h]].push_back(h);
            }
            
            // Position hidden neurons in columns based on depth
            int numHiddenCols = maxDepth + 1;
            int hiddenStartX = x + pad + 40;  // After single column of inputs
            int hiddenEndX = x + w - pad - 40;  // Before outputs
            int hiddenColWidth = numHiddenCols > 1 ? (hiddenEndX - hiddenStartX) / numHiddenCols : 0;
            
            for (int d = 0; d <= maxDepth; d++) {
                int colX = hiddenStartX + d * hiddenColWidth + hiddenColWidth / 2;
                if (numHiddenCols == 1) colX = (hiddenStartX + hiddenEndX) / 2;
                
                int neuronsInCol = hiddenByDepth[d].size();
                int spacing = std::min(16, uh / std::max(1, neuronsInCol));
                int startY = y + pad + (uh - neuronsInCol * spacing) / 2;
                
                for (int i = 0; i < (int)hiddenByDepth[d].size(); i++) {
                    int h = hiddenByDepth[d][i];
                    neuronPos[nn.numInputs + h] = {colX, startY + i * spacing + spacing/2};
                }
            }
        }
        
        // OUTPUTS: Right side, vertically centered
        int outputX = x + w - pad - 12;
        int outputSpacing = std::min(40, uh / std::max(1, nn.numOutputs));
        int outputStartY = y + pad + (uh - nn.numOutputs * outputSpacing) / 2;
        for (int o = 0; o < nn.numOutputs; o++) {
            neuronPos[nn.outputStart() + o] = {outputX, outputStartY + o * outputSpacing + outputSpacing/2};
        }
        
        // Helper lambda to draw a bezier curve
        auto drawBezier = [&](int x1, int y1, int x2, int y2, SDL_Color color, int segments = 20) {
            // Control points for smooth S-curve
            float dx = x2 - x1;
            float dy = y2 - y1;
            
            // Curve amount based on vertical distance - more curve for connections crossing many levels
            float curveStrength = std::min(80.0f, std::abs(dy) * 0.4f + 30.0f);
            
            // Control points offset horizontally to create smooth curves
            float cx1 = x1 + dx * 0.3f + curveStrength;
            float cy1 = y1;
            float cx2 = x2 - dx * 0.3f - curveStrength;
            float cy2 = y2;
            
            // Draw bezier as line segments
            float prevX = x1, prevY = y1;
            for (int i = 1; i <= segments; i++) {
                float t = (float)i / segments;
                float mt = 1.0f - t;
                
                // Cubic bezier formula
                float bx = mt*mt*mt*x1 + 3*mt*mt*t*cx1 + 3*mt*t*t*cx2 + t*t*t*x2;
                float by = mt*mt*mt*y1 + 3*mt*mt*t*cy1 + 3*mt*t*t*cy2 + t*t*t*y2;
                
                SDL_SetRenderDrawColor(renderer, color.r, color.g, color.b, color.a);
                SDL_RenderDrawLine(renderer, (int)prevX, (int)prevY, (int)bx, (int)by);
                
                prevX = bx;
                prevY = by;
            }
        };
        
        // Activity threshold - only show connections with significant signal
        const float activityThreshold = 0.05f;
        
        // Input neuron labels (46 total inputs)
        static const char* inputLabels[] = {
            // Vision distances (20) - 5 zones × 4 types
            "Zone1 Pred Dist", "Zone1 Prey Dist", "Zone1 Plant Dist", "Zone1 Food Dist",
            "Zone2 Pred Dist", "Zone2 Prey Dist", "Zone2 Plant Dist", "Zone2 Food Dist",
            "Zone3 Pred Dist", "Zone3 Prey Dist", "Zone3 Plant Dist", "Zone3 Food Dist",
            "Zone4 Pred Dist", "Zone4 Prey Dist", "Zone4 Plant Dist", "Zone4 Food Dist",
            "Zone5 Pred Dist", "Zone5 Prey Dist", "Zone5 Plant Dist", "Zone5 Food Dist",
            // Plant maturity (5)
            "Zone1 Plant Maturity", "Zone2 Plant Maturity", "Zone3 Plant Maturity", 
            "Zone4 Plant Maturity", "Zone5 Plant Maturity",
            // Internal state (8)
            "Energy", "Reserve", "Health", "Split",
            "Facing X", "Facing Y", "Velocity X", "Velocity Y",
            // Signals (8)
            "Prey Signal A", "Prey Signal B", "Pred Signal A", "Pred Signal B",
            "Prey Signal Dist", "Pred Signal Dist", "Own Signal A", "Own Signal B",
            // Wall detection (5)
            "Zone1 Wall Dist", "Zone2 Wall Dist", "Zone3 Wall Dist", 
            "Zone4 Wall Dist", "Zone5 Wall Dist"
        };
        static const int numInputLabels = 46;
        
        // Detect hovered input neuron FIRST (before drawing connections)
        int hoveredInput = -1;
        for (int i = 0; i < nn.numInputs; i++) {
            int nx = neuronPos[i].first, ny = neuronPos[i].second;
            int dx = mouseX - nx, dy = mouseY - ny;
            if (dx*dx + dy*dy <= 49) {  // Within 7 pixels (larger neurons)
                hoveredInput = i;
                break;
            }
        }
        
        // Detect hovered output neuron
        int hoveredOutput = -1;
        for (int o = 0; o < nn.numOutputs; o++) {
            int nidx = nn.outputStart() + o;
            int nx = neuronPos[nidx].first, ny = neuronPos[nidx].second;
            int dx = mouseX - nx, dy = mouseY - ny;
            if (dx*dx + dy*dy <= 100) {  // Within 10 pixels (larger outputs)
                hoveredOutput = o;
                break;
            }
        }
        
        // Track which inputs connect to hovered output (for display)
        std::vector<int> inputsToOutput;
        
        // Reachability for connection filtering
        std::vector<bool> reachableNeurons(nn.totalNeurons(), false);
        std::vector<bool> reachableConnections(nn.numConnections, false);
        
        if (hoveredInput >= 0) {
            // FORWARD trace: from input to outputs
            reachableNeurons[hoveredInput] = true;
            std::vector<int> frontier;
            frontier.push_back(hoveredInput);
            
            while (!frontier.empty()) {
                std::vector<int> nextFrontier;
                for (int neuron : frontier) {
                    for (int c = 0; c < nn.numConnections; c++) {
                        if (!nn.connections[c].enabled) continue;
                        if (nn.connections[c].from == neuron) {
                            int toNeuron = nn.connections[c].to;
                            reachableConnections[c] = true;
                            if (!reachableNeurons[toNeuron]) {
                                reachableNeurons[toNeuron] = true;
                                if (toNeuron >= nn.numInputs && toNeuron < nn.outputStart()) {
                                    nextFrontier.push_back(toNeuron);
                                }
                            }
                        }
                    }
                }
                frontier = nextFrontier;
            }
        }
        else if (hoveredOutput >= 0) {
            // BACKWARD trace: from output to inputs
            int outputNeuron = nn.outputStart() + hoveredOutput;
            reachableNeurons[outputNeuron] = true;
            std::vector<int> frontier;
            frontier.push_back(outputNeuron);
            
            while (!frontier.empty()) {
                std::vector<int> nextFrontier;
                for (int neuron : frontier) {
                    for (int c = 0; c < nn.numConnections; c++) {
                        if (!nn.connections[c].enabled) continue;
                        if (nn.connections[c].to == neuron) {
                            int fromNeuron = nn.connections[c].from;
                            reachableConnections[c] = true;
                            if (!reachableNeurons[fromNeuron]) {
                                reachableNeurons[fromNeuron] = true;
                                // Track inputs that connect to this output
                                if (fromNeuron < nn.numInputs) {
                                    inputsToOutput.push_back(fromNeuron);
                                } else if (fromNeuron < nn.outputStart()) {
                                    // Hidden neuron - continue tracing backward
                                    nextFrontier.push_back(fromNeuron);
                                }
                            }
                        }
                    }
                }
                frontier = nextFrontier;
            }
            // Sort inputs by index for cleaner display
            std::sort(inputsToOutput.begin(), inputsToOutput.end());
        }
        
        // First pass: count active connections to each neuron for glow intensity
        std::vector<int> activeIncoming(nn.totalNeurons(), 0);
        for (int c = 0; c < nn.numConnections; c++) {
            if (!nn.connections[c].enabled) continue;
            float wt = nn.connections[c].weight;
            float act = nn.activations[nn.connections[c].from];
            float signal = std::abs(wt * act);
            if (signal > activityThreshold) {
                activeIncoming[nn.connections[c].to]++;
            }
        }
        
        // Draw connections - only those above activity threshold
        // When hovering: only show reachable connections from hovered input/output
        // Two passes: dim inactive connections first, then bright active ones
        for (int pass = 0; pass < 2; pass++) {
            for (int c = 0; c < nn.numConnections; c++) {
                if (!nn.connections[c].enabled) continue;
                int from = nn.connections[c].from;
                int to = nn.connections[c].to;
                
                float wt = nn.connections[c].weight;
                float act = nn.activations[from];
                float signal = std::abs(wt * act);
                
                bool isActive = signal > activityThreshold;
                
                // Pass 0: draw dim inactive connections
                // Pass 1: draw bright active connections
                if (pass == 0 && isActive) continue;
                if (pass == 1 && !isActive) continue;
                
                // Skip very weak inactive connections entirely
                if (!isActive && std::abs(wt) < 0.3f) continue;
                
                // When hovering over an input or output, only show reachable connections
                if ((hoveredInput >= 0 || hoveredOutput >= 0) && !reachableConnections[c]) continue;
                
                int x1 = neuronPos[from].first, y1 = neuronPos[from].second;
                int x2 = neuronPos[to].first, y2 = neuronPos[to].second;
                
                Uint8 cr, cg, cb;
                int alpha;
                
                if (isActive) {
                    // Bright colored connection based on signal
                    float intensity = std::min(1.0f, signal * 2.0f);
                    if (wt > 0) {
                        cr = 30 + (Uint8)(intensity * 50);
                        cg = 180 + (Uint8)(intensity * 75);
                        cb = 80 + (Uint8)(intensity * 80);
                    } else {
                        cr = 200 + (Uint8)(intensity * 55);
                        cg = 60 + (Uint8)(intensity * 40);
                        cb = 60 + (Uint8)(intensity * 40);
                    }
                    alpha = 120 + (int)(intensity * 135);
                } else {
                    // Dim gray for inactive
                    cr = cg = cb = 50;
                    alpha = 25;
                }
                
                drawBezier(x1, y1, x2, y2, {cr, cg, cb, (Uint8)alpha});
            }
        }
        
        // Draw neurons
        
        // Input neurons - small dots (hoveredInput already detected above)
        for (int i = 0; i < nn.numInputs; i++) {
            float act = nn.activations[i];
            int nx = neuronPos[i].first, ny = neuronPos[i].second;
            
            // Check if this input is connected to hovered output
            bool connectedToHoveredOutput = (hoveredOutput >= 0 && reachableNeurons[i]);
            
            // Glow for active neurons
            if (std::abs(act) > 0.1f) {
                Uint8 gr = act > 0 ? 50 : 255, gg = act > 0 ? 220 : 80, gb = act > 0 ? 120 : 80;
                drawCircle(nx, ny, 6, {gr, gg, gb, (Uint8)(std::abs(act)*100)});
            }
            
            // Core - highlight if hovered or connected to hovered output
            int brightness = (int)((act + 1) / 2 * 180 + 60);
            if (hoveredInput == i) {
                drawCircle(nx, ny, 5, {255, 255, 100, 255});  // Yellow highlight for hovered
            } else if (connectedToHoveredOutput) {
                drawCircle(nx, ny, 5, {100, 255, 200, 255});  // Cyan highlight for connected to output
            } else {
                drawCircle(nx, ny, 4, {(Uint8)brightness, (Uint8)brightness, (Uint8)(brightness + 20), 255});
            }
        }
        
        // Hidden neurons - orange with glow
        for (int h = 0; h < nn.numHidden; h++) {
            int nidx = nn.numInputs + h;
            float act = nn.activations[nidx];
            int nx = neuronPos[nidx].first, ny = neuronPos[nidx].second;
            
            // Check if this hidden neuron is connected to hovered output
            bool connectedToHoveredOutput = (hoveredOutput >= 0 && reachableNeurons[nidx]);
            
            // Glow
            if (std::abs(act) > 0.1f) {
                Uint8 gr = act > 0 ? 50 : 255, gg = act > 0 ? 220 : 80, gb = act > 0 ? 120 : 80;
                drawCircle(nx, ny, 7, {gr, gg, gb, (Uint8)(std::abs(act)*100)});
            }
            
            // Orange core for hidden neurons, cyan if connected to hovered output
            if (connectedToHoveredOutput) {
                drawCircle(nx, ny, 5, {100, 255, 200, 255});
                drawCircle(nx, ny, 2, {200, 255, 230, 255});
            } else {
                drawCircle(nx, ny, 4, {255, 180, 60, 255});
                drawCircle(nx, ny, 2, {255, 220, 150, 255});
            }
        }
        
        // Output neurons - larger with labels
        const char* outputLabels[] = {"Turn", "Speed", "Sig A", "Sig B"};
        SDL_Color outputColors[] = {
            {160, 160, 160, 255},  // Turn - gray
            {160, 160, 160, 255},  // Speed - gray
            {0, 220, 220, 255},    // Signal A - cyan
            {255, 80, 220, 255}    // Signal B - magenta
        };
        for (int o = 0; o < nn.numOutputs; o++) {
            int nidx = nn.outputStart() + o;
            float act = nn.activations[nidx];
            int nx = neuronPos[nidx].first, ny = neuronPos[nidx].second;
            
            // Extra glow if hovered
            if (hoveredOutput == o) {
                drawCircle(nx, ny, 14, {100, 255, 200, 180});
            }
            
            // Glow - use signal colors for signal outputs
            if (std::abs(act) > 0.1f) {
                Uint8 gr, gg, gb;
                if (o == 2) { gr = 0; gg = 220; gb = 220; }       // Cyan for sig A
                else if (o == 3) { gr = 255; gg = 80; gb = 220; } // Magenta for sig B
                else { gr = act > 0 ? 50 : 255; gg = act > 0 ? 220 : 80; gb = act > 0 ? 120 : 80; }
                drawCircle(nx, ny, 10, {gr, gg, gb, (Uint8)(std::abs(act)*120)});
            }
            
            // Core - brightness based on activation, with color hints for signals
            int brightness = (int)((act + 1) / 2 * 200 + 50);
            if (hoveredOutput == o) {
                // Highlight ring for hovered
                drawCircle(nx, ny, 8, {100, 255, 200, 255});
                drawCircle(nx, ny, 5, {255, 255, 255, 255});
            } else if (o == 2) {
                drawCircle(nx, ny, 6, {0, (Uint8)brightness, (Uint8)brightness, 255});
            } else if (o == 3) {
                drawCircle(nx, ny, 6, {(Uint8)brightness, (Uint8)(brightness/3), (Uint8)brightness, 255});
            } else {
                drawCircle(nx, ny, 6, {(Uint8)brightness, (Uint8)brightness, (Uint8)brightness, 255});
            }
            if (hoveredOutput != o) {
                drawCircle(nx, ny, 3, {255, 255, 255, 200});
            }
            
            // Label
            if (o < 4) {
                char valBuf[32];
                snprintf(valBuf, 32, "%s:%.1f", outputLabels[o], act);
                drawText(valBuf, nx - 50, ny - 6, outputColors[o], tinyFont);
            }
        }
        
        // Network stats at bottom
        char buf[64];
        snprintf(buf, 64, "Hidden: %d   Connections: %d", nn.numHidden, nn.numConnections);
        drawText(buf, x + pad, y + h - 14, {120, 140, 160, 255}, smallFont);
        
        // Visual legend - show active signal colors
        int legendX = x + w - 130;
        int legendY = y + h - 14;
        drawText("Active:", legendX - 45, legendY - 2, {80, 80, 80, 255}, tinyFont);
        SDL_SetRenderDrawColor(renderer, 80, 255, 160, 230);
        SDL_RenderDrawLine(renderer, legendX, legendY + 5, legendX + 18, legendY + 5);
        drawText("+", legendX + 21, legendY - 2, {80, 255, 160, 255}, tinyFont);
        
        SDL_SetRenderDrawColor(renderer, 255, 100, 100, 230);
        SDL_RenderDrawLine(renderer, legendX + 38, legendY + 5, legendX + 56, legendY + 5);
        drawText("-", legendX + 59, legendY - 2, {255, 100, 100, 255}, tinyFont);
        
        // Inactive indicator
        SDL_SetRenderDrawColor(renderer, 50, 50, 50, 100);
        SDL_RenderDrawLine(renderer, legendX + 80, legendY + 5, legendX + 98, legendY + 5);
        drawText("idle", legendX + 101, legendY - 2, {70, 70, 70, 255}, tinyFont);
        
        // Draw tooltip for hovered input neuron (draw last so it's on top)
        if (hoveredInput >= 0 && hoveredInput < numInputLabels) {
            const char* label = inputLabels[hoveredInput];
            float actVal = nn.activations[hoveredInput];
            char tooltipBuf[128];
            snprintf(tooltipBuf, 128, "[%d] %s: %.2f", hoveredInput, label, actVal);
            
            // Calculate tooltip position (to the right of cursor, or left if near edge)
            int tooltipX = mouseX + 15;
            int tooltipY = mouseY - 10;
            
            // Measure text width approximately (8 pixels per char for small font)
            int textWidth = strlen(tooltipBuf) * 6 + 10;
            int textHeight = 18;
            
            // Keep tooltip on screen
            if (tooltipX + textWidth > g_config.viewportWidth) {
                tooltipX = mouseX - textWidth - 5;
            }
            if (tooltipY < 0) tooltipY = 0;
            
            // Draw background
            SDL_Rect bgRect = {tooltipX - 4, tooltipY - 2, textWidth, textHeight};
            SDL_SetRenderDrawColor(renderer, 30, 35, 50, 240);
            SDL_RenderFillRect(renderer, &bgRect);
            SDL_SetRenderDrawColor(renderer, 100, 120, 160, 255);
            SDL_RenderDrawRect(renderer, &bgRect);
            
            // Draw text
            drawText(tooltipBuf, tooltipX, tooltipY, {220, 230, 255, 255}, tinyFont);
        }
        
        // Draw tooltip for hovered output neuron with list of connected inputs
        if (hoveredOutput >= 0 && !inputsToOutput.empty()) {
            static const char* outputNames[] = {"Turn", "Speed", "Signal A", "Signal B"};
            
            // Build tooltip content
            int tooltipX = x + w + 10;  // To the right of the panel
            int tooltipY = y + 20;
            
            // If no room on right, put on left of output neuron
            if (tooltipX + 180 > g_config.viewportWidth) {
                tooltipX = neuronPos[nn.outputStart() + hoveredOutput].first - 190;
            }
            
            // Header
            char headerBuf[64];
            snprintf(headerBuf, 64, "%s inputs (%d):", outputNames[hoveredOutput], (int)inputsToOutput.size());
            
            // Calculate box size
            int lineHeight = 14;
            int maxLines = std::min((int)inputsToOutput.size(), 20);  // Limit to 20 lines
            int boxHeight = 22 + maxLines * lineHeight;
            int boxWidth = 180;
            
            // Draw background
            SDL_Rect bgRect = {tooltipX - 4, tooltipY - 4, boxWidth, boxHeight};
            SDL_SetRenderDrawColor(renderer, 20, 25, 35, 245);
            SDL_RenderFillRect(renderer, &bgRect);
            SDL_SetRenderDrawColor(renderer, 100, 200, 180, 255);
            SDL_RenderDrawRect(renderer, &bgRect);
            
            // Draw header
            drawText(headerBuf, tooltipX, tooltipY, {100, 255, 200, 255}, smallFont);
            tooltipY += 18;
            
            // Draw input names
            for (int i = 0; i < maxLines; i++) {
                int inputIdx = inputsToOutput[i];
                if (inputIdx < numInputLabels) {
                    char lineBuf[64];
                    float actVal = nn.activations[inputIdx];
                    snprintf(lineBuf, 64, "[%d] %s", inputIdx, inputLabels[inputIdx]);
                    
                    // Color based on activation
                    SDL_Color lineColor = {180, 190, 200, 255};
                    if (std::abs(actVal) > 0.1f) {
                        if (actVal > 0) lineColor = {100, 220, 150, 255};
                        else lineColor = {220, 120, 120, 255};
                    }
                    drawText(lineBuf, tooltipX + 4, tooltipY, lineColor, tinyFont);
                    tooltipY += lineHeight;
                }
            }
            
            // If more inputs than shown
            if ((int)inputsToOutput.size() > maxLines) {
                char moreBuf[32];
                snprintf(moreBuf, 32, "... +%d more", (int)inputsToOutput.size() - maxLines);
                drawText(moreBuf, tooltipX + 4, tooltipY, {120, 120, 140, 255}, tinyFont);
            }
        }
    }
};

// ============================================================================
// MAIN
// ============================================================================

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--predators") && i+1 < argc) g_config.initialPredators = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prey") && i+1 < argc) g_config.initialPrey = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--plants") && i+1 < argc) g_config.initialPlants = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--world-size") && i+1 < argc) g_config.worldWidth = g_config.worldHeight = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i+1 < argc) g_config.numThreads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-predators") && i+1 < argc) g_config.maxPredators = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-prey") && i+1 < argc) g_config.maxPrey = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-plants") && i+1 < argc) g_config.maxPlants = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-food") && i+1 < argc) g_config.maxFood = atoi(argv[++i]);
    }
    
    g_config.updateSimViewWidth();
    std::cout << "=== Evolving AIs v3.0 ===" << std::endl;
    
    Renderer renderer;
    if (!renderer.init()) return 1;
    
    Simulation sim;
    sim.init();
    
    bool running = true, paused = false;
    auto lastTime = std::chrono::high_resolution_clock::now();
    int frameCount = 0; float fps = 0;
    const Uint8* keys = SDL_GetKeyboardState(nullptr);
    std::string saveMessage;
    int saveMessageTimer = 0;
    
    while (running) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_QUIT) running = false;
            else if (e.type == SDL_KEYDOWN) {
                if (e.key.keysym.sym == SDLK_ESCAPE) running = false;
                else if (e.key.keysym.sym == SDLK_SPACE) paused = !paused;
                else if (e.key.keysym.sym == SDLK_r) {
                    renderer.applyConfig(); sim.extinctions = 0; sim.init();
                    renderer.selectedEntityUniqueId = 0;
                }
                // Save with Ctrl+S or F5
                else if ((e.key.keysym.sym == SDLK_s && (SDL_GetModState() & KMOD_CTRL)) || 
                         e.key.keysym.sym == SDLK_F5) {
                    if (sim.saveToFile("simulation_save.bin")) {
                        saveMessage = "Saved to simulation_save.bin";
                    } else {
                        saveMessage = "Failed to save!";
                    }
                    saveMessageTimer = 180;  // Show for 3 seconds at 60fps
                }
                // Load with Ctrl+L or F9
                else if ((e.key.keysym.sym == SDLK_l && (SDL_GetModState() & KMOD_CTRL)) || 
                         e.key.keysym.sym == SDLK_F9) {
                    if (sim.loadFromFile("simulation_save.bin")) {
                        renderer.initConfigValues();  // Update UI sliders with loaded config
                        renderer.selectedEntityUniqueId = 0;
                        saveMessage = "Loaded from simulation_save.bin";
                    } else {
                        saveMessage = "Failed to load! (file not found or invalid)";
                    }
                    saveMessageTimer = 180;
                }
            }
            else renderer.handleEvent(e, sim, paused);
        }
        
        // Decrease save message timer
        if (saveMessageTimer > 0) saveMessageTimer--;
        
        float ms = 10.0f / renderer.zoom;
        if (keys[SDL_SCANCODE_W]) renderer.cameraY -= ms;
        if (keys[SDL_SCANCODE_S]) renderer.cameraY += ms;
        if (keys[SDL_SCANCODE_A]) renderer.cameraX -= ms;
        if (keys[SDL_SCANCODE_D]) renderer.cameraX += ms;
        
        if (!paused) {
            for (int i = 0; i < (int)renderer.simulationSpeed; i++) {
                sim.update();
                if (renderer.selectedEntityUniqueId && sim.entities.findByUniqueId(renderer.selectedEntityUniqueId) < 0)
                    renderer.selectedEntityUniqueId = 0;
            }
        }
        
        renderer.render(sim, paused, fps, saveMessageTimer > 0 ? saveMessage : "");
        
        frameCount++;
        auto now = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastTime).count();
        if (elapsed >= 1000) { fps = frameCount * 1000.0f / elapsed; frameCount = 0; lastTime = now; }
    }
    
    renderer.cleanup();
    return 0;
}
